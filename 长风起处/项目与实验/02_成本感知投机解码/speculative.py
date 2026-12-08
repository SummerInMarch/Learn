"""单请求、共享词表、贪心投机解码；明确保留纠正 token 与 KV 回退。"""
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from policies import Observation, Policy

ROOT = Path(__file__).resolve().parent
DEFAULT_TARGET = ROOT / "models/Qwen2.5-1.5B-Instruct"
DEFAULT_DRAFT = ROOT.parent / "01_单卡LLM推理引擎/models/Qwen2.5-0.5B-Instruct"


@dataclass
class Result:
    token_ids: list
    finish_reason: str
    latency_ms: float
    ttft_ms: float
    token_ready_ms: list
    rounds: list
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    input_tokens: int
    policy: str

    def to_dict(self):
        d = asdict(self)
        d["tokens_per_s"] = len(self.token_ids) / (self.latency_ms / 1000)
        d["proposed"] = sum(r["proposed"] for r in self.rounds)
        d["accepted"] = sum(r["accepted"] for r in self.rounds)
        d["acceptance_rate"] = d["accepted"] / d["proposed"] if d["proposed"] else None
        d["target_forwards"] = 1 + len(self.rounds)
        d["draft_ms"] = sum(r["draft_ms"] for r in self.rounds)
        d["verify_ms"] = sum(r["verify_ms"] for r in self.rounds)
        d["controller_ms"] = sum(r["controller_ms"] for r in self.rounds)
        return d


def crop_to(cache, length):
    """负值相对裁剪兼容当前 API；不使用已被移除的正数绝对裁剪。"""
    current = cache.get_seq_length()
    if not 0 <= length <= current:
        raise ValueError("KV 只能回退至已有前缀")
    if current > length:
        cache.crop(length - current)
    if cache.get_seq_length() != length:
        raise RuntimeError("KV 裁剪失败")


class Decoder:
    def __init__(self, target, draft, tokenizer=None, max_input=512, max_output=128):
        for model in (target, draft):
            if model.training:
                raise ValueError("模型必须为 eval 模式")
            if model.config.model_type != "qwen2" or getattr(model.config, "sliding_window", None):
                raise ValueError("仅支持全注意力 Qwen2")
        if target.config.vocab_size != draft.config.vocab_size:
            raise ValueError("模型输出词表不同")
        if next(target.parameters()).device != next(draft.parameters()).device:
            raise ValueError("双模型必须使用同一设备")
        self.target, self.draft, self.tokenizer = target, draft, tokenizer
        self.device = next(target.parameters()).device
        self.max_input, self.max_output = max_input, max_output
        self.live_caches = 0

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def encode(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("prompt 不能为空")
        text = self.tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def forward(self, model, ids, cache, keep=1):
        # cache 自动提供连续位置；本项目禁止 padding 和批处理。
        return model(input_ids=torch.tensor([ids], device=self.device), cache=cache,
                     use_cache=True, logits_to_keep=keep)

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens=64, eos_ids=(), policy=None):
        ids = list(ids)
        policy = Policy("direct") if policy is None else policy
        if policy.steps:
            raise ValueError("每个请求需要新的策略对象，避免跨样本泄漏")
        if not ids or len(ids) > self.max_input or any(type(t) is not int or not 0 <= t < self.target.config.vocab_size for t in ids):
            raise ValueError("输入必须是预算内的非空合法 token 列表")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= self.max_output:
            raise ValueError("输出长度超出预算")
        if len(ids) + max_new_tokens > min(self.target.config.max_position_embeddings, self.draft.config.max_position_embeddings):
            raise ValueError("超出位置长度上限")
        eos_ids = set(eos_ids)
        if any(type(t) is not int or not 0 <= t < self.target.config.vocab_size for t in eos_ids):
            raise ValueError("非法 EOS")
        target_cache = draft_cache = out = None
        generated, ready, rounds = [], [], []
        history = ids.copy()
        self.sync()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        try:
            out = self.forward(self.target, ids, None)
            target_cache = out.cache
            self.live_caches = 1
            first = out.logits[0, -1].argmax().item()
            out = None
            self.sync()
            ttft = (time.perf_counter() - start) * 1000
            generated.append(first)
            history.append(first)
            ready.append(ttft)
            while len(generated) < max_new_tokens and generated[-1] not in eos_ids:
                round_start = time.perf_counter()
                ctrl_start = time.perf_counter()
                k = policy.choose(max_new_tokens - len(generated))
                controller_ms = (time.perf_counter() - ctrl_start) * 1000
                proposed, draft_calls = [], 0
                draft_start = time.perf_counter()
                if k:
                    for _ in range(k):
                        cached = 0 if draft_cache is None else draft_cache.get_seq_length()
                        unseen = (history + proposed)[cached:]
                        out = self.forward(self.draft, unseen, draft_cache)
                        draft_cache = out.cache
                        self.live_caches = 2
                        scores = out.logits[0, -1]
                        token = scores.argmax().item()
                        probability = scores.float().softmax(-1)[token].item() if policy.name == "confidence" else 1.
                        proposed.append(token)
                        draft_calls += 1
                        out = None
                        if token in eos_ids or policy.should_stop_draft(probability):
                            break
                self.sync()
                draft_ms = (time.perf_counter() - draft_start) * 1000 if k else 0.
                verify_start = time.perf_counter()
                # 历史末 token 尚未入目标 KV，一次验证 pending + 草稿。
                base = len(history)
                if target_cache.get_seq_length() != base - 1:
                    raise RuntimeError("目标 KV 与已提交历史不一致")
                out = self.forward(self.target, [history[-1]] + proposed, target_cache, keep=len(proposed) + 1)
                target_cache = out.cache
                choices = out.logits[0].argmax(-1).tolist()
                out = None
                self.sync()
                verify_ms = (time.perf_counter() - verify_start) * 1000
                accepted = 0
                while accepted < len(proposed) and proposed[accepted] == choices[accepted]:
                    accepted += 1
                committed = proposed[:accepted] + [choices[accepted]]
                # 首个 EOS 和输出预算均截断提交；未提交 token 不向外暴露。
                emitted = []
                for token in committed:
                    if len(generated) == max_new_tokens:
                        break
                    generated.append(token)
                    history.append(token)
                    emitted.append(token)
                    if token in eos_ids:
                        break
                crop_to(target_cache, len(history) - 1)
                if draft_cache is not None:
                    crop_to(draft_cache, min(draft_cache.get_seq_length(), len(history) - 1))
                self.sync()
                round_ms = (time.perf_counter() - round_start) * 1000
                ctrl_start = time.perf_counter()
                policy.observe(Observation(len(proposed), accepted, len(emitted), draft_ms, verify_ms, round_ms))
                controller_ms += (time.perf_counter() - ctrl_start) * 1000
                now = (time.perf_counter() - start) * 1000
                # 同一验证块中的 token 同时可用；不伪造成均匀逐 token 流。
                ready.extend([now] * len(emitted))
                rounds.append(dict(proposed=len(proposed), accepted=accepted, emitted=len(emitted),
                                   draft_ms=draft_ms, verify_ms=verify_ms, round_ms=round_ms,
                                   controller_ms=controller_ms, draft_forwards=draft_calls,
                                   target_cache_length=target_cache.get_seq_length(),
                                   draft_cache_length=0 if draft_cache is None else draft_cache.get_seq_length(),
                                   prediction=policy.last_prediction))
            self.sync()
            elapsed = (time.perf_counter() - start) * 1000
            return Result(generated, "eos" if generated[-1] in eos_ids else "length", elapsed, ttft,
                          ready, rounds,
                          torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0,
                          torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else 0,
                          len(ids), policy.name)
        finally:
            # 请求退出和异常均释放自有引用；权重保留供下一请求复用。
            target_cache = draft_cache = out = None
            self.live_caches = 0


def load_decoder(target_path=DEFAULT_TARGET, draft_path=DEFAULT_DRAFT, device="cuda", dtype="float16", attention="sdpa"):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    tokenizer = AutoTokenizer.from_pretrained(target_path, local_files_only=True)
    draft_tokenizer = AutoTokenizer.from_pretrained(draft_path, local_files_only=True)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab() or tokenizer.all_special_ids != draft_tokenizer.all_special_ids:
        raise ValueError("分词器 token-ID 映射不相同")
    kwargs = dict(dtype=getattr(torch, dtype), attn_implementation=attention, local_files_only=True)
    target = AutoModelForCausalLM.from_pretrained(target_path, **kwargs).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(draft_path, **kwargs).to(device).eval()
    return Decoder(target, draft, tokenizer)

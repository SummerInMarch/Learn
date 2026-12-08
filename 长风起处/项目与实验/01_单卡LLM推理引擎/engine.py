"""单卡 Qwen2 引擎：显式请求状态、KV 所有权与迭代调度。"""
from dataclasses import dataclass, field
from collections import deque
import time
import uuid

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


@dataclass
class Request:
    input_ids: list[int]
    max_new_tokens: int
    eos_ids: tuple[int, ...]
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    arrived: float = field(default_factory=time.perf_counter)
    started: float | None = None
    ended: float | None = None
    tokens: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    cache: list = field(default_factory=list, repr=False)
    reason: str | None = None
    error: str | None = None
    cancelled: bool = False

    def result(self):
        return dict(id=self.id, token_ids=self.tokens, finish_reason=self.reason,
                    error=self.error, input_tokens=len(self.input_ids),
                    ttft_ms=1000 * (self.times[0] - self.arrived) if self.times else None,
                    latency_ms=1000 * (self.ended - self.arrived) if self.ended else None,
                    queue_ms=1000 * (self.started - self.arrived) if self.started else None,
                    token_intervals_ms=[1000 * (b-a) for a,b in zip(self.times, self.times[1:])])


class Engine:
    """由单一线程调用；服务层负责串行化 submit/tick/cancel。"""

    def __init__(self, model, tokenizer=None, *, policy='continuous', max_batch=4,
                 max_queue=64, cache_mb=256, max_input=512, max_output=128):
        if policy not in ('serial', 'static', 'continuous'):
            raise ValueError('未知调度策略')
        if min(max_batch, max_queue, cache_mb, max_input, max_output) <= 0:
            raise ValueError('容量必须为正数')
        if model.config.model_type != 'qwen2' or getattr(model.config, 'use_sliding_window', False):
            raise ValueError('仅支持 Qwen2 全注意力结构')
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.policy = policy
        self.max_batch = 1 if policy == 'serial' else max_batch
        self.max_queue, self.max_input, self.max_output = max_queue, max_input, max_output
        self.budget = cache_mb * 1024**2
        c = model.config
        self.kv_bytes = 2*c.num_hidden_layers*c.num_key_value_heads*(c.hidden_size//c.num_attention_heads)*next(model.parameters()).element_size()
        self.waiting = deque()
        self.active = []
        self.events = []
        self.event_count = 0
        self.peak_cache_bytes = 0

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def encode(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32768:
            raise ValueError('prompt 必须是非空字符串，最多32768字符')
        text = self.tokenizer.apply_chat_template([dict(role='user', content=prompt)], tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False)['input_ids']

    def submit(self, ids, count, eos_ids=None, arrived=None):
        if type(count) is not int or not 1 <= count <= self.max_output:
            raise ValueError(f'max_new_tokens 必须在1到{self.max_output}之间')
        if not ids or len(ids) > self.max_input or any(type(x) is not int or not 0 <= x < self.model.config.vocab_size for x in ids):
            raise ValueError('输入 token 为空、过长或 ID 非法')
        if len(ids)+count-1 > self.model.config.max_position_embeddings:
            raise ValueError('超出模型上下文限制')
        if 3*self.kv_bytes*(len(ids)+count) > self.budget:
            raise ValueError('单个请求超过 KV 工作预算')
        if len(self.waiting) >= self.max_queue:
            raise OverflowError('等待队列已满')
        eos = self.model.generation_config.eos_token_id if eos_ids is None else eos_ids
        eos = () if eos is None else ((eos,) if isinstance(eos, int) else tuple(eos))
        r = Request(list(ids), count, eos)
        if arrived is not None:
            r.arrived = arrived
        self.waiting.append(r)
        return r

    def event(self, phase, requests):
        self.event_count += 1
        self.events.append(dict(phase=phase, ids=[r.id for r in requests], batch=len(requests)))
        # 服务常驻时日志内存有界。
        if len(self.events) > 1000:
            del self.events[:500]

    def finish(self, r, reason, error=None):
        r.reason, r.error, r.ended = reason, error, time.perf_counter()
        r.cache.clear()

    def abort_all(self, error='引擎关闭'):
        for r in list(self.waiting)+self.active:
            self.finish(r, 'error', error)
        self.waiting.clear()
        self.active.clear()

    def fits(self, requests):
        # 覆盖请求缓存、合批临时缓存与拆分复制；模型权重/算子工作区另计。
        length = max(len(r.input_ids)+r.max_new_tokens for r in requests)
        return 3*self.kv_bytes*length*len(requests) <= self.budget

    def select_token(self, r, token):
        r.tokens.append(token)
        r.times.append(time.perf_counter())
        if token in r.eos_ids:
            self.finish(r, 'eos')
        elif len(r.tokens) >= r.max_new_tokens:
            self.finish(r, 'length')

    @torch.inference_mode()
    def forward(self, requests, prefill):
        """左 padding 合批，按真实位置做 RoPE，拆分后请求独占 KV 张量。"""
        sequences = [r.input_ids if prefill else [r.tokens[-1]] for r in requests]
        old_lengths = [0 if prefill else r.cache[0][0].shape[-2] for r in requests]
        width = max(map(len, sequences))
        past_width = max(old_lengths)
        ids = torch.zeros((len(requests), width), dtype=torch.long, device=self.device)
        mask = torch.zeros((len(requests), past_width+width), dtype=torch.long, device=self.device)
        positions = torch.zeros_like(ids)
        for i,(seq,old) in enumerate(zip(sequences,old_lengths)):
            ids[i,-len(seq):] = torch.tensor(seq, device=self.device)
            mask[i,past_width-old:past_width] = 1
            mask[i,-len(seq):] = 1
            positions[i,-len(seq):] = torch.arange(old, old+len(seq), device=self.device)
        cache = None
        if not prefill:
            packed = []
            for layer in range(self.model.config.num_hidden_layers):
                packed.append(tuple(torch.cat([F.pad(r.cache[layer][kv], (0,0,past_width-old,0)) for r,old in zip(requests,old_lengths)], dim=0) for kv in (0,1)))
            cache = DynamicCache(packed)
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                         cache=cache, use_cache=True, logits_to_keep=1)
        chosen = out.logits[:,-1].argmax(-1).tolist()  # 读回等待本轮 GPU 完成。
        for i,(r,seq,old,token) in enumerate(zip(requests,sequences,old_lengths,chosen)):
            length = old+len(seq)
            r.cache = [(layer.keys[i:i+1,:,-length:,:].clone(), layer.values[i:i+1,:,-length:,:].clone()) for layer in out.cache.layers]
            self.select_token(r,token)
        self.event('prefill' if prefill else 'decode', requests)

    def tick(self):
        # 请求退出先释放缓存，连续策略在下一次迭代立即接纳等待请求。
        for r in self.active:
            if r.cancelled:
                self.finish(r,'cancelled')
        self.active = [r for r in self.active if r.reason is None]
        old = list(self.active)
        admitted = []
        if self.policy == 'continuous' or not self.active:
            while self.waiting and len(self.active)+len(admitted) < self.max_batch:
                r = self.waiting[0]
                if r.cancelled:
                    self.waiting.popleft()
                    self.finish(r,'cancelled')
                    continue
                if not self.fits(self.active+admitted+[r]):
                    break
                self.waiting.popleft()
                r.started = time.perf_counter()
                admitted.append(r)
        try:
            if admitted:
                self.forward(admitted,True)
            if old:
                self.forward(old,False)
            self.active.extend(admitted)
            self.active = [r for r in self.active if r.reason is None]
            used = sum(t.numel()*t.element_size() for r in self.active for pair in r.cache for t in pair)
            self.peak_cache_bytes = max(self.peak_cache_bytes,used)
        except Exception as exc:
            # 清除所有在途引用，避免部分 forward 失败后重复追加已变更缓存。
            self.active.extend(admitted)
            self.abort_all(f'{type(exc).__name__}: {exc}')
            raise

    def run(self):
        while self.waiting or self.active:
            self.tick()


def load_engine(path='models/Qwen2.5-0.5B-Instruct', device='cuda', dtype='float32', **kwargs):
    model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch,dtype), attn_implementation='sdpa').to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    return Engine(model,tokenizer,**kwargs)

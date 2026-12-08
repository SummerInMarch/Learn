"""固定地址KV与CUDA Graph后端；沿用HF权重/forward，独立实现图与缓存管理。"""
from dataclasses import dataclass
import time
import statistics

import torch

from policies import Observation, Policy
from speculative import Decoder, Result


class FixedKV:
    """显式位置写入，回退只移动有效长度；因果mask屏蔽所有未提交尾部。"""
    def __init__(self, model, capacity):
        cfg = model.config
        device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
        shape = (1, cfg.num_key_value_heads, capacity, cfg.hidden_size // cfg.num_attention_heads)
        self.keys = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.num_hidden_layers)]
        self.values = [torch.zeros_like(k) for k in self.keys]
        self.positions = None
        self.length = 0

    def update(self, key_states, value_states, layer_idx, **kwargs):
        self.keys[layer_idx].index_copy_(2, self.positions, key_states)
        self.values[layer_idx].index_copy_(2, self.positions, value_states)
        return self.keys[layer_idx], self.values[layer_idx]

    def get_seq_length(self):
        return self.length

    def rewind(self, length):
        if not 0 <= length <= self.length:
            raise ValueError("只能回退到已有KV前缀")
        self.length = length

    def release(self):
        # 预分配缓冲区保留，但任何请求均不能访问上一请求的有效历史。
        self.length = 0


@dataclass
class Captured:
    graph: object
    ids: torch.Tensor
    positions: torch.Tensor
    output: torch.Tensor


class ModelRunner:
    def __init__(self, model, capacity=640, graph_widths=(1, 2, 3, 4, 5, 6, 7, 8, 9), use_graph=True):
        self.model = model
        self.device = next(model.parameters()).device
        self.capacity = capacity
        self.cache = FixedKV(model, capacity)
        self.key_positions = torch.arange(capacity, device=self.device)
        self.graphs = {}
        self.graph_pool = torch.cuda.graph_pool_handle() if use_graph else None
        self.graph_enabled = use_graph
        if use_graph and self.device.type != "cuda":
            raise ValueError("CUDA Graph要求CUDA设备")
        if use_graph:
            for width in graph_widths:
                self.capture(width)

    def body(self, ids, positions):
        self.cache.positions = positions.flatten()
        mask = self.key_positions[None, :] <= positions.flatten()[:, None]
        out = self.model(input_ids=ids, position_ids=positions,
                         attention_mask={"full_attention": mask[None, None]},
                         cache=self.cache, use_cache=True, logits_to_keep=ids.shape[1])
        # 把argmax也捕获；CPU仅接收极小的token ID张量。
        return out.logits[0].argmax(-1)

    @torch.inference_mode()
    def capture(self, width):
        ids = torch.zeros((1, width), dtype=torch.long, device=self.device)
        positions = torch.arange(width, device=self.device).unsqueeze(0)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.body(ids, positions)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.graph_pool):
            output = self.body(ids, positions)
        self.graphs[width] = Captured(graph, ids, positions, output)
        self.cache.release()

    @torch.inference_mode()
    def prefill(self, history):
        if not history or len(history) > self.capacity:
            raise ValueError("prefill长度超出KV容量")
        out = self.model(input_ids=torch.tensor([history], device=self.device), use_cache=True, logits_to_keep=1)
        for i, layer in enumerate(out.cache.layers):
            self.cache.keys[i][:, :, :len(history)].copy_(layer.keys)
            self.cache.values[i][:, :, :len(history)].copy_(layer.values)
        self.cache.length = len(history)
        return out.logits[0, -1].argmax().item()

    @torch.inference_mode()
    def step(self, ids):
        width, offset = len(ids), self.cache.length
        if not width or offset + width > self.capacity:
            raise ValueError("forward超出KV容量")
        positions = torch.arange(offset, offset + width, device=self.device).unsqueeze(0)
        inputs = torch.tensor([ids], device=self.device)
        if width in self.graphs:
            captured = self.graphs[width]
            captured.ids.copy_(inputs)
            captured.positions.copy_(positions)
            captured.graph.replay()
            result = captured.output.tolist()
        else:
            result = self.body(inputs, positions).tolist()
        self.cache.length += width
        return result

    def close(self):
        self.graphs.clear()
        self.cache.release()
        self.cache.keys.clear()
        self.cache.values.clear()
        self.graph_pool = None


class FastDecoder:
    """每次只运行一个请求；图和缓冲区是进程级资产，请求有效长度独立。"""
    def __init__(self, original, use_graph=True):
        self.original = original
        self.device = original.device
        self.tokenizer = original.tokenizer
        self.target = ModelRunner(original.target, use_graph=use_graph)
        self.draft = ModelRunner(original.draft, graph_widths=(1, 2), use_graph=use_graph)
        self.live_caches = 0

    @torch.inference_mode()
    def calibrate(self, repeats=5):
        """仅测合成合法输入的硬件耗时，不使用测试提示词或接受率。"""
        measurements = dict(target={}, draft={}, draft_prefill={})
        for label, runner, widths in (("target", self.target, range(1, 10)), ("draft", self.draft, (1, 2))):
            runner.prefill([1] * 32)
            for width in widths:
                values = []
                for _ in range(repeats):
                    runner.cache.rewind(32)
                    begin = time.perf_counter()
                    runner.step([1] * width)
                    values.append((time.perf_counter() - begin) * 1000)
                measurements[label][width] = statistics.median(values)
            runner.cache.release()
        for length in (32, 256):
            values = []
            for _ in range(3):
                begin = time.perf_counter()
                self.draft.prefill([1] * length)
                values.append((time.perf_counter() - begin) * 1000)
            measurements["draft_prefill"][length] = statistics.median(values)
        self.draft.cache.release()
        return measurements

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens=64, eos_ids=(), policy=None):
        ids, eos = list(ids), set(eos_ids)
        policy = Policy("direct") if policy is None else policy
        if policy.name not in ("direct", "fixed", "cost"):
            raise ValueError("快速后端目前支持direct/fixed/cost")
        if policy.steps:
            raise ValueError("每请求使用新策略")
        if not ids or len(ids) > self.original.max_input or any(type(t) is not int or not 0 <= t < self.original.target.config.vocab_size for t in ids):
            raise ValueError("非法输入")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= self.original.max_output:
            raise ValueError("非法输出预算")
        if len(ids) + max_new_tokens > min(self.target.capacity, self.original.target.config.max_position_embeddings, self.original.draft.config.max_position_embeddings):
            raise ValueError("超出位置或KV容量")
        if any(type(t) is not int or not 0 <= t < self.original.target.config.vocab_size for t in eos):
            raise ValueError("非法EOS")
        if hasattr(policy, "set_context"):
            policy.set_context(len(ids), max_new_tokens)
        self.target.cache.release()
        self.draft.cache.release()
        self.original.sync()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        history, generated, ready, rounds = ids.copy(), [], [], []
        try:
            first = self.target.prefill(history)
            self.live_caches = 1
            ttft = (time.perf_counter() - start) * 1000
            generated.append(first)
            history.append(first)
            ready.append(ttft)
            while len(generated) < max_new_tokens and generated[-1] not in eos:
                begin = time.perf_counter()
                control = time.perf_counter()
                k = policy.choose(max_new_tokens - len(generated))
                controller_ms = (time.perf_counter() - control) * 1000
                proposed, draft_calls, sync_tokens, draft_prefill = [], 0, 0, False
                draft_start = time.perf_counter()
                for _ in range(k):
                    if self.draft.cache.length == 0:
                        draft_prefill = True
                        sync_tokens = len(history)
                        token = self.draft.prefill(history)
                    else:
                        unseen = (history + proposed)[self.draft.cache.length:]
                        sync_tokens = max(sync_tokens, len(unseen))
                        token = self.draft.step(unseen)[-1]
                    proposed.append(token)
                    draft_calls += 1
                    self.live_caches = 2
                    if token in eos:
                        break
                draft_ms = (time.perf_counter() - draft_start) * 1000 if k else 0.
                verify_start = time.perf_counter()
                if self.target.cache.length != len(history) - 1:
                    raise RuntimeError("目标KV长度失配")
                choices = self.target.step([history[-1]] + proposed)
                verify_ms = (time.perf_counter() - verify_start) * 1000
                accepted = 0
                while accepted < len(proposed) and proposed[accepted] == choices[accepted]:
                    accepted += 1
                emitted = []
                for token in proposed[:accepted] + [choices[accepted]]:
                    if len(generated) == max_new_tokens:
                        break
                    generated.append(token)
                    history.append(token)
                    emitted.append(token)
                    if token in eos:
                        break
                self.target.cache.rewind(len(history) - 1)
                self.draft.cache.rewind(min(self.draft.cache.length, len(history) - 1))
                round_ms = (time.perf_counter() - begin) * 1000
                control = time.perf_counter()
                observation = Observation(len(proposed), accepted, len(emitted), draft_ms, verify_ms, round_ms)
                if hasattr(policy, "observe_timed"):
                    policy.observe_timed(observation, draft_prefill=draft_prefill, sync_tokens=sync_tokens)
                else:
                    policy.observe(observation)
                controller_ms += (time.perf_counter() - control) * 1000
                ready.extend([(time.perf_counter() - start) * 1000] * len(emitted))
                rounds.append(dict(proposed=len(proposed), accepted=accepted, emitted=len(emitted),
                                   draft_ms=draft_ms, verify_ms=verify_ms, round_ms=round_ms,
                                   controller_ms=controller_ms, draft_forwards=draft_calls,
                                   target_cache_length=self.target.cache.length,
                                   draft_cache_length=self.draft.cache.length,
                                   draft_prefill=draft_prefill, draft_sync_tokens=sync_tokens,
                                   prediction=policy.last_prediction))
            self.original.sync()
            elapsed = (time.perf_counter() - start) * 1000
            return Result(generated, "eos" if generated[-1] in eos else "length", elapsed, ttft, ready, rounds,
                          torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0,
                          torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else 0,
                          len(ids), policy.name)
        finally:
            self.target.cache.release()
            self.draft.cache.release()
            self.live_caches = 0

    def close(self):
        self.target.close()
        self.draft.close()

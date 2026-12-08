"""Single-request CUDA Graph decode, with fixed-address KV and GPU token feedback.

Independently implemented after reading nano-vLLM's model_runner.py. The regular
Engine keeps its continuous-batching API; this runner is a measured latency path.
"""
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AttentionInterface
from types import SimpleNamespace

P3 = Path(__file__).resolve().parent.parent / '03_CUDA_Decode_Attention优化'
if str(P3) not in sys.path:
    sys.path.insert(0, str(P3))
from attention import load_extension


class GraphKV:
    """Fixed backing storage; one explicit GPU position shared by all layers."""
    def __init__(self,model,capacity,positions):
        p=next(model.parameters());c=model.config
        shape=(1,c.num_key_value_heads,capacity,c.hidden_size//c.num_attention_heads)
        self.positions=positions
        self.layers=[SimpleNamespace(keys=torch.zeros(shape,device=p.device,dtype=p.dtype),
                                     values=torch.zeros(shape,device=p.device,dtype=p.dtype))
                     for _ in range(c.num_hidden_layers)]

    def update(self,key_states,value_states,layer_idx,**kwargs):
        layer=self.layers[layer_idx]
        layer.keys.index_copy_(2,self.positions.flatten(),key_states)
        layer.values.index_copy_(2,self.positions.flatten(),value_states)
        return layer.keys,layer.values

    def get_seq_length(self):
        return self.positions[0,0]


class GraphRunner:
    """One active request, full-attention Qwen2, FP16/FP32, no padding/training.

    Capture/setup is explicit and measured separately. Reusing the runner resets
    every layer's logical length, so stale cached suffixes are never visible.
    """
    def __init__(self, model, capacity=2048, max_output=128, backend='custom'):
        if (model.training or model.config.model_type != 'qwen2'
                or getattr(model.config, 'use_sliding_window', False)
                or backend not in ['custom', 'sdpa', 'cuda'] or not 2 <= capacity <= 8192
                or not 1 <= max_output <= capacity):
            raise ValueError('Unsupported graph model/configuration')
        self.model, self.capacity, self.max_output, self.backend = model, capacity, max_output, backend
        self.device = next(model.parameters()).device
        if self.device.type != 'cuda':
            raise ValueError('CUDA Graph runner requires CUDA')
        load_extension()
        self.positions=torch.ones((1,1),device=self.device,dtype=torch.long)
        self.valid_length=torch.ones((),device=self.device,dtype=torch.long)
        self.cache = GraphKV(model,capacity,self.positions)
        dtype = next(model.parameters()).dtype
        dim = model.config.hidden_size // model.config.num_attention_heads
        self.input_ids = torch.zeros(1, 1, device=self.device, dtype=torch.long)
        self.output_ids = torch.zeros(max(max_output, 8), device=self.device, dtype=torch.long)
        self.output_index = torch.zeros(1, device=self.device, dtype=torch.long)
        self.uncertain=torch.zeros((),device=self.device,dtype=torch.bool)
        self.margin_guard=0.125
        self.key_positions = torch.arange(capacity, device=self.device).view(1, 1, 1, -1)
        self.identifier = 'p3_graph_' + backend + '_' + str(id(self))
        AttentionInterface.register(self.identifier, self._attention)
        self.graph = None
        self.capture_ms = None
        self.closed = False

    def _attention(self, module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        if query.shape[2] != 1 or attention_mask is not None or dropout or module.training:
            raise ValueError('Captured path requires one unmasked full-attention decode token')
        length = self.valid_length
        if self.backend == 'custom':
            from triton_attention import triton_decode
            output = triton_decode(query,key,value,length=length,chunk=128,
                                   tensor_cores=True,scale=scaling)
        elif self.backend == 'cuda':
            output = torch.ops.gqa_decode_p3.cached(query, key, value, length, 256,
                                                   query.shape[-1] ** -0.5 if scaling is None else scaling)
        else:
            mask = self.key_positions < length
            packed = query.reshape(query.shape[0],key.shape[1],query.shape[1]//key.shape[1],query.shape[-1])
            output = F.scaled_dot_product_attention(packed,key,value,attn_mask=mask,
                                                    is_causal=False,scale=scaling).reshape_as(query)
        return output.transpose(1, 2).contiguous(), None

    def _step(self):
        self.valid_length.copy_(self.positions[0,0])
        self.valid_length.add_(1)
        result = self.model(input_ids=self.input_ids, cache=self.cache, use_cache=True,
                            position_ids=self.positions,attention_mask={'full_attention': None}, logits_to_keep=1)
        self.last_logits = result.logits
        top=result.logits[:,-1].topk(2,dim=-1)
        token=top.indices[:,:1]
        self.uncertain.logical_or_((top.values[:,0]-top.values[:,1]<self.margin_guard).any())
        self.output_ids.index_copy_(0, self.output_index, token.flatten())
        self.input_ids.copy_(token)
        self.output_index.add_(1)
        self.positions.add_(1)

    @torch.inference_mode()
    def capture(self):
        if self.closed:
            raise RuntimeError('Runner already closed')
        start = time.perf_counter()
        self.model.set_attn_implementation(self.identifier)
        # Warm all operators outside capture on a side stream.
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.positions.fill_(1)
                self.output_index.zero_()
                self._step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        self.positions.fill_(1)
        self.output_index.zero_()
        with torch.cuda.graph(self.graph):
            self._step()
        torch.cuda.synchronize(self.device)
        self.capture_ms = (time.perf_counter() - start) * 1000

    @torch.inference_mode()
    def generate(self, ids, count=64, eos_ids=()):
        if self.graph is None or self.closed:
            raise RuntimeError('Call capture() on an open runner before generate()')
        if (ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1 or ids.device != self.device
                or ids.dtype != torch.long or not 1 <= count <= self.max_output
                or ids.shape[1] + count - 1 > self.capacity):
            raise ValueError('Invalid input/output budget for graph bucket')
        eos_ids = set(eos_ids)
        self.model.set_attn_implementation('sdpa')
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        # Real prefill uses the same SDPA model path as the eager comparator.
        result = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        first = result.logits[:, -1].argmax(-1, keepdim=True)
        for static, dynamic in zip(self.cache.layers, result.cache.layers):
            static.keys[:, :, :ids.shape[1]].copy_(dynamic.keys)
            static.values[:, :, :ids.shape[1]].copy_(dynamic.values)
        self.positions.fill_(ids.shape[1])
        self.input_ids.copy_(first)
        self.output_ids[0].copy_(first.squeeze())
        self.output_index.fill_(1)
        self.uncertain.zero_()
        del result
        torch.cuda.synchronize(self.device)
        prefill = time.perf_counter() - start
        decode_start = time.perf_counter()
        emitted = 1
        try:
            if not eos_ids or first.item() not in eos_ids:
                for _ in range(count - 1):
                    self.graph.replay()
                    emitted += 1
                    if eos_ids and self.input_ids.item() in eos_ids:
                        break
            torch.cuda.synchronize(self.device)
            decode = time.perf_counter() - decode_start
            tokens = self.output_ids[:emitted].cpu().tolist()
            length = int(self.positions.item())
            fallback=bool(self.uncertain.item())
            if fallback:
                # Nothing has been streamed: re-run the canonical path before returning.
                fallback_start=time.perf_counter()
                result=self.model(input_ids=ids,use_cache=True,logits_to_keep=1)
                reference_cache=result.cache
                next_id=result.logits[:,-1].argmax(-1,keepdim=True)
                reference=[next_id]
                for _ in range(count-1):
                    if eos_ids and next_id.item() in eos_ids:break
                    result=self.model(input_ids=next_id,cache=reference_cache,use_cache=True,logits_to_keep=1)
                    reference_cache=result.cache
                    next_id=result.logits[:,-1].argmax(-1,keepdim=True)
                    reference.append(next_id)
                torch.cuda.synchronize(self.device)
                tokens=torch.cat(reference,dim=1)[0].tolist()
                length=reference_cache.get_seq_length()
                decode+=time.perf_counter()-fallback_start
                del result,reference_cache,reference,next_id
            return {'token_ids': tokens, 'prefill_ms': prefill * 1000, 'decode_ms': decode * 1000,
                    'total_ms': (prefill + decode) * 1000,
                    'decode_step_ms': decode * 1000 / max(len(tokens) - 1, 1),
                    'cache_length': length, 'capacity': self.capacity, 'mode': 'graph_' + self.backend,
                    'near_tie_fallback':fallback,'margin_guard':self.margin_guard,
                    'peak_allocated_MiB': torch.cuda.max_memory_allocated(self.device) / 2**20}
        finally:
            # Logical ownership ends with the request, including failed replays.
            self.positions.zero_()
            self.valid_length.zero_()
            self.uncertain.zero_()
            self.output_index.zero_()

    def close(self):
        if not self.closed:
            torch.cuda.synchronize(self.device)
            self.model.set_attn_implementation('sdpa')
            # Remove the bound-method reference from the registry to release KV.
            AttentionInterface._global_mapping.pop(self.identifier, None)
            self.graph = self.cache = None
            self.last_logits = None
            self.input_ids = self.output_ids = self.output_index = self.key_positions = None
            self.positions=self.valid_length=None
            self.uncertain=None
            self.closed = True

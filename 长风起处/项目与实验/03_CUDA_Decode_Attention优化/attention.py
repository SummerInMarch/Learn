"""PyTorch interface to the inference-only CUDA GQA decode operator."""
import os
import sys
import json
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
_loaded = False
_policy_v2 = None


def load_extension(verbose=False):
    """Compile once; cache binaries outside the repository, one compiler job."""
    global _loaded
    if _loaded:
        return
    os.environ.setdefault('CUDA_HOME', str(Path.home() / 'cuda-12.6'))
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.9')
    os.environ.setdefault('MAX_JOBS', '1')
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
    from torch.utils.cpp_extension import load
    load(name='gqa_decode_p3', sources=[str(ROOT / 'csrc/decode.cu')],
         extra_cuda_cflags=['-O3', '-lineinfo', '--ptxas-options=-v'],
         extra_cflags=['-O3'], is_python_module=False, verbose=verbose)
    _loaded = True


def choose_chunk(q, k):
    """Historical v1 rule, retained for matched pre/post comparisons."""
    length = k.shape[2]
    return 0 if length <= 256 else 128


def choose_strategy(q,k):
    """Frozen v2 policy from disjoint tuning lengths; no test-time autotuning."""
    global _policy_v2
    if q.dtype==torch.float32:
        return 'vectorsingle' if k.shape[2]<=256 else 'vector256'
    if _policy_v2 is None:
        _policy_v2=json.loads((ROOT/'results/v2/policy.json').read_text(encoding='utf-8'))['selected']
    key=f'{q.shape[-1]}:{"gqa" if q.shape[1]>k.shape[1] else "mha"}:{"short" if k.shape[2]<=256 else "long"}'
    return _policy_v2.get(key,'triton128')


def decode_attention(q, k, v, *, strategy='auto', scale=None):
    """Q [B,Hq,1,D], K/V [B,Hkv,T,D]; all cached positions are visible.

    FP16/FP32, D=64/128/256, T<=8192, same device/dtype, last stride 1.
    Supports outer strides; no mask, dropout, training, or nonfinite inputs.
    """
    if strategy in ['auto','auto_v2']:
        strategy=choose_strategy(q,k)
    if strategy=='auto_v1':
        strategy='single' if choose_chunk(q,k)==0 else 'split128'
    if strategy.startswith(('triton', 'tensor')):
        from triton_attention import triton_decode
        tensor_cores = strategy.startswith('tensor')
        return triton_decode(q,k,v,chunk=int(strategy[6:]),tensor_cores=tensor_cores,scale=scale)
    vectorized = strategy.startswith('vector')
    if vectorized:
        suffix = strategy.removeprefix('vector')
        strategy = 'single' if suffix == 'single' else 'split' + suffix
    choices = {'single': 0, 'split128': 128, 'split256': 256,
               'split512': 512, 'split1024': 1024}
    if strategy == 'auto':
        chunk = choose_chunk(q, k)
    elif strategy in choices:
        chunk = choices[strategy]
    else:
        raise ValueError('Unknown attention strategy: ' + strategy)
    load_extension()
    operation = torch.ops.gqa_decode_p3.vector if vectorized else torch.ops.gqa_decode_p3.forward
    return operation(q, k, v, chunk,
                                         q.shape[-1] ** -0.5 if scale is None else scale)


def reference_attention(q, k, v, *, scale=None):
    """Independent FP64 math reference; intended for correctness, not timing."""
    groups = q.shape[1] // k.shape[1]
    query = q.double().reshape(q.shape[0], k.shape[1], groups, q.shape[-1])
    factor = q.shape[-1] ** -0.5 if scale is None else scale
    scores = torch.einsum('bhgd,bhtd->bhgt', query, k.double()) * factor
    output = torch.einsum('bhgt,bhtd->bhgd', scores.softmax(-1), v.double())
    return output.reshape_as(q)


def sdpa_attention(q, k, v):
    """Native GQA SDPA; a one-token decode query must use is_causal=False."""
    return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)


def row_operation(x, kind='softmax', eps=1e-6):
    load_extension()
    return torch.ops.gqa_decode_p3.exercise(x, {'sum': 0, 'softmax': 1, 'rmsnorm': 2}[kind], eps)


if __name__ == '__main__':
    load_extension(verbose=True)
    with torch.inference_mode():
        q = torch.randn(1, 14, 1, 64, device='cuda', dtype=torch.float16)
        k = torch.randn(1, 2, 1025, 64, device='cuda', dtype=q.dtype)
        v = torch.randn_like(k)
        y = decode_attention(q, k, v)
        print('max absolute error:', (y.double() - reference_attention(q, k, v)).abs().max().item())

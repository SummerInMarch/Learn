"""Small foreground demo, checked against FP64 and timed on the real GPU."""
import argparse
import statistics

import torch

from attention import decode_attention, load_extension, reference_attention, sdpa_attention
from common import errors, graph_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--length', type=int, default=1025)
    args = parser.parse_args()
    if not 1 <= args.length <= 8192:
        parser.error('length must be in [1,8192]')
    load_extension()
    torch.manual_seed(7)
    q = torch.randn(1, 14, 1, 64, device='cuda', dtype=torch.float16)
    k = torch.randn(1, 2, args.length, 64, device='cuda', dtype=q.dtype)
    v = torch.randn_like(k)
    expected = reference_attention(q, k, v)
    print('Q:', tuple(q.shape), 'KV:', tuple(k.shape), 'dtype:', q.dtype)
    for name in ['single', 'auto', 'sdpa_auto']:
        fn = (lambda: sdpa_attention(q, k, v)) if name == 'sdpa_auto' else (
            lambda name=name: decode_attention(q, k, v, strategy=name))
        actual = fn()
        torch.testing.assert_close(actual.double(), expected, atol=2e-3, rtol=2e-3)
        samples = graph_samples(fn, repeats=3, iterations=20)
        print(f'{name:10s} graph={statistics.median(samples):.3f} us  error={errors(actual, expected)}')
    print('All checked against independent FP64 attention; process exit releases tensors.')


if __name__ == '__main__':
    with torch.inference_mode():
        main()

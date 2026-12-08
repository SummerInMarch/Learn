"""Export real CUDA timelines, plus a small target for Nsight/sanitizer."""
import argparse
import statistics

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention import decode_attention, load_extension, reference_attention, sdpa_attention
from common import RESULTS, environment, errors, save_json


def workload(strategy, length=4097):
    q = torch.randn(1, 14, 1, 64, device='cuda', dtype=torch.float16)
    k = torch.randn(1, 2, length, 64, device='cuda', dtype=q.dtype)
    v = torch.randn_like(k)
    for _ in range(3):
        output = decode_attention(q, k, v, strategy=strategy)
    torch.cuda.synchronize()
    torch.testing.assert_close(output.double(), reference_attention(q, k, v), atol=2e-3, rtol=2e-3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', choices=['timeline', 'single', 'split128', 'sanitize'], default='timeline')
    args = parser.parse_args()
    load_extension()
    if args.target != 'timeline':
        if args.target == 'sanitize':
            # Exercise split tails, largest D, maximum shared memory and strided KV.
            for length, dim in [(1, 64), (129, 128), (1025, 256), (8192, 256)]:
                q = torch.randn(2, 6, 1, dim, device='cuda', dtype=torch.float16)
                k = torch.randn(2, 2, length * 2, dim, device='cuda', dtype=q.dtype)[:, :, ::2]
                v = torch.randn_like(k)
                for strategy in ['single', 'split128', 'split512']:
                    output = decode_attention(q, k, v, strategy=strategy)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(output.double(), reference_attention(q, k, v), atol=2e-3, rtol=2e-3)
        else:
            workload(args.target)
        print('Target completed:', args.target, flush=True)
        return
    summaries = []
    for length in [128, 4097]:
        q = torch.randn(1, 14, 1, 64, device='cuda', dtype=torch.float16)
        k = torch.randn(1, 2, length, 64, device='cuda', dtype=q.dtype)
        v = torch.randn_like(k)
        methods = {'single': lambda: decode_attention(q, k, v, strategy='single'),
                   'split128': lambda: decode_attention(q, k, v, strategy='split128'),
                   'sdpa_auto': lambda: sdpa_attention(q, k, v)}
        for name, fn in methods.items():
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA],
                                        record_shapes=True) as prof:
                with torch.profiler.record_function(f'{name}_T{length}'):
                    for _ in range(20):
                        output = fn()
                    torch.cuda.synchronize()
            path = RESULTS / f'timeline_{name}_{length}.json'
            prof.export_chrome_trace(str(path))
            events = [{'name': event.name, 'device_us': event.device_time_total}
                      for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA]
            summaries.append({'length': length, 'method': name, 'cuda_events': events,
                              'calls': 20, 'trace': path.name})
    save_json('profiling.json', {'environment': environment(), 'records': summaries,
                                'note': 'Instrumented timelines explain kernel launches; not benchmark latencies.'})
    print('Saved six CUDA timelines', flush=True)


if __name__ == '__main__':
    with torch.inference_mode():
        main()

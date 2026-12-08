"""Tune on disjoint lengths, then measure a frozen policy on test shapes."""
import argparse
import gc
import math
import random
import statistics

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention import decode_attention, load_extension, reference_attention, sdpa_attention
from common import RESULTS, STRATEGIES, environment, errors, graph_samples, save_json, wall_samples


def call_sdpa(q, k, v, backend):
    with sdpa_kernel(backend):
        return sdpa_attention(q, k, v)


def inputs(shape):
    batch, hq, hkv, length, dim = shape
    return (torch.randn(batch, hq, 1, dim, device='cuda', dtype=torch.float16),
            torch.randn(batch, hkv, length, dim, device='cuda', dtype=torch.float16),
            torch.randn(batch, hkv, length, dim, device='cuda', dtype=torch.float16))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['tune', 'test'], default='test')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=20)
    args = parser.parse_args()
    torch.manual_seed(20261204 if args.phase == 'tune' else 20261205)
    rng = random.Random(20261203)
    load_extension()
    meta = environment()
    if args.phase == 'tune':
        shapes = [(b, hq, hkv, length, d) for b in [1, 4]
                  for hq, hkv, d in [(14, 2, 64), (16, 4, 128)] for length in [192, 768, 3072]]
        names = STRATEGIES[:-1]
    else:
        if not (RESULTS / 'policy.json').exists():
            raise RuntimeError('Run evaluate.py --phase tune first to freeze the policy')
        shapes = [(b, hq, hkv, length, d) for b in [1, 2, 4]
                  for hq, hkv, d in [(14, 2, 64), (16, 4, 128), (8, 8, 64), (16, 2, 256)]
                  for length in [1, 31, 128, 512, 1025, 2048, 4097, 8192]]
        names = STRATEGIES + ['sdpa_auto', 'sdpa_flash', 'sdpa_math']
    records = []
    for index, shape in enumerate(shapes):
        q, k, v = inputs(shape)
        expected = reference_attention(q, k, v)
        functions = {name: (lambda name=name: decode_attention(q, k, v, strategy=name))
                     for name in STRATEGIES}
        functions.update({'sdpa_auto': lambda: sdpa_attention(q, k, v),
                          'sdpa_flash': lambda: call_sdpa(q, k, v, SDPBackend.FLASH_ATTENTION),
                          'sdpa_math': lambda: call_sdpa(q, k, v, SDPBackend.MATH)})
        order = names.copy()
        rng.shuffle(order)
        row = {'shape': list(shape), 'measurements': {}, 'order': order}
        for name in order:
            fn = functions[name]
            try:
                actual = fn()
                torch.testing.assert_close(actual.double(), expected, atol=2e-3, rtol=2e-3)
                error = errors(actual, expected)
                samples = graph_samples(fn, args.repeats, args.iterations)
                eager = wall_samples(fn, repeats=3, iterations=30)
                # Unique logical KV bytes/time, NOT measured DRAM transactions.
                unique_bytes = (k.numel() + v.numel()) * k.element_size()
                row['measurements'][name] = {
                    'status': 'passed', **error, 'graph_us': samples, 'eager_wall_us': eager,
                    'graph_median_us': statistics.median(samples),
                    'eager_median_us': statistics.median(eager),
                    'logical_kv_GBs': unique_bytes / statistics.median(samples) / 1000,
                }
            except (RuntimeError, NotImplementedError) as exc:
                if name not in ['sdpa_flash']:
                    raise
                row['measurements'][name] = {'status': 'unavailable', 'reason': str(exc)}
        records.append(row)
        print(f'{args.phase} {index + 1}/{len(shapes)} {shape}', flush=True)
        save_json(args.phase + '_evaluation.json', {'environment': meta, 'phase': args.phase,
                  'repeats': args.repeats, 'iterations': args.iterations, 'records': records,
                  'complete': len(records) == len(shapes)})
        del q, k, v, expected, functions, actual, fn
        gc.collect()
        torch.cuda.empty_cache()
    if args.phase == 'tune':
        candidates = []
        for threshold in [256, 512, 1024]:
            for chunk in [128, 256, 512, 1024]:
                ratios = []
                for row in records:
                    selected = 'single' if row['shape'][3] <= threshold else f'split{chunk}'
                    timings = row['measurements']
                    best = min(m['graph_median_us'] for m in timings.values())
                    ratios.append(timings[selected]['graph_median_us'] / best)
                candidates.append({'threshold': threshold, 'chunk': chunk,
                                   'geomean_regret': math.exp(statistics.mean(map(math.log, ratios)))})
        selected = min(candidates, key=lambda item: item['geomean_regret'])
        save_json('policy.json', {'selected': selected, 'candidates': candidates,
                                 'training_lengths': [192, 768, 3072],
                                 'selection_metric': 'minimum geometric mean graph latency / best custom candidate',
                                 'frozen_before_test': True})
        print('Frozen policy:', selected, flush=True)


if __name__ == '__main__':
    with torch.inference_mode():
        main()

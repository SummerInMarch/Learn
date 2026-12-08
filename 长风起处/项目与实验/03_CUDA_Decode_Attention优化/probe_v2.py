"""Development-only probe: never use these cases as the final held-out test."""
import statistics
import torch
from attention import decode_attention, load_extension, reference_attention, sdpa_attention
from common import graph_samples, wall_samples, save_json


def main():
    load_extension()
    records = []
    for dtype in [torch.float16, torch.float32]:
        for dim in [64, 128, 256]:
            for length in [1, 129, 777, 3072]:
                q = torch.randn(1, 14, 1, dim, device='cuda', dtype=dtype)
                k = torch.randn(1, 2, length, dim, device='cuda', dtype=dtype)
                v = torch.randn_like(k)
                expected = reference_attention(q, k, v)
                for name in ['vectorsingle', 'vector128', 'vector256', 'vector512', 'vector1024']:
                    actual = decode_attention(q, k, v, strategy=name)
                    torch.testing.assert_close(actual.double(), expected,
                        atol=0.002 if dtype == torch.float16 else 2e-5,
                        rtol=0.002 if dtype == torch.float16 else 2e-5)
    for batch, hq, hkv, dim in [(1,14,2,64), (1,16,4,128), (4,16,2,256)]:
        for length in [192,768,3072]:
            q = torch.randn(batch, hq, 1, dim, device='cuda', dtype=torch.float16)
            k = torch.randn(batch, hkv, length, dim, device='cuda', dtype=q.dtype)
            v = torch.randn_like(k)
            data = {'shape':[batch,hq,hkv,length,dim], 'timings':{}}
            for name in ['auto','vectorsingle','vector128','vector256','vector512','vector1024','sdpa']:
                fn = (lambda: sdpa_attention(q,k,v)) if name=='sdpa' else (
                    lambda name=name: decode_attention(q,k,v,strategy=name))
                us = statistics.median(graph_samples(fn,repeats=3,iterations=10))
                wall = statistics.median(wall_samples(fn,repeats=3,iterations=30))
                data['timings'][name] = {'graph_us':us,'eager_us':wall}
            print(data,flush=True)
            records.append(data)
    save_json('probe_v2.json',records)


if __name__=='__main__':
    with torch.inference_mode(): main()

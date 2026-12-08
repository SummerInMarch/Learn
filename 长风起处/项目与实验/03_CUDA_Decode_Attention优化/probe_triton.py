"""Development tuning of independent SIMT/Tensor-Core kernel candidates."""
import statistics
import torch
from attention import decode_attention,reference_attention,sdpa_attention
from common import graph_samples,save_json

def main():
    records=[]
    for hq,hk,dim in [(14,2,64),(16,4,128),(16,2,256)]:
        for length in [192,768,3072]:
            q=torch.randn(1,hq,1,dim,device='cuda',dtype=torch.float16)
            k=torch.randn(1,hk,length,dim,device='cuda',dtype=q.dtype);v=torch.randn_like(k)
            expected=reference_attention(q,k,v)
            row={'shape':[1,hq,hk,length,dim],'timings':{}}
            for name in ['triton128','triton256','tensor128','tensor256','vector256','sdpa']:
                fn=(lambda:sdpa_attention(q,k,v)) if name=='sdpa' else (
                    lambda name=name:decode_attention(q,k,v,strategy=name))
                try:
                    y=fn()
                    torch.testing.assert_close(y.double(),expected,atol=0.002,rtol=0.002)
                    row['timings'][name]=statistics.median(graph_samples(fn,repeats=3,iterations=20))
                except Exception as error:
                    row['timings'][name]={'error':str(error)}
            records.append(row);print(row,flush=True)
    save_json('probe_triton.json',records)

if __name__=='__main__':
    with torch.inference_mode():main()

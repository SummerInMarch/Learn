"""Real kernel launch evidence for the new vector/SIMT/GQA implementations."""
import json,torch
from attention import decode_attention,sdpa_attention
from common import ROOT,environment

def main():
 rows=[];out=ROOT/'results/v2'
 for length in [63,1536]:
  q=torch.randn(1,14,1,64,device='cuda',dtype=torch.float16)
  k=torch.randn(1,2,length,64,device='cuda',dtype=q.dtype);v=torch.randn_like(k)
  for method in ['auto_v1','vector256','auto_v2','sdpa_auto']:
   fn=(lambda:sdpa_attention(q,k,v)) if method=='sdpa_auto' else (
        lambda method=method:decode_attention(q,k,v,strategy=method))
   for _ in range(10):fn()
   torch.cuda.synchronize()
   with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
    for _ in range(20):result=fn()
    torch.cuda.synchronize()
   name=f'timeline_{method}_{length}.json';prof.export_chrome_trace(str(out/name))
   trace=json.loads((out/name).read_text(encoding='utf-8'))
   kernels=[e for e in trace['traceEvents'] if e.get('cat')=='kernel']
   first={e['name']:e['args'] for e in kernels}
   rows.append({'method':method,'length':length,'trace':name,'kernel_events':len(kernels),'launches':first})
 (out/'profiling.json').write_text(json.dumps({'environment':environment(),'records':rows},indent=2),encoding='utf-8')
 print('Saved eight v2 CUDA timelines')

if __name__=='__main__':
 with torch.inference_mode():main()

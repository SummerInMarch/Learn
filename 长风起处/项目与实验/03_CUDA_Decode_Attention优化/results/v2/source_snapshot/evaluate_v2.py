"""Round-interleaved comparisons; independent tune/test lengths, no T=1 headline."""
import argparse
import gc
import hashlib
import json
import math
import random
import statistics
import time

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from attention import decode_attention,reference_attention,sdpa_attention
from common import ROOT,environment,errors

OUT=ROOT/'results/v2'
CONFIGS=[(14,2,64),(16,4,128),(16,2,256),(8,8,64)]
CANDIDATES=['vector256','triton128','triton256','tensor128']


def bucket(shape):
    b,hq,hk,t,d=shape
    return f'{d}:{"gqa" if hq>hk else "mha"}:{"short" if t<=256 else "long"}'


def save(name,data):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def flash(q,k,v):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):return sdpa_attention(q,k,v)


def capture(fn):
    for _ in range(10):fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(16):out=fn()
    return graph,out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['tune','test'],default='test')
    p.add_argument('--rounds',type=int,default=9)
    p.add_argument('--iterations',type=int,default=25)
    args=p.parse_args()
    if args.rounds<3 or args.iterations<1:p.error('rounds>=3, iterations>=1 required')
    rng=random.Random(20261204);torch.manual_seed(20261204)
    tune=args.phase=='tune'
    shapes=[(b,hq,hk,t,d) for b in ([1,4] if tune else [1,2,4])
            for hq,hk,d in CONFIGS for t in ([192,768,3072] if tune else [63,255,513,1536,4095,8191])]
    names=CANDIDATES if tune else ['auto_v1',*CANDIDATES,'auto_v2','sdpa_auto','sdpa_flash']
    policy=None if tune else json.loads((OUT/'policy.json').read_text(encoding='utf-8'))
    meta=environment()
    records=[]
    for index,shape in enumerate(shapes):
        b,hq,hk,t,d=shape
        q=torch.randn(b,hq,1,d,device='cuda',dtype=torch.float16)
        k=torch.randn(b,hk,t,d,device='cuda',dtype=q.dtype);v=torch.randn_like(k)
        expected=reference_attention(q,k,v)
        functions={name:(lambda name=name:decode_attention(q,k,v,strategy=(policy['selected'][bucket(shape)]
            if name=='auto_v2' else 'auto' if name=='auto_v1' else name))) for name in names}
        if not tune:functions.update(sdpa_auto=lambda:sdpa_attention(q,k,v),sdpa_flash=lambda:flash(q,k,v))
        data={};graphs={}
        for name,fn in functions.items():
            actual=fn();torch.testing.assert_close(actual.double(),expected,atol=0.002,rtol=0.002)
            graphs[name]=capture(fn)
            data[name]={'graph_us':[],'eager_us':[],**errors(actual,expected)}
        orders=[]
        for repeat in range(args.rounds):
            order=names.copy();rng.shuffle(order);orders.append(order)
            for name in order:
                graph=graphs[name][0]
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iterations):graph.replay()
                end.record();end.synchronize()
                data[name]['graph_us'].append(start.elapsed_time(end)*1000/(args.iterations*16))
                if repeat<5:
                    tick=time.perf_counter()
                    for _ in range(30):functions[name]()
                    torch.cuda.synchronize()
                    data[name]['eager_us'].append((time.perf_counter()-tick)*1.e6/30)
        for name in names:
            data[name]['graph_median_us']=statistics.median(data[name]['graph_us'])
            data[name]['eager_median_us']=statistics.median(data[name]['eager_us'])
        records.append({'shape':shape,'bucket':bucket(shape),'measurements':data,'round_orders':orders})
        save(args.phase+'.json',{'environment':meta,'phase':args.phase,'rounds':args.rounds,'iterations':args.iterations,
            'policy':policy,'records':records,'complete':len(records)==len(shapes),
            'note':'Same machine/process, interleaved methods per round; includes all test shapes, no T=1.'})
        if (index+1)%4==0:print(args.phase,index+1,'/',len(shapes),flush=True)
        del q,k,v,expected,actual,functions,graphs,graph,fn
        gc.collect();torch.cuda.empty_cache()
    if tune:
        selected={};scores={}
        for key in {r['bucket'] for r in records}:
            group=[r for r in records if r['bucket']==key]
            scores[key]={name:math.exp(statistics.mean(math.log(r['measurements'][name]['graph_median_us']) for r in group))
                         for name in CANDIDATES}
            selected[key]=min(scores[key],key=scores[key].get)
        save('policy.json',{'selected':selected,'scores_geomean_us':scores,'train_lengths':[192,768,3072],
                           'frozen_before_test':True,'candidate_backends':CANDIDATES})
        print('Frozen policy',selected,flush=True)


if __name__=='__main__':
    with torch.inference_mode():main()

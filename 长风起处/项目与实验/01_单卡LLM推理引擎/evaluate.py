"""真实模型正确性、固定负载回放和本地 HTTP 端到端验证。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import subprocess
import signal
import sys
import threading
import time
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer

import torch
from transformers import GenerationConfig
from engine import load_engine
from generate import greedy_decode
from serve import Service, handler


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values)-1,round((len(values)-1)*q))] if values else None


def replay(engine, workload):
    jobs = []
    engine.sync()
    if engine.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(engine.device)
    start = time.perf_counter()
    cursor = 0
    while cursor < len(workload) or engine.waiting or engine.active:
        now = time.perf_counter()-start
        while cursor < len(workload) and workload[cursor]['arrival_s'] <= now:
            w = workload[cursor]
            jobs.append(engine.submit(w['ids'],w['max_new_tokens'],eos_ids=(),arrived=start+w['arrival_s']))
            cursor += 1
        if engine.waiting or engine.active:
            engine.tick()
        else:
            time.sleep(min(0.001,max(0,workload[cursor]['arrival_s']-now)))
    engine.sync()
    elapsed = time.perf_counter()-start
    rows = [r.result() for r in jobs]
    intervals = [x for r in rows for x in r['token_intervals_ms']]
    return dict(policy=engine.policy,elapsed_s=elapsed,output_tokens=sum(len(r.tokens) for r in jobs),
                tokens_per_s=sum(len(r.tokens) for r in jobs)/elapsed,
                ttft_p50_ms=percentile([r['ttft_ms'] for r in rows],.5),
                ttft_p95_ms=percentile([r['ttft_ms'] for r in rows],.95),
                latency_p95_ms=percentile([r['latency_ms'] for r in rows],.95),
                token_interval_p50_ms=percentile(intervals,.5),token_interval_p95_ms=percentile(intervals,.95),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(engine.device) if engine.device.type=='cuda' else None,
                peak_cache_bytes=engine.peak_cache_bytes,requests=rows,events=engine.events),jobs


def http_check(engine):
    service = Service(engine)
    server = ThreadingHTTPServer(('127.0.0.1',0),handler(service))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    def call(prompt):
        body = json.dumps(dict(prompt=prompt,max_new_tokens=5)).encode()
        req = urllib.request.Request(base+'/generate',data=body,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as response:
            return json.load(response)
    try:
        with urllib.request.urlopen(base+'/health') as response:
            assert json.load(response)['status']=='ready'
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(call,['你好','请解释缓存。','2加3等于多少？']))
        assert len({r['id'] for r in results})==3
        assert all(r['finish_reason'] in ('length','eos') and r['token_ids'] for r in results)
        eos=engine.model.generation_config.eos_token_id
        for prompt,result in zip(['你好','请解释缓存。','2加3等于多少？'],results):
            inp=torch.tensor([engine.encode(prompt)],device=engine.device)
            expected=greedy_decode(engine.model,inp,5,eos).tolist()[0]
            assert result['token_ids']==expected
        try:
            call('')
            raise AssertionError('非法请求未拒绝')
        except urllib.error.HTTPError as exc:
            assert exc.code==400
        return dict(concurrent_requests=results,invalid_request_status=400,port=server.server_port)
    finally:
        server.shutdown()
        server.server_close()
        service.close()
        thread.join()


@torch.inference_mode()
def cache_experiment(engine, ids):
    measurements=[]
    for length in (32,128):
        # 固定合法 token 重复前缀用于性能控制，明确为合成输入。
        inp=torch.tensor([(ids*((length+len(ids)-1)//len(ids)))[:length]],device=engine.device)
        for cached in (False,True):
            def generate():
                if cached:
                    return greedy_decode(engine.model,inp,16,())
                full=inp.clone()
                for _ in range(16):
                    out=engine.model(input_ids=full,use_cache=False,logits_to_keep=1)
                    full=torch.cat([full,out.logits[:,-1:].argmax(-1)],dim=1)
                return full[:,length:]
            generate()  # 每个 shape/path 单独预热。
            for repeat in range(3):
                engine.sync()
                if engine.device.type=='cuda':
                    torch.cuda.reset_peak_memory_stats(engine.device)
                start=time.perf_counter()
                actual=generate()
                engine.sync()
                elapsed=time.perf_counter()-start
                peak=torch.cuda.max_memory_allocated(engine.device) if engine.device.type=='cuda' else None
                expected=greedy_decode(engine.model,inp,16,())
                assert torch.equal(actual,expected)
                measurements.append(dict(input_tokens=length,output_tokens=16,cached=cached,repeat=repeat,
                                         elapsed_ms=elapsed*1000,
                                         peak_allocated_bytes=peak))
    return measurements


def service_entry_check(args):
    """通过正式 CLI 启动服务，验证监听和退出，始终回收子进程。"""
    log=Path('results/service_entry.log').open('w',encoding='utf-8')
    process=subprocess.Popen([sys.executable,'serve.py','--model',args.model,'--device',args.device,
                              '--dtype',args.dtype,'--port','0'],stdout=subprocess.PIPE,stderr=log,text=True)
    try:
        address=process.stdout.readline().strip().removeprefix('Listening on ')
        if not address.startswith('http://127.0.0.1:'):
            raise RuntimeError('服务入口启动失败，检查service_entry.log')
        with urllib.request.urlopen(address+'/health',timeout=10) as response:
            assert json.load(response)['status']=='ready'
        body=json.dumps(dict(prompt='你好',max_new_tokens=2)).encode()
        with urllib.request.urlopen(urllib.request.Request(address+'/generate',data=body),timeout=60) as response:
            result=json.load(response)
            assert len(result['token_ids'])==2
        return dict(health='ready',generated_tokens=len(result['token_ids']))
    finally:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()
        log.close()
        if process.returncode != 0:
            raise RuntimeError(f'服务退出码异常 {process.returncode}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='models/Qwen2.5-0.5B-Instruct')
    p.add_argument('--device',default='cuda')
    p.add_argument('--dtype',default='float32',choices=['float32','float16'])
    p.add_argument('--output',default='results/full_evaluation.json')
    p.add_argument('--repeats',type=int,default=3)
    args = p.parse_args()
    if not 1<=args.repeats<=20:
        p.error('repeats必须在1到20之间')
    engine = load_engine(args.model,args.device,args.dtype,max_batch=3)
    prompts = ['你好','请用一句话解释什么是大语言模型。','写出三个常见的排序算法。','计算1加2。']
    ids = [engine.encode(x) for x in prompts]
    correctness = []
    # 同时验证纯贪心框架、无缓存重算与现有单请求循环。
    for seq in ids:
        inp = torch.tensor([seq],device=engine.device)
        actual = greedy_decode(engine.model,inp,12,())
        config = GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=12,
                                  repetition_penalty=1.,temperature=1.,top_p=1.,top_k=50,
                                  eos_token_id=[],pad_token_id=engine.tokenizer.pad_token_id)
        with torch.inference_mode():
            reference = engine.model.generate(input_ids=inp,generation_config=config)[:,len(seq):]
            full = inp.clone()
            for _ in range(12):
                out = engine.model(input_ids=full,use_cache=False,logits_to_keep=1)
                full = torch.cat([full,out.logits[:,-1:].argmax(-1)],dim=1)
        assert torch.equal(actual,reference) and torch.equal(actual,full[:,len(seq):])
        correctness.append(actual.tolist()[0])
    print('单请求 / 框架 / 无缓存对照通过',flush=True)
    workloads = dict(
        burst=[dict(ids=ids[i%4],max_new_tokens=n,arrival_s=0.) for i,n in enumerate([2,24,4,16,8,12])],
        staggered=[dict(ids=ids[i%4],max_new_tokens=n,arrival_s=i*.04) for i,n in enumerate([2,24,4,16,8,12])])
    runs = []
    for name,workload in workloads.items():
        expected = [greedy_decode(engine.model,torch.tensor([w['ids']],device=engine.device),w['max_new_tokens'],()).tolist()[0] for w in workload]
        for repeat in range(args.repeats):
            for policy in ('serial','static','continuous'):
                engine.policy = policy
                engine.max_batch = 1 if policy=='serial' else 3
                engine.events.clear()
                engine.peak_cache_bytes=0
                result,jobs = replay(engine,workload)
                assert [r.tokens for r in jobs]==expected, f'{policy} token差异'
                assert all(not r.cache for r in jobs)
                result.update(workload=name,repeat=repeat)
                runs.append(result)
                print(name,repeat,policy,round(result['tokens_per_s'],2),'token/s',flush=True)
    # 验证 EOS、取消、队列拒绝与预算拒绝，均复用实际模型。
    engine.policy='continuous'
    first = correctness[0][0]
    eos = engine.submit(ids[0],8,eos_ids=[first])
    cancel = engine.submit(ids[1],8)
    cancel.cancelled=True
    engine.run()
    assert eos.tokens==[first] and eos.reason=='eos' and not eos.cache
    assert cancel.reason=='cancelled' and not cancel.cache
    active_cancel=engine.submit(ids[0],20,eos_ids=())
    engine.tick()
    active_cancel.cancelled=True
    engine.run()
    assert active_cancel.reason=='cancelled' and not active_cancel.cache
    engine.max_queue=1
    queued=engine.submit(ids[0],1)
    try:
        engine.submit(ids[0],1)
        raise AssertionError('队列未拒绝')
    except OverflowError:
        pass
    engine.run()
    engine.max_queue=64
    budget=engine.budget
    engine.budget=1
    try:
        engine.submit(ids[0],1)
        raise AssertionError('预算未拒绝')
    except ValueError:
        pass
    engine.budget=budget
    http=http_check(engine)
    cache_measurements=cache_experiment(engine,ids[0])
    service_entry=service_entry_check(args)
    report=dict(torch=torch.__version__,cuda=torch.version.cuda,device=str(engine.device),
                gpu=torch.cuda.get_device_name() if engine.device.type=='cuda' else None,
                dtype=args.dtype,model=args.model,correctness=correctness,workloads=workloads,
                runs=runs,http=http,service_entry=service_entry,cache_measurements=cache_measurements,checks=['framework','no_cache','batch_tokens','eos','cancel_waiting','cancel_active','queue_limit','cache_budget','http','service_cli'],
                summary=[dict(workload=name,policy=policy,median_tokens_per_s=statistics.median(r['tokens_per_s'] for r in runs if r['workload']==name and r['policy']==policy)) for name in workloads for policy in ('serial','static','continuous')])
    target=Path(args.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('全部检查通过，结果保存到',target,flush=True)


if __name__=='__main__':
    main()

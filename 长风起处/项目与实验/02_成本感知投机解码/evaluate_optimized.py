"""独立调参后冻结，再回放旧测试和新增保留测试；保留原版结果文件。"""
import argparse
from collections import defaultdict
import hashlib
import json
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path

import torch
import transformers

from fast_runtime import FastDecoder
from fast_policy import GraphCostPolicy
from policies import Policy
from speculative import ROOT, load_decoder
from workloads import workloads


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def new_holdout():
    prompts = {
        ("text", "short"): "请用简短文字解释TCP为什么需要确认与重传。",
        ("code", "short"): "只输出Python代码，实现合并两个升序整数列表的函数。",
        ("text", "long"): ("设计背景：消息队列处理用户提交的订单事件，每个事件包含唯一编号。网络可能超时，同一事件可能重复到达。需要保存处理状态并支持失败后重试。\n" * 7)
                            + "请根据背景，说明实现重试时需要注意的三个问题。",
        ("code", "long"): ("接口要求：Python类使用标准库实现，不访问网络，不修改调用者的对象；非法容量必须报错，查询不存在的键时返回-1。\n" * 7)
                            + "只输出Python代码：用collections.OrderedDict实现容量固定的LRUCache，包含get与put。",
    }
    return [dict(id=f"fresh_{task}_{context}_{n}", task=task, context=context,
                 max_new_tokens=n, prompt=prompt, split="fresh")
            for (task, context), prompt in prompts.items() for n in (32, 96)]


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["case"], r["method"])].append(r)
    by_case = []
    for (case, method), items in groups.items():
        ms = statistics.median(r["latency_ms"] for r in items)
        old = statistics.median(r["latency_ms"] for r in groups[(case, "eager_direct")])
        graph = statistics.median(r["latency_ms"] for r in groups[(case, "graph_direct")])
        by_case.append(dict(case=case, method=method, split=items[0]["split"],
                            latency_median_ms=ms, latency_min_ms=min(r["latency_ms"] for r in items),
                            latency_max_ms=max(r["latency_ms"] for r in items),
                            speedup_vs_eager=old/ms, speedup_vs_graph=graph/ms,
                            ttft_median_ms=statistics.median(r["ttft_ms"] for r in items)))
    overall = {}
    for split in ("old", "fresh", "all"):
        overall[split] = {}
        for method in sorted({r["method"] for r in rows}):
            items = [r for r in by_case if r["method"] == method and (split == "all" or r["split"] == split)]
            overall[split][method] = dict(geomean_vs_eager=statistics.geometric_mean(r["speedup_vs_eager"] for r in items),
                                          geomean_vs_graph=statistics.geometric_mean(r["speedup_vs_graph"] for r in items),
                                          wins_vs_graph=sum(r["speedup_vs_graph"] > 1 for r in items), cases=len(items),
                                          sum_case_median_ms=sum(r["latency_median_ms"] for r in items))
    return dict(by_case=by_case, overall=overall)


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(9041)
    data = dict(status="running", seed=9041, repeats=args.repeats, tuning=[], measurements=[],
                protocol="batch1 FP16/SDPA；所有方法共享模型权重。固定KV与CUDA Graph用于直接及投机路径；编码/模型加载/捕获/合成校准在计时外。",
                workload=dict(tuning=workloads()["tuning"], test=[dict(**c, split="old") for c in workloads()["test"]] + new_holdout()))
    sources = list(ROOT.glob("*.py"))
    data["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    d = load_decoder()
    data["environment"] = dict(torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(),
                                gpu=torch.cuda.get_device_name(),
                                gpu_status=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,temperature.gpu,clocks.sm,power.draw", "--format=csv"], text=True))
    begin = time.perf_counter()
    fast = FastDecoder(d)
    static = FastDecoder(d, use_graph=False)
    data["graph_initialization_ms"] = (time.perf_counter()-begin)*1000
    calibration = fast.calibrate()
    data["calibration"] = calibration
    print("graphs and synthetic calibration ready", flush=True)
    all_cases = data["workload"]["tuning"] + data["workload"]["test"]
    encoded = {c["id"]: d.encode(c["prompt"]) for c in all_cases}
    data["input_lengths"] = {k:len(v) for k,v in encoded.items()}
    if max(map(len, encoded.values())) > 512:
        raise ValueError("提示词超出输入预算")
    warm = encoded["tune_code_short"]
    factories = dict(eager_direct=lambda:d.generate(warm,16),
                     static_direct=lambda:static.generate(warm,16),
                     graph_direct=lambda:fast.generate(warm,16),
                     graph_fixed4=lambda:fast.generate(warm,16,policy=Policy("fixed",4)),
                     graph_cost=lambda:fast.generate(warm,32,policy=GraphCostPolicy(calibration)),
                     graph_no_stop=lambda:fast.generate(warm,32,policy=GraphCostPolicy(calibration,allow_stop=False)))
    for f in factories.values():
        f()
    eos = d.target.generation_config.eos_token_id
    eos = [eos] if isinstance(eos,int) else eos
    data["correctness"] = []
    for c in data["workload"]["tuning"]:
        ids = encoded[c["id"]]
        expected = d.generate(ids,48,eos).token_ids
        for label, runner, policy in (("static_direct",static,Policy("direct")), ("graph_direct",fast,Policy("direct")),
                                      ("graph_fixed4",fast,Policy("fixed",4)), ("graph_cost",fast,GraphCostPolicy(calibration))):
            r = runner.generate(ids,48,eos,policy)
            if r.token_ids != expected:
                raise AssertionError(f"EOS correctness mismatch {c['id']} {label}")
            data["correctness"].append(dict(case=c["id"],method=label,token_ids=r.token_ids))
        print(f"EOS correctness {c['id']} passed",flush=True)
    # 超参只看调参集；候选顺序随机交错，两次测量降低固定顺序偏差。
    candidates = [dict(margin=m,prior=p,min_remaining=24) for m in (0.,.03) for p in (.75,.9)]
    jobs = [(c, i, repeat) for c in data["workload"]["tuning"] for i in range(len(candidates)) for repeat in range(2)]
    random.Random(9041).shuffle(jobs)
    tuning_refs = {c["id"]:d.generate(encoded[c["id"]],c["max_new_tokens"]).token_ids for c in data["workload"]["tuning"]}
    for c,i,repeat in jobs:
        r=fast.generate(encoded[c["id"]],c["max_new_tokens"],policy=GraphCostPolicy(calibration,**candidates[i]))
        if r.token_ids != tuning_refs[c["id"]]:
            raise AssertionError(f"tuning ID mismatch {c['id']}")
        data["tuning"].append(dict(case=c["id"],candidate=i,repeat=repeat,**r.to_dict()))
    objective={i:statistics.geometric_mean(r["latency_ms"] for r in data["tuning"] if r["candidate"]==i) for i in range(len(candidates))}
    selected=candidates[min(objective,key=objective.get)]
    data["selected_policy"],data["tuning_candidates"],data["tuning_objective"]=selected,candidates,objective
    save(ROOT / "optimized_config.json",dict(policy=selected,source="tuning only; frozen before old/fresh tests"))
    save(args.output,data)
    print(f"policy frozen {selected}; held-out evaluation starts",flush=True)
    methods=dict(eager_direct=lambda:(d,Policy("direct")),static_direct=lambda:(static,Policy("direct")),
                 graph_direct=lambda:(fast,Policy("direct")),graph_fixed4=lambda:(fast,Policy("fixed",4)),
                 graph_cost=lambda:(fast,GraphCostPolicy(calibration,**selected)),
                 graph_no_stop=lambda:(fast,GraphCostPolicy(calibration,**selected,allow_stop=False)))
    for c in data["workload"]["test"]:
        ids,n=encoded[c["id"]],c["max_new_tokens"]
        reference=d.generate(ids,n).token_ids
        for repeat in range(args.repeats):
            order=list(methods)
            random.Random(9041+repeat*101+sum(c["id"].encode())).shuffle(order)
            for method in order:
                runner,policy=methods[method]()
                r=runner.generate(ids,n,policy=policy)
                if r.token_ids!=reference:
                    data["failure"]=dict(case=c["id"],method=method,expected=reference,actual=r.token_ids)
                    save(args.output,data)
                    raise AssertionError(f"strict ID mismatch {c['id']} {method}")
                if runner.live_caches:
                    raise AssertionError("有效请求状态未释放")
                data["measurements"].append(dict(case=c["id"],split=c["split"],method=method,repeat=repeat,correct=True,**r.to_dict()))
            save(args.output,data)
            print(c["id"],f"repeat={repeat+1}/{args.repeats}","all six methods passed",flush=True)
    data["summary"]=summarize(data["measurements"])
    data["status"]="complete"
    save(args.output,data)
    fast.close()
    static.close()
    print(json.dumps(data["summary"]["overall"],indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--output",type=Path,default=ROOT/"results/optimized_evaluation.json")
    args=p.parse_args()
    if args.repeats<1:p.error("repeats必须为正数")
    run(args)

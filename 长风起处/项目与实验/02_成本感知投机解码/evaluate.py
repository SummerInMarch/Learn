"""调参/测试分离、交错顺序、多次真实 GPU 测量与严格逐 ID 检查。"""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time

import torch
import transformers
from transformers import GenerationConfig

from policies import Policy
from speculative import Decoder, ROOT, load_decoder
from workloads import workloads


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Windows 同步器可能禁止重命名，直接覆盖检查点；报告只读取进程结束后的完整文件。
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["case"], row["method"])].append(row)
    by_case = []
    for (case, method), values in grouped.items():
        median = statistics.median(v["latency_ms"] for v in values)
        base = statistics.median(v["latency_ms"] for v in grouped[(case, "direct")])
        by_case.append(dict(case=case, method=method, latency_median_ms=median,
                            latency_min_ms=min(v["latency_ms"] for v in values),
                            latency_max_ms=max(v["latency_ms"] for v in values),
                            speedup=base / median,
                            ttft_median_ms=statistics.median(v["ttft_ms"] for v in values),
                            proposed=sum(v["proposed"] for v in values),
                            accepted=sum(v["accepted"] for v in values),
                            peak_allocated_bytes=max(v["peak_allocated_bytes"] for v in values)))
    overall = {}
    for method in sorted({r["method"] for r in rows}):
        subset = [r for r in by_case if r["method"] == method]
        ratios = [r["speedup"] for r in subset]
        overall[method] = dict(geomean_speedup=statistics.geometric_mean(ratios),
                               wins=sum(x > 1 for x in ratios), cases=len(ratios),
                               sum_case_median_ms=sum(r["latency_median_ms"] for r in subset))
    return dict(by_case=by_case, overall=overall)


@torch.inference_mode()
def correctness(d, cases):
    checks = []
    eos = d.target.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    for case in cases:
        ids = d.encode(case["prompt"])
        expected = d.generate(ids, 24, eos)
        config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                                  repetition_penalty=1., temperature=1., top_p=1., top_k=50,
                                  max_new_tokens=24, eos_token_id=eos,
                                  pad_token_id=d.tokenizer.pad_token_id,
                                  bos_token_id=d.tokenizer.bos_token_id)
        inp = torch.tensor([ids], device=d.device)
        framework = d.target.generate(input_ids=inp, attention_mask=torch.ones_like(inp),
                                      generation_config=config)[0, len(ids):].tolist()
        if expected.token_ids != framework:
            raise AssertionError(f"框架贪心对照失败：{case['id']}")
        # 完整前缀无缓存重算，交叉检查 cache/位置；长度受控避免长时间冗余计算。
        history, uncached = ids.copy(), []
        for _ in range(8):
            out = d.target(input_ids=torch.tensor([history], device=d.device), use_cache=False, logits_to_keep=1)
            token = out.logits[0, -1].argmax().item()
            uncached.append(token)
            history.append(token)
            if token in eos:
                break
        if uncached != expected.token_ids[:len(uncached)]:
            raise AssertionError(f"无缓存对照失败：{case['id']}")
        for name in ("fixed", "heuristic", "confidence", "cost"):
            actual = d.generate(ids, 24, eos, Policy(name))
            if actual.token_ids != expected.token_ids:
                raise AssertionError(f"真实GPU投机逐ID对照失败：{case['id']} / {name}")
        checks.append(dict(case=case["id"], framework_token_ids=framework,
                           uncached_token_ids=uncached, speculative_methods=4))
        print(f"correctness {case['id']} passed", flush=True)
    return checks


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(20261203)
    data = dict(status="running", seed=20261203, repeats=args.repeats, workload=workloads(),
                protocol="单请求、batch1、FP16/SDPA；同步墙钟，双模型常驻；冷启动/编码/检查不计入生成延迟；每请求独立策略。",
                tuning=[], measurements=[])
    data["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")}
    d = load_decoder()
    data["environment"] = dict(python=platform.python_version(), torch=torch.__version__,
                                transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                                total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                                device_capability=torch.cuda.get_device_capability(),
                                gpu_status=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv"], text=True),
                                loaded_allocated_bytes=torch.cuda.memory_allocated(),
                                target_config=d.target.config.to_dict(), draft_config=d.draft.config.to_dict())
    for label, path in (("target", ROOT / "models/Qwen2.5-1.5B-Instruct/source_revision.json"),
                        ("draft", ROOT.parent / "01_单卡LLM推理引擎/models/Qwen2.5-0.5B-Instruct/source_revision.json")):
        data[label + "_source"] = json.loads(path.read_text(encoding="utf-8"))
    encoded = {c["id"]: d.encode(c["prompt"]) for split in ("tuning", "test") for c in data["workload"][split]}
    data["input_lengths"] = {k: len(v) for k, v in encoded.items()}
    if any(len(v) > d.max_input for v in encoded.values()):
        raise ValueError("数据集超出输入预算")
    print("loaded dual models; warmup", flush=True)
    for name in ("direct", "fixed", "heuristic", "confidence", "cost"):
        d.generate(encoded["tune_text_short"], 16, policy=Policy(name))
    data["correctness"] = correctness(d, data["workload"]["tuning"])
    refs = {}
    # 调参只使用 tuning；保持测试 token 和耗时不参与超参选择。
    tune_refs = {c["id"]: d.generate(encoded[c["id"]], c["max_new_tokens"]) for c in data["workload"]["tuning"]}
    for margin in (0., .05, .10):
        ratios = []
        for c in data["workload"]["tuning"]:
            r = d.generate(encoded[c["id"]], c["max_new_tokens"], policy=Policy("cost", margin=margin))
            if r.token_ids != tune_refs[c["id"]].token_ids:
                raise AssertionError(f"调参逐ID不一致：{c['id']}")
            ratios.append(r.latency_ms / tune_refs[c["id"]].latency_ms)
            data["tuning"].append(dict(case=c["id"], margin=margin, **r.to_dict()))
        score = statistics.geometric_mean(ratios)
        refs[margin] = score
        print(f"tuning margin={margin} normalized_latency={score:.4f}", flush=True)
        write_json(args.output, data)
    margin = min(refs, key=refs.get)
    data["selected_margin"], data["tuning_objective"] = margin, refs
    print(f"frozen margin={margin}; starting held-out test", flush=True)
    methods = dict(direct=lambda: Policy("direct"), fixed1=lambda: Policy("fixed", 1),
                   fixed2=lambda: Policy("fixed", 2), fixed4=lambda: Policy("fixed", 4),
                   heuristic=lambda: Policy("heuristic", 4), confidence=lambda: Policy("confidence", confidence=.4),
                   cost=lambda: Policy("cost", margin=margin),
                   cost_no_stop=lambda: Policy("cost", margin=margin, allow_stop=False))
    for c in data["workload"]["test"]:
        reference = d.generate(encoded[c["id"]], c["max_new_tokens"]).token_ids
        for repeat in range(args.repeats):
            order = list(methods)
            random.Random(20261203 + repeat * 101 + sum(c["id"].encode())).shuffle(order)
            for name in order:
                r = d.generate(encoded[c["id"]], c["max_new_tokens"], policy=methods[name]())
                if r.token_ids != reference:
                    data["failure"] = dict(case=c["id"], method=name, actual=r.token_ids, expected=reference)
                    write_json(args.output, data)
                    raise AssertionError(f"测试逐ID不一致：{c['id']} / {name}")
                if d.live_caches:
                    raise AssertionError("请求缓存未释放")
                data["measurements"].append(dict(case=c["id"], task=c["task"], context=c["context"],
                                                  method=name, repeat=repeat, correct=True, **r.to_dict()))
            write_json(args.output, data)
            print(f"test {c['id']} repeat={repeat + 1}/{args.repeats} all 8 methods passed", flush=True)
    data["summary"] = summarize(data["measurements"])
    # 额外测量真正的单模型常驻显存，主表仍使用双模型常驻的对齐基线。
    target, tokenizer = d.target, d.tokenizer
    d = None
    gc.collect()
    torch.cuda.empty_cache()
    single = Decoder(target, target, tokenizer)
    c = data["workload"]["test"][0]
    data["target_only_memory_check"] = single.generate(encoded[c["id"]], c["max_new_tokens"]).to_dict()
    data["status"] = "complete"
    write_json(args.output, data)
    print(json.dumps(data["summary"]["overall"], indent=2), flush=True)
    print(f"saved {args.output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path, default=ROOT / "results/full_evaluation.json")
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats 必须大于零")
    run(args)


if __name__ == "__main__":
    main()

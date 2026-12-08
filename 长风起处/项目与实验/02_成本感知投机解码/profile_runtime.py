"""诊断旧循环的CPU发射与GPU活动；profiler结果不用于正式速度排名。"""
import json
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity
from policies import Policy
from speculative import ROOT, load_decoder


def main():
    torch.set_num_threads(4)
    d = load_decoder()
    ids = d.encode("只写Python代码，实现二分查找函数。")
    d.generate(ids, 8)
    result = {}
    for name in ("direct", "fixed"):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            r = d.generate(ids, 8, policy=Policy(name))
        gpu = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        result[name] = dict(profiled_latency_ms=r.latency_ms, gpu_kernel_events=len(gpu),
                            sum_gpu_activity_ms=sum(e.time_range.elapsed_us() for e in gpu) / 1000)
        (ROOT / f"results/profile_{name}.txt").write_text(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=15), encoding="utf-8")
    (ROOT / "results/profile_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

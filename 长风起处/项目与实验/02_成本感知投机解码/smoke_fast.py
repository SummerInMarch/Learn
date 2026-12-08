"""先验证图后端正确性和初步延迟，不用于选择测试集最优超参。"""
import json
import time
import torch
from fast_runtime import FastDecoder
from policies import Policy
from speculative import ROOT, load_decoder
from workloads import workloads


def main():
    torch.set_num_threads(4)
    d = load_decoder()
    begin = time.perf_counter()
    fast = FastDecoder(d)
    print(f"graphs ready in {time.perf_counter()-begin:.2f}s", flush=True)
    rows = []
    for c in workloads()["tuning"]:
        ids = d.encode(c["prompt"])
        ref = d.generate(ids, 32).token_ids
        for mode, length in (("direct", 1), ("fixed", 1), ("fixed", 2), ("fixed", 4), ("cost", 4)):
            r = fast.generate(ids, 32, policy=Policy(mode, length))
            if ref != r.token_ids:
                (ROOT / "results/fast_smoke_failure.json").write_text(json.dumps(dict(case=c["id"], mode=mode, length=length, expected=ref, actual=r.token_ids)), encoding="utf-8")
                raise AssertionError(f"ID mismatch {c['id']} {mode} {length}")
            print(c["id"], mode, length, round(r.latency_ms, 2), flush=True)
            rows.append(dict(case=c["id"], mode=mode, length=length, **r.to_dict()))
    (ROOT / "results/fast_smoke.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    fast.close()


if __name__ == "__main__":
    main()

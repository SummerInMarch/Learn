"""默认图后端演示；单独报告冷启动准备时间，并严格检查目标输出。"""
import argparse
import json
import time

from fast_runtime import FastDecoder
from fast_policy import GraphCostPolicy
from policies import Policy
from speculative import ROOT, load_decoder


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt",default="只输出Python代码：写一个函数判断整数是否为偶数。")
    p.add_argument("--policy",choices=["direct","fixed","cost"],default="cost")
    p.add_argument("--backend",choices=["graph","static"],default="graph")
    p.add_argument("--length",type=int,default=4)
    p.add_argument("--max-new-tokens",type=int,default=64)
    p.add_argument("--check",action="store_true")
    p.add_argument("--trace",action="store_true")
    args=p.parse_args()
    begin=time.perf_counter()
    d=load_decoder()
    fast=FastDecoder(d,use_graph=args.backend=="graph")
    try:
        calibration=fast.calibrate()
        preparation_ms=(time.perf_counter()-begin)*1000
        config_path=ROOT/"optimized_config.json"
        selected=json.loads(config_path.read_text(encoding="utf-8"))["policy"] if config_path.exists() else {}
        policy=GraphCostPolicy(calibration,**selected) if args.policy=="cost" else Policy(args.policy,args.length)
        ids=d.encode(args.prompt)
        eos=d.target.generation_config.eos_token_id
        eos=[eos] if isinstance(eos,int) else (eos or [])
        result=fast.generate(ids,args.max_new_tokens,eos,policy)
        if args.check:
            reference=d.generate(ids,args.max_new_tokens,eos)
            if result.token_ids!=reference.token_ids:
                raise AssertionError("与原始目标直接生成的token ID不一致")
            print("正确性通过：新增token ID与原始目标直接生成完全一致。")
        print(d.tokenizer.decode(result.token_ids,skip_special_tokens=True))
        row=result.to_dict()
        row["preparation_ms"]=preparation_ms
        row["backend"]=args.backend
        if not args.trace:
            for key in ("rounds","token_ids","token_ready_ms"):
                row.pop(key)
        print(json.dumps(row,ensure_ascii=False,indent=2))
    finally:
        fast.close()


if __name__=="__main__":
    main()

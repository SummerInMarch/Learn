"""成本感知投机解码 CLI，可与目标模型直接生成逐 ID 核对。"""
import argparse
import json

from policies import Policy
from speculative import load_decoder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", default="请解释为什么投机解码接受率高也不一定更快。")
    p.add_argument("--policy", choices=["direct", "fixed", "heuristic", "confidence", "cost"], default="cost")
    p.add_argument("--length", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--check", action="store_true")
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    d = load_decoder()
    ids = d.encode(args.prompt)
    eos = d.target.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])
    result = d.generate(ids, args.max_new_tokens, eos, Policy(args.policy, args.length))
    if args.check:
        ref = d.generate(ids, args.max_new_tokens, eos)
        if result.token_ids != ref.token_ids:
            raise AssertionError("与目标模型直接生成不一致")
        print("正确性通过：所有新增 token ID 与目标模型直接生成一致。")
    print(d.tokenizer.decode(result.token_ids, skip_special_tokens=True))
    row = result.to_dict()
    if not args.trace:
        row.pop("rounds")
        row.pop("token_ids")
        row.pop("token_ready_ms")
    print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""一次提交多个请求，观察引擎完成结果与调度事件。"""
import argparse
import json
from engine import load_engine


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='models/Qwen2.5-0.5B-Instruct')
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--policy',default='continuous',choices=['serial','static','continuous'])
    p.add_argument('--max-new-tokens',type=int,default=32)
    p.add_argument('--prompt',action='append',help='可重复传入以提交多个请求')
    args=p.parse_args()
    engine=load_engine(args.model,args.device,policy=args.policy)
    prompts=args.prompt or ['用一句话解释大语言模型。','列出三个排序算法。','1加2等于多少？']
    jobs=[engine.submit(engine.encode(prompt),args.max_new_tokens) for prompt in prompts]
    try:
        engine.run()
        for prompt,r in zip(prompts,jobs):
            result=r.result()
            result.update(prompt=prompt,text=engine.tokenizer.decode(r.tokens,skip_special_tokens=True))
            print(json.dumps(result,ensure_ascii=False))
        print(json.dumps(dict(events=engine.events),ensure_ascii=False))
    finally:
        engine.abort_all()


if __name__=='__main__':
    main()

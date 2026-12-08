"""Foreground single-request graph demo with exact eager-output verification."""
import argparse,json
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from graph_runner import GraphRunner
from model_evaluate import generate

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--prompt',default='Explain the purpose of a KV cache.')
 p.add_argument('--max-new-tokens',type=int,default=32)
 args=p.parse_args()
 if not 1<=args.max_new_tokens<=128:p.error('max-new-tokens must be in [1,128]')
 path='models/Qwen2.5-0.5B-Instruct'
 tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float16,
                                          attn_implementation='sdpa').to('cuda').eval()
 text=tokenizer.apply_chat_template([{'role':'user','content':args.prompt}],tokenize=False,add_generation_prompt=True)
 ids=tokenizer(text,add_special_tokens=False,return_tensors='pt').input_ids.to('cuda')
 if ids.shape[1]>512:p.error('prompt is limited to 512 tokens')
 runner=GraphRunner(model,capacity=1024)
 try:
  runner.capture()
  model.set_attn_implementation('sdpa')
  expected=generate(model,ids,args.max_new_tokens)
  actual=runner.generate(ids,args.max_new_tokens)
  assert actual['token_ids']==expected['token_ids'],'Output mismatch; do not claim a speedup'
  actual.update(text=tokenizer.decode(actual['token_ids'],skip_special_tokens=True),
                eager_ms=expected['total_ms'],speed_ratio=expected['total_ms']/actual['total_ms'],
                capture_ms=runner.capture_ms)
  print(json.dumps(actual,ensure_ascii=False))
 finally:runner.close()

if __name__=='__main__':
 with torch.inference_mode():main()

"""Independent prompt-copy and free-generation cases, all reported together."""
import hashlib,json,random
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from lookup_decode import LookupDecoder
from speculative import DEFAULT_TARGET
from fast_runtime import ModelRunner

ROOT=Path(__file__).resolve().parent
CASES=[
 ('copy_code','只输出以下Python代码，保留全部函数，不要解释，不要添加markdown标记：\n'
  'def binary_search(values, target):\n    low, high = 0, len(values) - 1\n'
  '    while low <= high:\n        middle = (low + high) // 2\n'
  '        if values[middle] == target:\n            return middle\n'
  '        if values[middle] < target:\n            low = middle + 1\n'
  '        else:\n            high = middle - 1\n    return -1\n'),
 ('copy_text','原样复述下面的段落，不要修改、解释或添加引号：\n'
  '大语言模型推理包括预填充和逐词解码两个阶段。预填充处理完整输入，解码阶段利用历史键值缓存生成新的词元。'
  '优化推理系统时，需要同时考虑吞吐量、首词延迟、显存占用和数值正确性。'),
 ('edit_code','Change only DEFAULT_TIMEOUT from 15 to 30 and return the complete Python code without explanation:\n'
  'DEFAULT_TIMEOUT = 15\nMAX_RETRIES = 3\n\ndef get_settings():\n'
  '    return {"timeout": DEFAULT_TIMEOUT, "retries": MAX_RETRIES}\n\n'
  'def should_retry(attempt):\n    return attempt < MAX_RETRIES\n'),
 ('free_explain','解释数据库索引的优点和代价。'),
 ('free_code','Write a Python function to check whether a string is a palindrome, and explain its complexity.'),
 ('free_reason','有三个盒子，分别装苹果、橘子和混合水果，标签全部贴错。怎样只取一次水果确定所有盒子的内容？')]

def main():
 tokenizer=AutoTokenizer.from_pretrained(str(DEFAULT_TARGET),local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(str(DEFAULT_TARGET),local_files_only=True,
          dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
 decoder=LookupDecoder(model);rng=random.Random(20261204);records=[];cases=[]
 graph=ModelRunner(model,capacity=640,graph_widths=(1,))
 def graph_direct(ids,count):
  torch.cuda.synchronize();start=time.perf_counter()
  try:
   tokens=[graph.prefill(ids)]
   while len(tokens)<count:tokens.append(graph.step([tokens[-1]])[0])
   torch.cuda.synchronize()
   return {'token_ids':tokens,'latency_ms':(time.perf_counter()-start)*1000,
           'method':'graph_direct','cache_length':graph.cache.length}
  finally:graph.cache.release()
 for name,prompt in CASES:
  text=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
  ids=tokenizer.encode(text,add_special_tokens=False);cases.append({'name':name,'prompt':prompt,'ids':ids})
  expected=decoder.generate(ids,64,lookup=False)['token_ids']
  for mode in [False,True]:decoder.generate(ids,64,lookup=mode)
  graph_direct(ids,64)
  for repeat in range(5):
   order=['direct','lookup','graph_direct'];rng.shuffle(order)
   for mode in order:
    result=graph_direct(ids,64) if mode=='graph_direct' else decoder.generate(ids,64,lookup=mode=='lookup')
    assert result['token_ids']==expected,(name,mode,'token mismatch')
    assert result['cache_length']==len(ids)+63
    records.append({'case':name,'repeat':repeat,**result})
  print('lookup',name,'passed',flush=True)
  out=ROOT/'results/lookup_evaluation.json'
  out.write_text(json.dumps({'cases':cases,'records':records,'complete':len(records)==90,
       'sources':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['lookup_decode.py','lookup_evaluate.py','fast_runtime.py']},
       'model':str(DEFAULT_TARGET),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
       'limits':'64 fixed outputs, EOS disabled; task copying quality not scored; no extra draft model.'},indent=2,ensure_ascii=False),encoding='utf-8')
 graph.close()

if __name__=='__main__':
 with torch.inference_mode():main()

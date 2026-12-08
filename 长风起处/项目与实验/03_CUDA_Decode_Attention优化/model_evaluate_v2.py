"""Separate kernel and whole-model graph effects with matched model weights."""
import gc,hashlib,json,random,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,AttentionInterface,AttentionMaskInterface,GenerationConfig
from transformers.masking_utils import sdpa_mask
from common import ROOT,environment
from model_evaluate import MODEL,generate
from model_adapter import DecodeBackend

sys.path.insert(0,str(ROOT.parent/'01_单卡LLM推理引擎'))
from graph_runner import GraphRunner
OUT=ROOT/'results/v2'

def main():
 meta=environment()
 meta['graph_runner_sha256']=hashlib.sha256((ROOT.parent/'01_单卡LLM推理引擎/graph_runner.py').read_bytes()).hexdigest()
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,dtype=torch.float16,
                                          attn_implementation='sdpa').to('cuda').eval()
 tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
 AttentionInterface.register('p3_tensor_v2',DecodeBackend('tensor128'))
 AttentionMaskInterface.register('p3_tensor_v2',sdpa_mask)
 runners={};checks=[];records=[];cases=[];rng=random.Random(20261204)
 try:
  for key,backend in [('graph_sdpa','sdpa'),('graph_cuda','cuda'),('graph_tensor','custom')]:
   runners[key]=GraphRunner(model,capacity=2048,backend=backend)
   runners[key].capture()
   print(key,'captured',flush=True)
  names=['eager_sdpa','eager_tensor',*runners]
  def run(name,ids,count,eos=()):
   if name in runners:return runners[name].generate(ids,count,eos)
   model.set_attn_implementation('sdpa' if name=='eager_sdpa' else 'p3_tensor_v2')
   return generate(model,ids,count,eos)
  prompts=['请解释KV缓存的作用。','Write a Python function to compute a sum.','What is a GPU?', '解释二分查找。']
  for prompt in prompts:
   text=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
   ids=tokenizer(text,add_special_tokens=False,return_tensors='pt').input_ids.to('cuda')
   model.set_attn_implementation('sdpa')
   eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
   config=GenerationConfig(do_sample=False,repetition_penalty=1.,max_new_tokens=32,
             eos_token_id=eos,pad_token_id=tokenizer.pad_token_id)
   expected=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=config)[0,ids.shape[1]:].tolist()
   for name in names:
    actual=run(name,ids,32,eos)
    assert actual['token_ids']==expected,(prompt,name,'framework mismatch')
    checks.append({'prompt':prompt,'method':name,'passed':True,'token_ids':actual['token_ids']})
  for language,prompt in [('text','请解释为什么GPU需要并行执行多个线程。'),('code','Write a Python function to reverse a list.')]:
   base=tokenizer.encode(tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True),add_special_tokens=False)
   for length in [96,512,1536]:
    ids=(base*((length+len(base)-1)//len(base)))[-length:]
    for count in [32,96]:cases.append({'name':f'{language}_{length}_{count}','ids':ids,'outputs':count})
  for case in cases:
   ids=torch.tensor([case['ids']],device='cuda');expected=run('eager_sdpa',ids,case['outputs'])['token_ids']
   for name in names:run(name,ids,case['outputs'])
   for repeat in range(5):
    order=names.copy();rng.shuffle(order)
    for name in order:
     result=run(name,ids,case['outputs'])
     assert result['token_ids']==expected,(case['name'],name,'ID mismatch')
     assert result['cache_length']==len(case['ids'])+case['outputs']-1
     records.append({'case':case['name'],'method':name,'repeat':repeat,**result})
   print('model v2',case['name'],'passed',flush=True)
   (OUT/'model.json').write_text(json.dumps({'environment':meta,'cases':cases,'framework_checks':checks,
       'capture_ms':{k:r.capture_ms for k,r in runners.items()},'records':records,
       'complete':len(records)==len(cases)*len(names)*5,
       'limits':'Setup/capture and tokenizer excluded; per-request prefill/copy/decode included; fixed outputs, no EOS for timing.'},ensure_ascii=False,indent=2),encoding='utf-8')
 finally:
  for runner in runners.values():runner.close()
  model.set_attn_implementation('sdpa')
  gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
 with torch.inference_mode():main()

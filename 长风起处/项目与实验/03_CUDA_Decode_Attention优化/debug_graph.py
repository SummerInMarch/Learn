"""Development diagnostic: teacher-forced logits distinguish drift from KV bugs."""
import sys,json,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import ROOT
from model_evaluate import MODEL
sys.path.insert(0,str(ROOT.parent/'01_单卡LLM推理引擎'))
from graph_runner import GraphRunner

@torch.inference_mode()
def main():
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
 prompt='请解释KV缓存的作用。'
 ids=tok(tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True),add_special_tokens=False,return_tensors='pt').input_ids.to('cuda')
 one=model(input_ids=ids,use_cache=True,logits_to_keep=1);first=one.logits[:,-1].argmax(-1,keepdim=True)
 two=model(input_ids=first,cache=one.cache,use_cache=True,logits_to_keep=1);expected=two.logits.clone()
 print('first',first.item(),'second',expected.argmax(-1).item(),flush=True)
 records=[]
 for backend in ['sdpa','cuda','custom']:
  runner=GraphRunner(model,capacity=2048,backend=backend)
  try:
   runner.capture();actual=runner.generate(ids,2);scores=runner.last_logits.clone()
   delta=(scores.float()-expected.float()).abs()
   top=expected[0,-1].topk(5)
   item={'backend':backend,'ids':actual['token_ids'],'max_abs':delta.max().item(),
         'top_expected':[(int(i),float(expected[0,-1,i])) for i in top.indices],
         'top_actual':[(int(i),float(scores[0,-1,i])) for i in scores[0,-1].topk(5).indices]}
   records.append(item);print(item,flush=True)
  finally:runner.close()
 (ROOT/'results/v2/logit_diagnostic.json').write_text(json.dumps(records,indent=2),encoding='utf-8')

if __name__=='__main__':main()

"""Exact greedy prompt-lookup speculation: no second GPU model.

Reference: llama.cpp ngram-simple. This implementation and its cost-stop rule are
independent; copied tokens always pass through target-model verification.
"""
import time
import torch
from speculative import crop_to


def propose(history,limit=8,match=4):
    """Use only an observed continuation of a previous matching suffix."""
    if limit<1 or match<1 or len(history)<=match:return []
    suffix=history[-match:]
    for start in range(len(history)-match-1,-1,-1):
        if history[start:start+match]==suffix:
            return history[start+match:start+match+limit]
    return []


class LookupDecoder:
    def __init__(self,model,max_input=1024,max_output=128):
        if model.training or model.config.model_type!='qwen2' or getattr(model.config,'use_sliding_window',False):
            raise ValueError('Full-attention eval Qwen2 required')
        self.model=model;self.device=next(model.parameters()).device
        self.max_input,self.max_output=max_input,max_output

    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def generate(self,ids,count=64,eos_ids=(),lookup=True):
        ids=list(ids);eos=set(eos_ids)
        if (not ids or len(ids)>self.max_input or not 1<=count<=self.max_output
                or any(type(t)is not int or not 0<=t<self.model.config.vocab_size for t in ids)
                or len(ids)+count-1>self.model.config.max_position_embeddings):
            raise ValueError('Input/output exceeds supported budget')
        cache=None;generated=[];history=ids.copy();rounds=[];rejects=0;cooldown=0
        self.sync();start=time.perf_counter()
        try:
            result=self.model(input_ids=torch.tensor([ids],device=self.device),use_cache=True,logits_to_keep=1)
            cache=result.cache;pending=result.logits[:,-1].argmax(-1,keepdim=True)
            self.sync();ttft=(time.perf_counter()-start)*1000
            if not lookup:
                # Stronger comparator: keep feedback on GPU, no per-token .item().
                tensors=[pending]
                for _ in range(count-1):
                    if eos and pending.item() in eos:break
                    result=self.model(input_ids=pending,cache=cache,use_cache=True,logits_to_keep=1)
                    cache=result.cache;pending=result.logits[:,-1].argmax(-1,keepdim=True);tensors.append(pending)
                self.sync();elapsed=(time.perf_counter()-start)*1000
                generated=torch.cat(tensors,dim=1)[0].tolist()
                return {'token_ids':generated,'latency_ms':elapsed,'ttft_ms':ttft,'rounds':[],
                        'target_forwards':len(generated),'proposed':0,'accepted':0,'method':'direct',
                        'cache_length':cache.get_seq_length()}
            first=pending.item();generated.append(first);history.append(first)
            del result
            while len(generated)<count and generated[-1] not in eos:
                tick=time.perf_counter()
                draft=propose(history,min(8,count-len(generated)),4) if cooldown==0 else []
                lookup_ms=(time.perf_counter()-tick)*1000
                cooldown=max(0,cooldown-1)
                base=len(history)-1
                if cache.get_seq_length()!=base:raise RuntimeError('Lookup cache/history mismatch')
                result=self.model(input_ids=torch.tensor([[history[-1],*draft]],device=self.device),
                                  cache=cache,use_cache=True,logits_to_keep=len(draft)+1)
                cache=result.cache;choices=result.logits[0].argmax(-1).tolist()
                accepted=0
                while accepted<len(draft) and draft[accepted]==choices[accepted]:accepted+=1
                used=min(accepted+1,count-len(generated))
                if draft:
                    top=result.logits[0,:used].topk(2,dim=-1).values
                    if (top[:,0]-top[:,1]).min().item()<0.125:
                        # Block and one-token FP16 paths may rank near ties differently.
                        del result
                        reference=self.generate(ids,count,eos,lookup=False)
                        reference.update(method='lookup',latency_ms=(time.perf_counter()-start)*1000,
                            numerical_fallback=True,margin_guard=0.125,rounds=rounds,
                            target_forwards=1+len(rounds)+reference['target_forwards'],
                            proposed=sum(r['proposed'] for r in rounds)+len(draft),
                            accepted=sum(r['accepted'] for r in rounds))
                        return reference
                del result
                emitted=[]
                for token in draft[:accepted]+[choices[accepted]]:
                    if len(generated)==count:break
                    generated.append(token);history.append(token);emitted.append(token)
                    if token in eos:break
                crop_to(cache,len(history)-1)
                if draft:
                    rejects=rejects+1 if accepted==0 else 0
                    if rejects>=2:cooldown=4;rejects=0
                rounds.append({'proposed':len(draft),'accepted':accepted,'emitted':emitted,
                               'lookup_ms':lookup_ms,'cache_length':cache.get_seq_length()})
            self.sync();elapsed=(time.perf_counter()-start)*1000
            return {'token_ids':generated,'latency_ms':elapsed,'ttft_ms':ttft,'rounds':rounds,
                    'target_forwards':1+len(rounds),'proposed':sum(r['proposed'] for r in rounds),
                    'accepted':sum(r['accepted'] for r in rounds),'method':'lookup',
                    'numerical_fallback':False,'margin_guard':0.125,
                    'cache_length':cache.get_seq_length()}
        finally:
            cache=None


if __name__=='__main__':
    import argparse,json
    from speculative import DEFAULT_TARGET
    from transformers import AutoModelForCausalLM,AutoTokenizer
    p=argparse.ArgumentParser();p.add_argument('--prompt',default='请原样输出这段代码，不要添加说明：\ndef square(x):\n    return x * x\n')
    args=p.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(str(DEFAULT_TARGET),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(DEFAULT_TARGET),local_files_only=True,dtype=torch.float16,
                                             attn_implementation='sdpa').to('cuda').eval()
    text=tokenizer.apply_chat_template([{'role':'user','content':args.prompt}],tokenize=False,add_generation_prompt=True)
    ids=tokenizer.encode(text,add_special_tokens=False);decoder=LookupDecoder(model)
    expected=decoder.generate(ids,64,lookup=False);actual=decoder.generate(ids,64)
    assert expected['token_ids']==actual['token_ids']
    print(json.dumps({'speed_ratio':expected['latency_ms']/actual['latency_ms'],**actual},ensure_ascii=False))

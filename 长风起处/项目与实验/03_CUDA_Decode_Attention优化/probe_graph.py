"""Check graph replay, cache reset, EOS and real-model latency before evaluation."""
import sys
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import ROOT, save_json
from model_evaluate import MODEL, generate

sys.path.insert(0, str(ROOT.parent / '01_单卡LLM推理引擎'))
from graph_runner import GraphRunner


def main():
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), local_files_only=True,
                dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    records = []
    for backend in ['custom', 'sdpa']:
        runner = GraphRunner(model, capacity=512, backend=backend)
        try:
            runner.capture()
            print('Capture', backend, runner.capture_ms, flush=True)
            for prompt in ['Explain the purpose of a KV cache.','请写一个Python加法函数。','What is a GPU?']:
                text=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
                ids=tokenizer(text,add_special_tokens=False,return_tensors='pt').input_ids.to('cuda')
                length=ids.shape[1]
                model.set_attn_implementation('sdpa')
                expected = generate(model, ids, 32)
                actual = runner.generate(ids,32)
                if actual['token_ids'] != expected['token_ids']:
                    raise AssertionError((backend,length,actual['token_ids'],expected['token_ids']))
                print(backend,length, 'eager',expected['total_ms'],'graph',actual['total_ms'],flush=True)
                records.append({'backend':backend,'length':length,'eager':expected,'graph':actual})
            # Force EOS to be the first output: no decode should execute.
            first = expected['token_ids'][0]
            stopped = runner.generate(ids,32,eos_ids=[first])
            assert stopped['token_ids'] == [first]
            assert stopped['cache_length'] == ids.shape[1]
        finally:
            runner.close()
    save_json('probe_graph.json',records)


if __name__=='__main__':
    with torch.inference_mode():main()

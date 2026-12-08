"""Compare actual cached model generation with SDPA and custom decode kernels."""
import argparse
import gc
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from attention import load_extension
from common import ROOT, environment, save_json
from model_adapter import register_backends

MODEL = ROOT.parent / '01_单卡LLM推理引擎/models/Qwen2.5-0.5B-Instruct'


@torch.inference_mode()
def generate(model, ids, count, eos=()):
    """Time prefill/first token and remaining cached decode separately."""
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    token = result.logits[:, -1].argmax(-1, keepdim=True)
    cache = result.cache
    del result
    tokens = [token]
    torch.cuda.synchronize()
    prefill = time.perf_counter() - start
    decode_start = time.perf_counter()
    try:
        for _ in range(count - 1):
            if eos and token.item() in eos:
                break
            result = model(input_ids=token, cache=cache, use_cache=True, logits_to_keep=1)
            token = result.logits[:, -1].argmax(-1, keepdim=True)
            cache = result.cache
            tokens.append(token)
            del result
        torch.cuda.synchronize()
        decode_time = time.perf_counter() - decode_start
        output = torch.cat(tokens, dim=1).cpu().tolist()[0]
        return {'token_ids': output, 'prefill_ms': prefill * 1000,
                'decode_ms': decode_time * 1000, 'total_ms': (prefill + decode_time) * 1000,
                'decode_step_ms': decode_time * 1000 / max(len(output) - 1, 1),
                'cache_length': cache.get_seq_length(),
                'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20}
    finally:
        del cache, token, tokens


def make_cases(tokenizer):
    cases = []
    for name, text in [('text', '请解释为什么推理时需要缓存历史 token 的 key 和 value。'),
                       ('code', 'Write a Python binary search function and explain its complexity.')]:
        for length in [128, 1024]:
            prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
                                                   tokenize=False, add_generation_prompt=True)
            base = tokenizer.encode(prompt, add_special_tokens=False)
            # Controlled synthetic contexts, explicitly not natural long documents.
            ids = (base * ((length + len(base) - 1) // len(base)))[-length:]
            for output in [16, 64]:
                cases.append({'name': f'{name}_{length}_{output}', 'input_ids': ids,
                              'max_new_tokens': output, 'synthetic_repeated_context': True})
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    load_extension()
    backends = register_backends()
    meta = environment()
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), local_files_only=True,
                dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    if model.config.model_type != 'qwen2' or getattr(model.config, 'use_sliding_window', False):
        raise ValueError('Model integration is limited to full-attention Qwen2')
    checks = []
    for prompt in ['用一句话解释KV缓存。', 'What is 2 + 3?', 'Write Python code to add two numbers.', '请列出三个排序算法。']:
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.to('cuda')
        model.set_attn_implementation('sdpa')
        eos = model.generation_config.eos_token_id
        eos = [] if eos is None else eos if isinstance(eos, list) else [eos]
        config = GenerationConfig(do_sample=False, repetition_penalty=1.0, max_new_tokens=32,
                eos_token_id=eos or None, pad_token_id=tokenizer.pad_token_id,
                bos_token_id=tokenizer.bos_token_id)
        expected = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                  generation_config=config)[0, ids.shape[1]:].tolist()
        for method in ['sdpa', 'single', 'auto']:
            model.set_attn_implementation('p3_' + method)
            backends[method].counts.clear()
            actual = generate(model, ids, 32, eos)
            if actual['token_ids'] != expected:
                raise AssertionError(f'Framework generation mismatch: {prompt} / {method}')
            checks.append({'prompt': prompt, 'method': method, 'passed': True,
                           'counts': dict(backends[method].counts), **actual})
    cases = make_cases(tokenizer)
    records = []
    rng = random.Random(20261203)
    for case in cases:
        ids = torch.tensor([case['input_ids']], device='cuda')
        expected = None
        # Warm each full path for this exact context/output budget.
        for method in ['sdpa', 'single', 'auto']:
            model.set_attn_implementation('p3_' + method)
            generate(model, ids, case['max_new_tokens'])
        for repeat in range(args.repeats):
            order = ['sdpa', 'single', 'auto']
            rng.shuffle(order)
            for method in order:
                model.set_attn_implementation('p3_' + method)
                backends[method].counts.clear()
                value = generate(model, ids, case['max_new_tokens'])
                if expected is None:
                    expected = value['token_ids']
                if value['token_ids'] != expected:
                    raise AssertionError(f"Autoregressive token mismatch: {case['name']}/{method}")
                if method != 'sdpa' and backends[method].counts['custom_decode'] != 24 * (case['max_new_tokens'] - 1):
                    raise AssertionError('Expected custom path was not used on every decode layer')
                records.append({'case': case['name'], 'method': method, 'repeat': repeat,
                                'counts': dict(backends[method].counts), **value})
        print('model', case['name'], 'passed', flush=True)
        save_json('model_evaluation.json', {'environment': meta, 'model': str(MODEL),
            'framework_checks': checks, 'cases': cases, 'records': records,
            'eos_disabled_for_performance': True, 'complete': len(records) == len(cases) * args.repeats * 3})
    del model, ids
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    with torch.inference_mode():
        main()

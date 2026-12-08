"""里程碑 1：单请求、无 padding、贪心生成；尚不测量性能。"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


@torch.inference_mode()
def greedy_decode(model, input_ids, max_new_tokens, eos_token_ids=(), *, trace=False):
    """返回新增 token（包含触发停止的 EOS），每次请求使用独立缓存。"""
    if model.training:
        raise ValueError("请先调用 model.eval()")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("本阶段只接受非空、无 padding 的 [1, prompt_length] 输入")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必须大于 0")
    if input_ids.shape[1] + max_new_tokens - 1 > model.config.max_position_embeddings:
        raise ValueError("请求超过模型的位置长度上限")

    cache = None
    step_input = input_ids
    generated = []

    for step in range(max_new_tokens):
        cache_before = 0 if cache is None else cache.get_seq_length()
        # 第一次处理完整 prompt（prefill），以后只处理刚生成的 token。
        outputs = model(
            input_ids=step_input,
            cache=cache,
            use_cache=True,
        )
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token)
        cache = outputs.cache
        if trace:
            print(
                f"step={step} {'prefill' if step == 0 else 'decode'} "
                f"input={tuple(step_input.shape)} logits={tuple(outputs.logits.shape)} "
                f"cache={cache_before}->{cache.get_seq_length()} "
                f"next_token={next_token.item()}"
            )

        if eos_token_ids and next_token.item() in eos_token_ids:
            break
        step_input = next_token

    return torch.cat(generated, dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct",
                        help="模型仓库或本地目录；本阶段仅支持 Qwen2 结构")
    parser.add_argument("--revision", default="main", help="复现时可指定模型 commit ID")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--prompt", default="请用一句话解释什么是大语言模型。")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--check", action="store_true", help="与框架贪心生成逐 token 核对")
    parser.add_argument("--trace", action="store_true", help="逐步打印输入、logits 与缓存长度，供代码学习")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens 必须大于 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请先运行 check_env.py；CPU 功能检查可加 --device cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision,
        dtype=torch.float16 if args.device == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(args.device).eval()
    if model.config.model_type != "qwen2":
        parser.error("本阶段只验证 Qwen2 结构，请使用默认模型或相同结构的本地模型")

    # Instruct 模型的对话模板包括角色标记和 assistant 起始标记。
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    input_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    input_ids = input_ids.to(args.device)
    if input_ids.shape[1] > 512 or args.max_new_tokens > 256:
        parser.error("首个实验限制为最多 512 个输入 token、256 个新增 token")

    eos = model.generation_config.eos_token_id
    eos_ids = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
    actual = greedy_decode(model, input_ids, args.max_new_tokens, eos_ids, trace=args.trace)
    if args.check:
        # 5.25 会用模型配置补齐未设置字段；显式关闭 Qwen 的重复惩罚和采样策略。
        config = GenerationConfig(
            do_sample=False, num_beams=1, use_cache=True,
            repetition_penalty=1.0, temperature=1.0, top_p=1.0, top_k=50,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_ids or None,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id,
        )
        with torch.inference_mode():
            reference = model.generate(
                input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                generation_config=config,
            )[:, input_ids.shape[1]:]
        if not torch.equal(actual, reference):
            raise AssertionError(
                f"token 不一致\n手写循环：{actual.tolist()}\n框架生成：{reference.tolist()}"
            )
        print("正确性检查通过：与 model.generate 的新增 token 完全一致。")

    print(f"输入 shape={tuple(input_ids.shape)}，新增 token={actual.shape[1]}")
    print(tokenizer.decode(actual[0], skip_special_tokens=True))
    print("本脚本只验证生成正确性，未测量或报告推理速度。")


if __name__ == "__main__":
    main()

"""单层 Attention 缓存对照；先验证等价性，再计时。无模型下载。"""
import argparse
import json
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for name, default in [("prompt", 32), ("steps", 8), ("batch", 1),
                          ("hidden", 128), ("heads", 4), ("repeats", 5),
                          ("warmup", 2)]:
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if any(getattr(args, key) <= 0 for key in
           ["prompt", "steps", "batch", "hidden", "heads", "repeats"]):
        parser.error("尺寸、steps 和 repeats 必须大于 0")
    if args.warmup < 0 or args.hidden % args.heads:
        parser.error("warmup 必须非负，hidden 必须能被 heads 整除")
    try:
        import torch
    except ImportError:
        parser.exit(1, "未安装 PyTorch；请先运行 check_env.py 并按实际环境配置。\n")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用；请运行 check_env.py 检查真正的 GPU 环境")
    torch.manual_seed(42)
    if args.device == "cpu":
        torch.set_num_threads(1)
    else:
        # 首轮用 FP32，关闭 TF32，减少正确性检查中的变量。
        torch.backends.cuda.matmul.allow_tf32 = False
    b, d, h = args.batch, args.hidden, args.heads
    dh = d // h
    x = torch.randn(b, args.prompt + args.steps, d, device=args.device)
    weights = [torch.randn(d, d, device=args.device) / d ** 0.5 for _ in range(3)]

    def project(tokens):
        return [(tokens @ w).reshape(b, -1, h, dh).transpose(1, 2)
                for w in weights]

    def attention(q, k, v, causal):
        scores = (q @ k.transpose(-2, -1)) / dh ** 0.5
        if causal:
            length = q.shape[-2]
            mask = torch.ones(length, length, device=args.device,
                              dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        return scores.softmax(dim=-1) @ v

    def recompute():
        outputs = []
        for length in range(args.prompt, args.prompt + args.steps + 1):
            q, k, v = project(x[:, :length])
            y = attention(q, k, v, causal=True)
            outputs.append(y[:, :, -1:, :])
        return torch.cat(outputs, dim=2)

    def cached():
        q, k, v = project(x[:, :args.prompt])
        outputs = [attention(q, k, v, causal=True)[:, :, -1:, :]]
        for pos in range(args.prompt, args.prompt + args.steps):
            q, new_k, new_v = project(x[:, pos:pos + 1])
            k = torch.cat([k, new_k], dim=2)
            v = torch.cat([v, new_v], dim=2)
            # Q 只有当前位置，K/V 均为过去或当前位置，不加左上三角 mask。
            outputs.append(attention(q, k, v, causal=False))
        return torch.cat(outputs, dim=2)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    def measure(fn):
        sync()
        start = time.perf_counter()
        output = fn()
        sync()
        elapsed = (time.perf_counter() - start) * 1000
        del output
        return elapsed

    with torch.inference_mode():
        reference, actual = recompute(), cached()
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
        max_error = (actual - reference).abs().max().item()
        del reference, actual
        for _ in range(args.warmup):
            recompute()
            cached()
        samples = {"recompute": [], "cached": []}
        # 交替顺序，降低固定先后顺序带来的偏差。
        for iteration in range(args.repeats):
            order = [("recompute", recompute), ("cached", cached)]
            for name, fn in (order if iteration % 2 == 0 else order[::-1]):
                samples[name].append(measure(fn))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    report = {
        "config": vars(args), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "hardware": (torch.cuda.get_device_name() if args.device == "cuda"
                     else "CPU; one PyTorch thread; not GPU performance"),
        "dtype": str(x.dtype), "seed": 42,
        "correctness": "passed", "max_abs_error": max_error,
        "total_ms_samples": samples, "total_ms_median": medians,
        "median_ratio_recompute_over_cached": medians["recompute"] / medians["cached"],
        "final_kv_tensor_bytes": 2 * b * (args.prompt + args.steps) * d * x.element_size(),
        "scope": "single attention layer; fixed inputs; prefill included; not a language model",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

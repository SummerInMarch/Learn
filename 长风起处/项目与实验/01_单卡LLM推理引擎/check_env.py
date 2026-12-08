"""在真正运行实验的机器上执行；仅使用标准库，不安装或修改环境。"""
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-smoke-test", action="store_true",
                        help="额外执行一次 GPU 矩阵乘法；不可用或结果错误时返回非零退出码")
    args = parser.parse_args()
    smi = shutil.which("nvidia-smi")
    if smi is None and Path("/usr/lib/wsl/lib/nvidia-smi").is_file():
        smi = "/usr/lib/wsl/lib/nvidia-smi"
    report = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "in_venv": sys.prefix != sys.base_prefix,
        "wsl_kernel": "microsoft" in platform.release().lower(),
        "wsl_gpu_device": Path("/dev/dxg").exists(),
        "nvidia_smi": smi,
    }
    try:
        report["transformers"] = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        report["transformers"] = "not installed"
    if report["nvidia_smi"]:
        try:
            result = subprocess.run(
                [report["nvidia_smi"], "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15,
            )
            report["gpu_query"] = result.stdout.strip() or result.stderr.strip()
            report["gpu_query_returncode"] = result.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["gpu_query_error"] = str(exc)
    smoke_passed = False
    if importlib.util.find_spec("torch"):
        try:
            import torch
            report.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                          cuda_available=torch.cuda.is_available())
            report["cuda_devices"] = [
                {"name": torch.cuda.get_device_name(i),
                 "vram_bytes": torch.cuda.get_device_properties(i).total_memory,
                 "compute_capability": torch.cuda.get_device_capability(i)}
                for i in range(torch.cuda.device_count())
            ]
            if args.cuda_smoke_test:
                if not torch.cuda.is_available():
                    report["cuda_smoke_test"] = "failed: CUDA 不可用"
                else:
                    with torch.inference_mode():
                        x = torch.ones((32, 32), device="cuda", dtype=torch.float16)
                        y = x @ x
                        torch.cuda.synchronize()
                        smoke_passed = bool(torch.all(y == 32).item())
                    report["cuda_smoke_test"] = "passed" if smoke_passed else "failed: 数值不符"
        except Exception as exc:
            report["torch_error"] = str(exc)
    else:
        report["torch"] = "not installed"
    if args.cuda_smoke_test and "cuda_smoke_test" not in report:
        report["cuda_smoke_test"] = "failed: PyTorch 未安装或初始化失败"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.cuda_smoke_test and not smoke_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

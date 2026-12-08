# 本地 GPU 环境（2026-12-02）

## 显卡驱动检查

- NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB 专用显存，驱动 591.86。
- Windows 与 WSL 的 `nvidia-smi` 均能识别 GPU。驱动报告 CUDA 13.1；不等于已安装 CUDA Toolkit。
- 沿用现有驱动；不将系统共享内存计入显存预算。

## Python 检查

- Windows：`D:\Develop\Anaconda3\python.exe`，Python 3.13.9，检查时未安装 torch/transformers。
- 项目：Ubuntu 24.04 的 Python 3.12.3，独立环境 `/home/dev/venvs/llm-engine`。
- 已补装 Ubuntu 的 `python3.12-venv` 及其必要依赖；Windows Anaconda 保持原状。

## WSL2 检查

- 发行版 Ubuntu-24.04，WSL2 内核 `6.6.87.2-microsoft-standard-WSL2`，支持 GPU 访问。
- 检查前 Ubuntu 和 docker-desktop 均停止。只启动 Ubuntu 进行配置和验证。
- WSL 提示 localhost 代理未继承；没有改动全局网络配置。小型模型文件通过 Windows 已有代理下载，大文件通过可用的官方地址下载后本地加载。

## PyTorch 配置

- 选择 PyTorch `2.14.1+cu126` 与 Transformers `5.25.0`；对话模板依赖 Jinja2 `3.1.6`。
- 主 wheel 来自 PyTorch 官方下载站，SHA-256：`75727245346d8f92224a860bf40c56bd681edcfa0456d01d7dfcb0bf6f0cf86c`，已校验。
- CUDA 依赖来自 PyPI / NVIDIA 官方索引；本阶段使用 wheel 自带的 CUDA 运行依赖，不单独配置 nvcc。安装成功不等于自定义 CUDA 编译环境已验证。
- 官方安装依据：[PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/)。

## 模型

- `Qwen/Qwen2.5-0.5B-Instruct`，固定 revision `7ae557604adf67be50417f59c2c2f167def9a775`。
- 本地目录：本项目 `models/Qwen2.5-0.5B-Instruct/`，下载后运行无需访问模型仓库。
- 权重 988097824 字节，已对照官方 LFS SHA-256 校验：`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。
- 此目录保留 LICENSE、模型配置、分词器及来源记录；不提交模型权重。

## 运行入口

在 Windows PowerShell 中执行本目录的 `run_minimal.ps1`。默认 `--trace --check --max-new-tokens 8`；脚本固定使用 WSL 虚拟环境和本地模型。8 个新增 token 只是观察数据流，回答可能截断。

在 WSL 的本项目目录中检查 GPU：

```bash
~/venvs/llm-engine/bin/python check_env.py --cuda-smoke-test
```

若需重建环境，在 WSL 中创建上述虚拟环境，再使用官方命令安装 `torch==2.14.1` 的 cu126 构建，以及本项目 `requirements.txt`。网络受限时，可从 PyTorch 官方页面链接的 `download-r2.pytorch.org` 下载匹配 Python 3.12 / Linux x86_64 的 wheel，校验后本地安装；CUDA 依赖可使用 `--extra-index-url https://pypi.nvidia.com`。不必重新下载已有模型。

## 验证结果

- GPU FP16 矩阵乘法通过；`torch.cuda.is_available()` 为 true，运行时 CUDA 12.6，计算能力 8.9。见 `results/environment_20261202.json`。
- `pip check` 通过，完整依赖快照见 `results/packages_20261202.txt`。
- 4 项随机微型模型检查通过（CPU 功能检查），已加入真实模型默认重复惩罚的场景。见 `results/unit_tests_20261202.txt`。
- 真实 0.5B 模型在 4060 / FP16 / SDPA 上通过默认提示词的框架逐 token 对照；输入 38 token，输出 24 token（含 EOS），上限设为 64。见 `results/generation_gpu_20261202.txt`。
- 本轮首次真实对照发现：Transformers 5.25 会用模型配置补齐未设置字段，原先新建 GenerationConfig 仍继承 Qwen 的 repetition_penalty=1.1；从第 12 个新增 token 开始，框架经过惩罚的选择与直接 argmax 不同。显式设置 repetition_penalty=1.0 后对照通过。不是凭 FP16 推测放宽检查。
- 这是特定模型、提示词与环境的正确性结果；没有测量延迟、吞吐或加速收益，也不代表自定义 CUDA 编译环境已验证。

- 默认 8 token 的 PowerShell 入口亦通过，见 `results/generation_gpu_short_20261202.txt`。
- 清理：验证进程均退出，本次启动的 Ubuntu 已终止；临时下载地址、安装 wheel 与诊断脚本已删除，虚拟环境和模型保留。运行入口会自动重新启动 Ubuntu。

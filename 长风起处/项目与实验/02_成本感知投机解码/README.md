# 面向交互式生成的成本感知投机解码

用小模型生成草稿、目标模型并行验证，研究“什么时候值得投机、每轮写多长”。本地 RTX 4060 Laptop 8GB，目标 Qwen2.5-1.5B-Instruct，草稿 Qwen2.5-0.5B-Instruct，FP16/SDPA、单请求贪心生成。

实现草稿生成、目标验证、拒绝纠正、全部接受后的 bonus、EOS/长度停止、双缓存裁剪与异常清理。对比直接生成、固定1/2/4、接受反馈启发式、置信度动态停止、成本策略与关闭暂停的消融。不预设一定加速。

**优化版结果（2026-12-04）：**17项CPU检查、288次GPU回放通过，全部逐ID一致。模型/图预热后，成本策略相对原始直接生成的几何平均速度比为**1.831×**，相对同样使用CUDA Graph的直接生成仍为**1.186×**；新增保留测试对应**1.934× / 1.256×**。见[性能优化报告](性能优化报告.md)。不是每个请求均有投机增量：16配置中11个快于图直接生成，全部退化结果保留。

首版结果继续保留：11项CPU检查、192次GPU回放通过，成本策略0.882×仍慢于直接生成。见[首版实验报告](实验报告.md)。本轮参考[GitHub项目](GitHub调研与优化方案.md)，新增固定KV、CUDA Graph及启动/稳态成本分离，默认运行入口已切到优化版。

## 运行

沿用项目一的 WSL2 Ubuntu-24.04 与 `/home/dev/venvs/llm-engine`，不需要重装依赖。草稿权重共享项目一目录，目标权重在本项目 `models/`。已下载的模型全程本地加载。

Windows PowerShell：

```powershell
# 默认使用图后端，并与原始目标直接生成逐 token ID 对照。
& 'D:\MyProject\Learn\长风起处\项目与实验\02_成本感知投机解码\run_speculative.ps1'
```

```powershell
# 17项CPU边界与真实随机Qwen2缓存检查，无需公开模型权重。
& 'D:\MyProject\Learn\长风起处\项目与实验\02_成本感知投机解码\run_speculative.ps1' -Mode test

# 优化版真实GPU实验，默认3次重复，覆盖16个测试配置和6个方法。
& 'D:\MyProject\Learn\长风起处\项目与实验\02_成本感知投机解码\run_speculative.ps1' -Mode evaluate
```

在 WSL 的本项目目录中可调整参数：

```bash
~/venvs/llm-engine/bin/python demo_optimized.py --policy fixed --length 4 --prompt '写一个二分查找函数' --check --trace
~/venvs/llm-engine/bin/python evaluate_optimized.py --repeats 3 --output results/optimized_evaluation.json
```

这是命令行算法项目，不常驻监听端口。结束后 Python 进程退出并释放模型与请求缓存。自动化验证会恢复 WSL 发行版的验证前状态。

图捕获、合成校准和权重加载属于准备时间，默认demo单独输出`preparation_ms`。报告的加速适用于准备好的运行器，包含完整请求prefill/草稿/验证，不包含一次性准备，不能当作单次CLI冷启动收益。`-Mode legacy-demo`和`legacy-evaluate`仍可运行首版。

## 交付与阅读入口

- [架构与实现](架构与实现.md)：数据流、模块接口、KV不变量、策略、计时与学习顺序。
- [实验报告](实验报告.md)：正确性、实际测量、原始结果和适用边界。
- [性能优化报告](性能优化报告.md)：后端/算法两类收益、独立新增测试、消融与退化边界。
- [GitHub调研与优化方案](GitHub调研与优化方案.md)：参考仓库固定版本、性能诊断和实现取舍。
- [学习与面试计划](学习与面试计划.md)：整体架构、四个模块和四轮起步的模拟面试安排。
- `speculative.py`、`policies.py`：核心生成与策略实现。
- `fast_runtime.py`、`fast_policy.py`：当前固定KV/图后端及启动成本分离策略。
- `test_speculative.py`：强制接受/拒绝、EOS、长度、异常释放与随机模型检查。
- `evaluate.py`、`workloads.py`：独立调参/测试、交错顺序回放、逐ID检查。
- `results/full_evaluation.json`：环境、模型来源、源代码哈希、任务、逐轮时间、缓存长度和汇总。
- `results/optimized_evaluation.json`：优化版源码快照、硬件校准、冻结超参、旧/新增测试的288次回放。
- `results/delivery_checks.json`：192条结果、源代码快照、缓存和时间不变量、模型哈希及默认运行入口的额外核验。
- `results/cleanup.json`：首版清理记录；`results/optimized_cleanup.json`：本轮验证进程已退出、无应用监听，本轮开始时已运行的Ubuntu与其他会话保持原状。
- `results/optimized_delivery_checks.json`：288条结果、14个测量源码快照、冻结配置、KV/时间不变量、17项CPU与默认优化入口复核。

学习顺序：**先交付并验证项目 → 理解整体架构和数据流 → 按模块阅读、修改、验证 → 多轮模拟面试**。代码交付与个人掌握分别记录，见上级 `笔记.md`。

## 模型与环境复现

目标模型固定 revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，权重3,087,467,144字节，SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`。下载脚本校验官方 Git blob / LFS 元数据，保留 LICENSE 与来源记录。Windows 在本项目目录重新下载：

```powershell
& 'D:\Develop\Anaconda3\python.exe' '.\prepare_model.py'
```

草稿模型固定 revision `7ae557604adf67be50417f59c2c2f167def9a775`，位于相邻项目一目录，来源与环境重建见项目一 `本地GPU环境.md`。本项目使用 PyTorch 2.14.1+cu126、Transformers 5.25.0、Jinja2 3.1.6。权重不提交进 Git。

## 边界与贡献表述

投机解码、接受反馈与置信度动态停止已有成熟研究。本项目实现正确性闭环，加入接受与实测时间相结合的长度/暂停策略，用调参分离、端到端测量与消融检验。不能把“动态调整”当作原创，也不能把更少的目标 forward 自动写成加速。

输入最多512、输出最多128 token，batch=1、共享词表、全注意力 Qwen2。没有验证随机采样、任务语义质量、量化、跨词表草稿、生产流式服务或多 GPU。合成案例仅描述当前设备、模型、精度和负载下的结果。

# 面向小批量 GQA 的 CUDA Decode Attention 优化

适配本地 RTX 4060 Laptop 8GB。已交付 CUDA C++ 内核、PyTorch 接口、单块与 KV 分块对照、数值稳定合并、独立调参与 shape 策略、CUDA 时间线、真实 Qwen2.5-0.5B 模型接入和实验报告。

**优化版入口（2026-12-04）：**新增向量化 CUDA C++、Triton SIMT、GQA Tensor Core 和独立 shape 选择。72 组新 shape（没有 T=1）上，新 auto 相对同批旧 auto 的算子 Graph 几何平均速度比为 **3.196×**，相对 SDPA auto 为 **2.316×**，67/72 个 shape 更快；普通 eager 调用仍较慢，不能直接套用 Graph 数字。完整模型与数值保护结果见[性能优化报告](性能优化报告.md)。

17 项 GPU 检查通过，包含首版回归、CUDA/Triton、未对齐指针、动态有效长度和图重放；576 个正式算子方法/shape 对照符合 FP64 参考。300 次完整模型回放与20个框架对照逐ID一致：包含保护与回退后，graph Tensor相对eager SDPA的总耗时几何平均速度比为 **1.416×**，相对graph SDPA为 **1.222×**。正式graph Tensor回放30/60次触发回退，12配置中6个仍退化，全部保留。

新增单请求整模图路径在项目一 `graph_runner.py` 中；模型初始化与图捕获单列，回退成本计入请求时间，不替代连续批处理服务，不宣传冷启动或所有请求都加速。

**验证限制：**Nsight 硬件计数器与 Compute Sanitizer 仍受宿主机权限/WDDM 配置限制，无有效通过证明。CUDA 时间线只用于启动与资源分析，不等于硬件带宽或实际 occupancy。首版代码、数据和报告保留在 `history/v1/`，原[实验报告](实验报告.md)继续作为历史结果。参考来源见[GitHub调研与优化方案](GitHub调研与优化方案.md)。

## 一次运行

在 Windows PowerShell 中执行，默认生成一组 Q/K/V，比较 single、auto 和 SDPA，并检查独立 FP64 参考误差：

```powershell
& 'D:\MyProject\Learn\长风起处\项目与实验\03_CUDA_Decode_Attention优化\run_attention.ps1'
```

沿用项目一的 WSL2 Ubuntu-24.04 和 `/home/dev/venvs/llm-engine`。编译器位于 `/home/dev/cuda-12.6`，首次运行或源码变更会 JIT 编译，随后复用缓存。全部入口为前台程序，结束后不留下应用服务或监听端口。

`-Mode test` 运行 GPU 正确性与接口检查；`evaluate` 运行完整独立 shape 测试；`model` 运行真实模型对照；`profile` 导出 CUDA 时间线；`build` 编译并作 smoke test。`setup` 用于重建最小 CUDA 编译器，不需要在当前机器重复运行。

## 代码接口

```python
from attention import decode_attention

# Q [B,Hq,1,D]，K/V [B,Hkv,T,D]；所有 KV 位置可见。
output = decode_attention(q, k, v, strategy='auto')
```

支持 FP16/FP32，D=64/128/256，T=1..8192，B=1..16，Hq≤128，Hq 为 Hkv 的整数倍；最后一维 stride=1，外层允许合法非连续视图。FP32 累加和 softmax。仅推理，不支持原始算子的 mask、dropout 或反向传播。

`auto` / `auto_v2` 使用独立调参冻结的 CUDA/Triton 策略；规则在 `results/v2/policy.json`，不在线调参。FP32 使用 CUDA 向量路径。`auto_v1`、`single`、`split128/256/512/1024` 保留历史对照；`vector256`、`triton128/256`、`tensor128` 可显式比较。Tensor Core 快路径仅支持 FP16。模型适配仅替换适用的无 mask 单 token decode；prefill、显式 mask 或不受支持的 Attention 变体继续使用原 SDPA，并保留对应 mask formatter。

## 阅读与复现

| 入口 | 内容 |
| --- | --- |
| [架构与实现](架构与实现.md) | 线程与访存、GQA 头映射、稳定分块合并、计时与模型适配 |
| [性能优化报告](性能优化报告.md) | 新版全部对照、回退成本、成功与退化形状 |
| [首版实验报告](实验报告.md) | 原始基线、边界与历史证据 |
| [GitHub调研与优化方案](GitHub调研与优化方案.md) | 固定 commit、参考机制、许可证与数值保护 |
| [环境与复现](环境与复现.md) | 依赖、官方工具来源与校验、完整命令入口、清理要求 |
| [学习与面试计划](学习与面试计划.md) | 整体架构、模块改写和四轮模拟面试 |
| `csrc/decode.cu` | Attention 核心内核及归约/Softmax/RMSNorm 前置练习 |
| `attention.py` / `model_adapter.py` | PyTorch 接口、策略和模型注册后端 |
| `results/v2/` | 新版调参、保留测试、模型回放、源码快照、时间线与交付检查 |

学习继续采用“完整交付 → 整体架构 → 分模块改写验证 → 多轮模拟面试”。AI 交付不代表已经独立掌握。项目三个人理解尚未检查，整体架构模块约 0%；项目一、二既有学习证据保留。

## 复现新实验

WSL 中运行 `evaluate_v2.py --phase tune` 可重做调参，`--phase test` 重做保留测试；`model_evaluate_v2.py` 对照 eager SDPA、eager Tensor、graph SDPA、graph CUDA 和 graph Tensor。`report_v2.py` 仅从现有原始 JSON 重建优化报告，`validate_v2.py` 核验交付。原始 v1 实验不应覆盖新版数据。

## 范围与贡献边界

本项目独立实现连续维度 KV 布局的单 token Attention，研究低 batch 下的 KV 分块并行及额外合并开销。分块稳定合并已有 Flash-Decoding 等研究基础，不将其当作原创算法；没有承诺超过成熟 Flash/SDPA。

分页 KV、量化、训练、多 GPU、生产服务和其他硬件不属于本轮交付。算子 Graph 速度、普通 eager 调用与完整生成速度分别报告，不相互替代。逻辑 KV GB/s 不等于实际 DRAM 带宽。

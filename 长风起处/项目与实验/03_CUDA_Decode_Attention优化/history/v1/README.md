# 面向小批量 GQA 的 CUDA Decode Attention 优化

适配本地 RTX 4060 Laptop 8GB。已交付 CUDA C++ 内核、PyTorch 接口、单块与 KV 分块对照、数值稳定合并、独立调参与 shape 策略、CUDA 时间线、真实 Qwen2.5-0.5B 模型接入和实验报告。

**当前结果：**12 项 GPU 功能/边界测试通过；96 组 shape × 9 种方法的 864 个算子对照通过；72 次模型性能回放和 12 个框架生成对照逐 token ID 一致。auto 相对自有 single 的算子 Graph 几何平均速度比 2.065×，相对 SDPA auto 为 0.928×；完整模型约 1.011×，尚不足以证明稳定加速。

**验证限制：**Nsight 硬件计数器权限不足，Compute Sanitizer 的 WDDM 调试接口未启用，相关检查未通过有效验证。成功采集的 CUDA 时间线用于分析 grid、启动次数、寄存器和共享内存；不能冒充硬件带宽/实际 occupancy 计数器或 sanitizer 无错误证明。详见[实验报告](实验报告.md)。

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

保留 `single`、`split128/256/512/1024` 与 `auto`。auto 在独立调参集冻结：T≤256 使用 single，否则 split128。模型适配仅替换适用的无 mask 单 token decode；prefill、显式 mask 或不受支持的 Attention 变体继续使用原 SDPA，并保留对应 mask formatter。

## 阅读与复现

| 入口 | 内容 |
| --- | --- |
| [架构与实现](架构与实现.md) | 线程与访存、GQA 头映射、稳定分块合并、计时与模型适配 |
| [实验报告](实验报告.md) | 数值、性能、成功与失败 shape、真实模型及验证限制 |
| [环境与复现](环境与复现.md) | 依赖、官方工具来源与校验、完整命令入口、清理要求 |
| [学习与面试计划](学习与面试计划.md) | 整体架构、模块改写和四轮模拟面试 |
| `csrc/decode.cu` | Attention 核心内核及归约/Softmax/RMSNorm 前置练习 |
| `attention.py` / `model_adapter.py` | PyTorch 接口、策略和模型注册后端 |
| `results/` | 全部原始样本、源码哈希、CUDA trace、工具退出码与交付检查 |

学习继续采用“完整交付 → 整体架构 → 分模块改写验证 → 多轮模拟面试”。AI 交付不代表已经独立掌握。项目三个人理解尚未检查，整体架构模块约 0%；项目一、二既有学习证据保留。

## 范围与贡献边界

本项目独立实现连续维度 KV 布局的单 token Attention，研究低 batch 下的 KV 分块并行及额外合并开销。分块稳定合并已有 Flash-Decoding 等研究基础，不将其当作原创算法；没有承诺超过成熟 Flash/SDPA。

分页 KV、量化、训练、多 GPU、生产服务和其他硬件不属于本轮交付。算子 Graph 速度、普通 eager 调用与完整生成速度分别报告，不相互替代。逻辑 KV GB/s 不等于实际 DRAM 带宽。

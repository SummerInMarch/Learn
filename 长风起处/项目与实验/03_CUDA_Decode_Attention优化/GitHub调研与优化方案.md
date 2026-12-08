# GitHub 调研与性能改进（2026-12-04）

目标是改善现有项目在本机 RTX 4060 Laptop 8GB 上的真实性能。保留首版结果，参考成熟实现的设计，独立实现受控范围的改进；不以换包装、只对比数学后端或挑最大倍率作为成果。

## 查阅版本与采用的机制

| 上游项目 | 固定版本 | 查阅文件与采用机制 |
| --- | --- | --- |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer/tree/0c1a3acbab71f8831bef3dcd64352a095a9db3c7) | `0c1a3acbab71f8831bef3dcd64352a095a9db3c7` | `include/flashinfer/attention/decode.cuh`：向量宽度、沿 head 维分配线程、GQA 重用 KV 和分块并行 |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention/tree/a135446e42dc6af8c8e9047d55ec7632dc09dfe9) | `a135446e42dc6af8c8e9047d55ec7632dc09dfe9` | `flash_fwd_launch_template.h`：split-KV 调度以及小 batch 与额外合并之间的取舍 |
| [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8) | `bb823b3e06983d71485a8e1f23715ebd87d98ef8` | `nanovllm/engine/model_runner.py`：固定地址、预热捕获、按桶重放与 KV 元数据管理 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/f727eab9afb29fbf6a8a0f1aed30c369a1949bbc) | `f727eab9afb29fbf6a8a0f1aed30c369a1949bbc` | `docs/speculative.md`、`common/speculative.cpp`：基于历史 n-gram 的低成本草稿及使用边界 |

源码和许可证原文只供阅读，不执行下载内容。文件 URL、固定 commit 和 SHA-256 保存在 `references/sources.json`；这些是查阅时版本，不代表最新版本。许可证分别为 FlashInfer Apache-2.0、FlashAttention BSD-3-Clause、nano-vLLM MIT、llama.cpp MIT，原许可证与文件头保留在对应子目录。

本轮没有直接复制上述内核或执行器实现。参考的是公开设计，自己的代码适配当前 PyTorch 2.14.1、Transformers 5.25 与 Qwen2；不将向量化、Tensor Core、KV 分块或 CUDA Graph 称为原创算法。

## 对首版瓶颈的改动

1. CUDA C++ 向量内核：从一个 warp 每次一个 token 改为八 lane 一个 token，使用 16-byte 向量读取，一块并行处理更多 KV token；用在线 softmax 和稳定状态合并替代 shared logits。未对所有 shape 保证改善，保留其独立对照。
2. Triton SIMT 交叉实现：张量化 QK、softmax、加权 V，扩大 tile 内 token 并行；适用于普通多头等 KV 重用较少的情况。
3. GQA Tensor Core 路径：将共享同一 KV head 的 query heads 打包为矩阵行，K/V 每个 tile 供多行重用，通过 Tensor Core 计算 QK 和加权 V。softmax 与跨块状态使用 FP32，概率参与第二次矩阵乘前转换为 FP16，需要单独检查误差。
4. shape 选择：只在独立长度 192/768/3072 上选择后端；正式测试长度为 63/255/513/1536/4095/8191，不含 T=1。公开所有 shape、退化情况和候选后端。
5. 项目一低延迟路径：用固定 KV 与 GPU 显式位置、GPU token 反馈重放整个模型 decode。普通 Engine 的连续批处理接口继续保留，新路径限一个活动请求，不将单请求延迟收益说成服务整体吞吐收益。

## 测量与数值保护

按轮随机打乱对照方法，所有方法共享输入、设备和进程；分别记录 CUDA Graph 算子执行和普通 eager 调用，避免把 Triton 的 Python 调度开销隐藏起来。主基线为 SDPA 自动选择，并强制 Flash 作验证。

开发阶段发现部分 FP16 低分差位置会改变贪心选择。教师强制的单步诊断显示 logits 有约 0.02 级浮点差异，不能将其直接归因于 KV 错位，也不能忽略 token 分歧。因此模型图路径固定加入 top-2 分差 0.125 的保护：在完整结果返回前，若任何图步骤低于阈值，则整体回退原 SDPA 路径。回退费用计入总延迟，保留失败/退化场景，不对外发送可回滚 token。

这个阈值是保守的工程保护，不是任意输入的数值误差上界证明。最终仍以实际框架对照、全部逐 ID 检查、回退比例与计时结果描述边界。图初始化/编译单列，不计入已经准备好模型后的请求延迟；不能宣传成冷启动收益。

## 项目二的范围

工作区中的神经草稿优化版已另有固定 KV、图执行与成本策略实现和正式报告。本轮保留这些实现和默认入口，不覆盖已有成果。额外历史查找候选做过CPU和GPU检查，但两轮均在自由生成的逐ID检查失败；加入低分差保护后仍未解决，因此拒绝纳入当前运行路径，不计算复制子集的加速成果。代码与失败证据归档在`history/rejected_lookup_20261204`。项目二当前可用优化结果以它的`性能优化报告.md`为准。

## 验证限制

继承首版的 Nsight 计数器权限与 WDDM Sanitizer 限制；没有修改 Windows 权限、调试接口或驱动。新的内核与图路径必须通过数值/缓存/复用检查和 CUDA 时间线观察，但不能写成已经获得硬件计数器或 sanitizer 无错误证明。

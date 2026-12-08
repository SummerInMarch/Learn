# GitHub调研与优化方案（2026-12-03）

## 调研结论

现有项目的小模型草稿几乎与目标单步一样贵。先优化实际执行路径，再用相同后端的直接生成作对照，才能判断投机的额外收益。保留首版代码与`full_evaluation.json`，新增快速后端和独立实验。

| 项目与查阅版本 | 参考点 | 本项目取舍 |
| --- | --- | --- |
| [Sequoia](https://github.com/Infini-AI-Lab/Sequoia/tree/0ff3ff71475ca148f2dfb7545e0de5caf5c67b39) | `Engine/Engine.py` 的固定输入形状、预热、CUDA Graph捕获与重放；按验证块大小建立图 | 使用线性草稿，按1至9 token捕获目标图；未引入树搜索与树状mask |
| [UMbreLLa](https://github.com/Infini-AI-Lab/UMbreLLa/tree/e257e062fe87ccb1189306666add127fab2b93fb) | `umbrella/attn/cache.py` 的预分配KV、显式位置写入与有效长度管理 | 适配当前Transformers 5.25的Qwen2 forward；不引入AWQ、FlashInfer或整套框架 |
| [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding/tree/cada4fe6ec7368d41c386ec3fb94fa11268971eb) | 从历史片段提供低成本草稿 | 当前主线继续验证神经草稿；提示词重复度相关的方法留作独立对照，不能把复制任务收益推广到通用任务 |
| [LLMSpeculativeSampling](https://github.com/feifeibear/LLMSpeculativeSampling) | 基础草稿/目标实现与模型成本差距的边界说明 | 保留自己已有贪心验证与正确性工具，避免只更换封装后宣称原创优化 |

本轮参考公开设计，自行实现适配层；没有训练新草稿模型，也不声称CUDA Graph或动态投机是原创。上述固定commit用于追溯查阅时的源码。

## 性能诊断证据

`profile_runtime.py` 在首版8 token生成上记录CPU/CUDA活动。带profiler的直接路径墙钟约281ms，CUDA活动时间合计约107ms，共9244条CUDA活动事件；固定草稿路径约584ms、CUDA活动合计约247ms。profiler有额外开销，事件合计也不能直接当作GPU利用率，但说明CPU发射、同步和GPU内核之间的空隙值得优化。原始记录在`results/profile_summary.json`与`profile_*.txt`。

## 实现改进

- `FixedKV` 固定分配每层KV，以位置索引原地写入，拒绝时仅回退有效长度。显式因果mask屏蔽旧请求和拒绝尾部，不做每轮KV拼接。
- `ModelRunner` 捕获forward、mask构建与argmax，重放时只更新输入与位置。目标直接生成和块验证共享同一实现，草稿也使用图。
- 模型prefill继续使用经过验证的动态路径，再复制到固定KV。图捕获、预热与合成硬件校准属于服务准备成本，单独记录，不能声称冷启动也获得同等收益。
- `GraphCostPolicy` 将首轮草稿prefill、暂停后的补算与稳态单步成本分离；使用独立合成输入校准耗时、请求内更新接受估计，并用剩余输出预算摊销启动费用。短输出不强制进行昂贵的探测。
- 固定地址缓冲区在请求间保留；有效长度在完成或异常时清零。该后端单请求串行拥有，不支持多线程同时重放同一图。

## 实验约束

同时比较首版动态KV直接生成、固定KV eager、图直接生成、图固定草稿、图成本策略和关闭暂停消融。这样可以区分执行后端收益与投机算法收益。

超参数只使用原有四条调参提示词，候选顺序随机交错、每候选两次；冻结后回放原有8种配置和新增8种保留配置。新增提示词覆盖TCP、事件重试、合并列表与LRU代码，输出32/96 token，未用于选择参数。性能仍是有限合成负载，保留全部退化配置与严格token对照失败。

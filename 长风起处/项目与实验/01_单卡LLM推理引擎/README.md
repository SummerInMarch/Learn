# 单卡小型 LLM 推理引擎

2026-12-04新增单活动请求的CUDA Graph延迟路径：`run_engine.ps1 -Mode graph`。复用同一Qwen2权重，固定KV与GPU位置，捕获token反馈，并对FP16低分差结果回退原SDPA。与项目三联合测试300次模型回放、20个框架对照逐ID一致；12配置中包含回退的总耗时几何平均速度比为1.416×，6配置仍退化。模型/图准备成本单列，不代替下述连续批处理Engine，也不把单请求速度推广为服务吞吐。详见相邻项目三的[性能优化报告](../03_CUDA_Decode_Attention优化/性能优化报告.md)。

面向 RTX 4060 Laptop 8GB 的可运行推理服务项目。实现单请求生成、请求级 KV 生命周期、请求队列、串行/静态/连续批处理、HTTP 服务和可复现实验。限定 Qwen2 全注意力结构与贪心生成，权重、模型 forward 和 GPU 算子使用 Transformers/PyTorch。

## 从这里开始

在 Windows PowerShell 中运行以下命令，默认一次提交三个不同问题并输出结果、请求指标和调度事件。

```powershell
& 'D:\MyProject\Learn\长风起处\项目与实验\01_单卡LLM推理引擎\run_engine.ps1'
```

默认使用 WSL2 Ubuntu-24.04、`/home/dev/venvs/llm-engine` 与项目内已经下载的 Qwen2.5-0.5B-Instruct。新引擎默认 FP32，作为8GB显存内的正确性与调度基线。原始逐行教学入口 `run_minimal.ps1` 继续保留，使用此前的 FP16 最小循环。

完整学习按以下顺序进行。

1. 阅读 [架构与实现](架构与实现.md)，追踪一个请求从提交到释放的全过程。
2. 阅读 [实验报告](实验报告.md)，了解实际完成的测试、结果和限制。
3. 按 `Request → Engine.tick → Engine.forward → Service → evaluate` 阅读和修改代码。
4. 用代码修改与复现实验准备模拟面试，个人掌握情况见上级笔记。

## 文件与职责

| 文件 | 职责 |
| --- | --- |
| `engine.py` | 请求状态、输入验证、预算准入、调度、左 padding、KV 合批/拆分、生成与资源释放 |
| `serve.py` | 本地 JSON HTTP 接口、单 GPU 工作线程、并发提交、取消与关闭 |
| `demo.py` | 多请求命令行演示 |
| `evaluate.py` | 框架/无缓存对照、固定负载回放、缓存性能实验、HTTP 与正式服务入口验证 |
| `test_engine.py` | 无需下载模型的调度、padding、取消、限制和故障回收检查 |
| `generate.py` / `test_generate.py` | 原始单请求最小实现与其回归检查 |
| `results/` | 原始 JSON、日志和依赖/环境记录 |

## 运行与复现

以下命令在 Windows PowerShell 中执行。入口自动以项目目录为工作目录。

```powershell
# 7 项 CPU 微型模型检查，无需重新下载权重。
& 'D:\MyProject\Learn\长风起处\项目与实验\01_单卡LLM推理引擎\run_engine.ps1' -Mode test

# 完整 GPU 正确性与性能实验，默认每种负载/策略重复三次。
& 'D:\MyProject\Learn\长风起处\项目与实验\01_单卡LLM推理引擎\run_engine.ps1' -Mode evaluate

# 前台启动本地服务，Ctrl+C 结束并释放请求资源。
& 'D:\MyProject\Learn\长风起处\项目与实验\01_单卡LLM推理引擎\run_engine.ps1' -Mode serve
```

在 WSL 的本项目目录中也可直接运行，支持进一步选择参数。

```bash
~/venvs/llm-engine/bin/python demo.py --policy static --prompt '解释KV缓存' --prompt '写三个排序算法'
~/venvs/llm-engine/bin/python serve.py --port 8765 --max-batch 4
~/venvs/llm-engine/bin/python evaluate.py --repeats 3 --output results/full_evaluation.json
```

服务默认监听 WSL 的 `127.0.0.1:8765`，Windows 通过 WSL localhost 转发访问。HTTP 示例在 WSL 或能访问该监听的终端执行。

```bash
curl http://127.0.0.1:8765/health
curl -X POST http://127.0.0.1:8765/generate -H 'Content-Type: application/json' -d '{"prompt":"用一句话解释KV缓存","max_new_tokens":32}'
curl http://127.0.0.1:8765/metrics
curl http://127.0.0.1:8765/requests
curl -X DELETE http://127.0.0.1:8765/requests/REQUEST_ID
```

`POST /generate` 等待生成完成后返回 JSON，包含 `token_ids`、`text`、`finish_reason`、TTFT、排队耗时、总延迟与逐 token 间隔。另一个客户端可查询在途 ID 并取消。非法请求返回 400，队列满返回 429，生成超时返回 504，引擎错误返回 500。达到上限或选出 EOS 时结束，返回 ID 包含 EOS，显示文本隐藏特殊 token。

## 容量与接口约定

- 默认输入最多512 token，输出最多128 token，活动批次最多4，请求等待队列最多64。
- `Engine` 由一个线程拥有，服务通过条件变量保护提交和 tick，每轮边界可加入新请求。
- KV 默认工作预算256MiB，按模型层数/KV头数/精度/请求长度估算，并为合批与拆分临时张量预留三倍空间。权重和算子工作区额外占用显存，运行时 OOM 通过异常清理所有在途请求。
- 每个请求独占裁去 padding 后的 KV 张量。结束、取消和异常会清空引用，PyTorch 内存池可能继续保留已申请显存。
- 模型权重固定 revision、SHA-256 与环境安装方式见 [本地GPU环境](本地GPU环境.md)。`requirements.txt` 安装应用依赖，GPU 版 PyTorch 单独按该环境记录安装。

## 实现边界

这是小规模单卡完整服务基线，当前核心实验为 FP32、Qwen2.5-0.5B、最大 batch 3 的公开模型/合成负载。连续批处理采用请求独立连续 KV，逐轮 padding/合批/复制。新请求先独立 prefill，再与在途请求共同 decode。静态策略在一组请求全部退出前不补入新请求，组内可压缩已完成行。

分页 KV、自定义 Attention CUDA kernel、采样、流式传输、前缀共享、分布式部署和生产级安全治理属于后续扩展。性能结论以报告中的设备、精度与负载为边界。连续批处理对短输出、较长 prefill 或更高并发的收益需要另做实验。

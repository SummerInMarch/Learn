"""从完整优化实验生成报告，分别呈现后端与投机收益。"""
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent


def main():
    d=json.loads((ROOT/"results/optimized_evaluation.json").read_text(encoding="utf-8"))
    if d["status"]!="complete":
        raise RuntimeError("实验尚未完整完成")
    rows=d["measurements"]
    summary=d["summary"]
    overall=summary["overall"]
    cost=overall["all"]["graph_cost"]
    fresh=overall["fresh"]["graph_cost"]
    lines=["# 性能优化报告（2026-12-04）","","## 结果概要","",
           f"本轮{len(d['workload']['test'])}种配置 × 6种方法 × {d['repeats']}次重复，共{len(rows)}次真实GPU回放全部逐token ID匹配原目标直接生成。"
           f"图成本策略相对原始直接生成的几何平均速度比为{cost['geomean_vs_eager']:.3f}×，"
           f"相对同样使用图的直接生成为{cost['geomean_vs_graph']:.3f}×。"
           f"在新增保留测试上，两项分别为{fresh['geomean_vs_eager']:.3f}×和{fresh['geomean_vs_graph']:.3f}×。","",
           "速度比大于1才表示加速。第一项同时包含执行后端与投机的收益，第二项才反映在优化后端之上的投机增量。"
           "以下保留全部退化配置，不用单个最佳案例代替整体效果。","",
           "## GitHub参考与自有实现","",
           "参考[Sequoia的图执行器](https://github.com/Infini-AI-Lab/Sequoia/blob/0ff3ff71475ca148f2dfb7545e0de5caf5c67b39/Engine/Engine.py)"
           "和[UMbreLLa的KV管理](https://github.com/Infini-AI-Lab/UMbreLLa/blob/e257e062fe87ccb1189306666add127fab2b93fb/umbrella/attn/cache.py)，"
           "独立实现当前Transformers 5.25/Qwen2适配层：固定KV原地写入、有效长度回退、显式因果mask、按验证块捕获CUDA Graph并包含argmax。"
           "原有权重、FP16、SDPA、贪心目标均保持一致。没有训练新草稿，也不把图执行或动态投机称为原创。","",
           "成本策略将草稿首次prefill与暂停后的同步开销同稳态每步费用分离，依据剩余输出预算摊销启动费用。"
           "离线合成校准只测硬件耗时，请求内估计只用已经观测的接受前缀；四条调参提示词用于选超参。","",
           "## 条件与实验设计","",
           f"- {d['environment']['gpu']}，8GB独立显存；PyTorch {d['environment']['torch']}、Transformers {d['environment']['transformers']}。",
           "- 目标Qwen2.5-1.5B-Instruct、草稿Qwen2.5-0.5B-Instruct，沿用首版固定revision和权重；batch=1、FP16、SDPA。",
           "- 旧测试8配置：文本/代码 × 长短上下文 × 16/64输出。新增保留测试8配置：TCP、事件重试、合并列表、LRU代码 × 32/96输出。新增提示词未用于参数选择。",
           f"- 调参仅使用原有四条调参提示词。4种候选 × 4案例 × 2次，随机交错，共32次，冻结参数{d['selected_policy']}。",
           f"- 六种方法均单独预热；每配置每轮随机交错运行、重复{d['repeats']}次。报告配置内延迟中位数，再对配置速度比取几何平均。最小/最大值留在JSON。",
           "- 使用同步墙钟，包含模型prefill、prefill到固定KV的复制、草稿同步、验证、CPU控制与策略；编码、加载、图捕获、合成校准与文件写入在计时外。",
           f"- 图初始化与固定KV准备约{d['graph_initialization_ms']/1000:.2f}秒，不含权重加载与后续合成校准。因此结果适用于模型和图已准备好的运行器，不代表单次冷启动同样获益。",
           "- 性能回放禁用EOS以控制长度；另有4提示词×4后端/策略的真实EOS对照。性能不是语义质量测评或生产流量分布。","",
           "## 整体对照","",
           "| 方法 | 全部：相对原始直接 | 全部：相对图直接 | 旧测试：相对图直接 | 新测试：相对图直接 | 全部快于图直接 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method,r in overall["all"].items():
        lines.append(f"| {method} | {r['geomean_vs_eager']:.3f}× | {r['geomean_vs_graph']:.3f}× | "
                     f"{overall['old'][method]['geomean_vs_graph']:.3f}× | {overall['fresh'][method]['geomean_vs_graph']:.3f}× | {r['wins_vs_graph']}/{r['cases']} |")
    lines += ["","`eager_direct`是原始动态KV；`static_direct`是固定KV但不捕获图；`graph_direct`是固定KV+图。"
              "这三者区分缓存布局和图执行收益。`graph_fixed4`使用固定草稿；`graph_cost`为改进成本策略；"
              "`graph_no_stop`保留启动门槛但关闭运行时退化暂停，用于消融。","",
              "## 每配置中位延迟（ms）","",
              "| 配置 | eager直接 | static直接 | graph直接 | graph固定4 | graph成本 | graph关闭暂停 | 成本相对graph直接 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lookup={(r["case"],r["method"]):r for r in summary["by_case"]}
    methods=("eager_direct","static_direct","graph_direct","graph_fixed4","graph_cost","graph_no_stop")
    for c in d["workload"]["test"]:
        fields=[f"{lookup[(c['id'],m)]['latency_median_ms']:.1f}" for m in methods]
        lines.append("| "+c["id"]+" | "+" | ".join(fields)+f" | {lookup[(c['id'],'graph_cost')]['speedup_vs_graph']:.3f}× |")
    lines += ["","## 成本分项与资源","",
              "| 方法 | 草稿接受/提议 | 每请求草稿均值(ms) | 验证均值(ms) | 策略均值(ms) | allocated峰值(MiB) |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method in methods:
        rs=[r for r in rows if r["method"]==method]
        accepted,proposed=sum(r["accepted"] for r in rs),sum(r["proposed"] for r in rs)
        rate=f"{accepted}/{proposed} ({accepted/proposed:.1%})" if proposed else "—"
        lines.append(f"| {method} | {rate} | {statistics.mean(r['draft_ms'] for r in rs):.2f} | "
                     f"{statistics.mean(r['verify_ms'] for r in rs):.2f} | {statistics.mean(r['controller_ms'] for r in rs):.3f} | "
                     f"{max(r['peak_allocated_bytes'] for r in rs)/2**20:.1f} |")
    lines += ["","显存包含本次实验同时驻留的两套固定KV和图资产，所有方法共享这一测量条件；"
              "allocated是PyTorch活跃张量，不是整张卡占用，也不是单个方法独占部署时的最低显存需求。"
              "reserved与每轮草稿同步长度、是否prefill、目标调用数、token可用时间均在原始JSON中。","",
              f"暂停消融：完整策略相对图直接为{overall['all']['graph_cost']['geomean_vs_graph']:.3f}×，关闭暂停为{overall['all']['graph_no_stop']['geomean_vs_graph']:.3f}×，整体几乎相同；"
              f"新增测试上关闭暂停为{overall['fresh']['graph_no_stop']['geomean_vs_graph']:.3f}×，还略高于完整策略。不能声称暂停模块已取得稳定独立收益。"
              "固定KV单独使用eager也没有提速；主要执行收益来自图重放。","",
              "## 失败边界与可信范围","",
              "短输出不足以摊销草稿启动时，成本策略直接使用优化后的目标生成；这类结果主要来自图后端。"
              "较长、高接受任务有机会得到投机额外收益，但低接受率、同步补算和成本预测偏差仍可能退化。"
              "摊销依据剩余输出预算，不能预知实际EOS；预算很长但自然回复很短时仍可能多付启动成本。"
              "暂停消融的差异只反映当前实现与样本，不能当作统计显著性的证明。","",
              "只有4条新增提示词、每配置3次重复；多个输出长度共享同一提示词，不是16个独立任务。"
              "桌面活动、温度和时钟可能波动，单卡结果不能外推到其他模型、长上下文、并发服务或GPU。"
              "FP16不同块大小仍有数值差异风险；全部逐ID通过仅覆盖本次样本，没有随机采样分布保证。","",
              "## 验证与复现","",
              "- CPU边界与随机Qwen2：原11项+新增6项，覆盖固定KV、EOS、拒绝、跨请求隔离、异常重试、启动成本分离。",
              f"- CUDA Graph初步检查：4个调参提示词×5路径、32 token全部逐ID通过；正式EOS对照16项，正式性能回放{len(rows)}项严格通过。",
              "- `results/optimized_evaluation.json`：源码快照、合成校准、冻结参数、全部提示词、随机顺序及逐轮结果；首版`full_evaluation.json`保留。",
              "- `results/optimized_evaluation.log`：完整进度；`results/profile_summary.json`及`profile_*.txt`：首版CPU/CUDA诊断，profiler耗时不用于正式性能排名。",
              "- `run_speculative.ps1`：默认优化版demo并严格检查；`-Mode test`运行CPU检查；`-Mode evaluate`运行优化版实验。原版入口为`legacy-demo`与`legacy-evaluate`。",
              "- `report_optimized.py`：只读完整结果生成本报告；`GitHub调研与优化方案.md`：查阅版本、取舍与归因。","",
              "## 求职表述边界","",
              "可围绕瓶颈诊断、固定KV、CUDA Graph、启动/稳态成本分离及公平消融解释个人工作。"
              "陈述速度比时同时给出原始和优化直接基线，并说明是热运行、固定设备与有限任务。"
              "不能把后端的全部收益归为投机算法，也不能声称每种请求都加速或已有生产接入。",""]
    (ROOT/"性能优化报告.md").write_text("\n".join(lines),encoding="utf-8")
    print("optimized report generated")


if __name__=="__main__":
    main()

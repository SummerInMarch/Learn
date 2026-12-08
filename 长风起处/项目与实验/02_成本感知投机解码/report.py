"""只从完整原始 JSON 生成实验报告，不手填性能结论。"""
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "results/full_evaluation.json").read_text(encoding="utf-8"))
    if data["status"] != "complete":
        raise RuntimeError("实验尚未完整完成")
    rows, summary = data["measurements"], data["summary"]
    if not all(r["correct"] for r in rows):
        raise RuntimeError("含有不正确的测量")
    methods = list(summary["overall"])
    lines = ["# 实验报告（2026-12-03）", "", "## 结论与验收", "",
             f"完成了可运行的贪心投机解码、双KV回退、八种对照方法、成本策略及暂停消融。"
             f"11项CPU测试通过；真实模型四条提示词通过框架/无缓存检查及四种投机策略对照；"
             f"测试集{len(data['workload']['test'])}种配置 × {len(methods)}种方法 × {data['repeats']}次重复，"
             f"共{len(rows)}次回放全部与目标直接生成逐token ID一致。", "",
             "以下速度比均为目标直接生成延迟除以当前方法延迟，大于1表示更快。"
             "成本策略是已实现并验证的候选方法，是否优于其他策略以实测为准。", "",
             "## 环境与测量方法", "",
             f"- GPU：{data['environment']['gpu']}，{data['environment']['total_memory_bytes']/2**30:.2f} GiB独立显存；不使用系统共享内存扩充预算。",
             f"- Python {data['environment']['python']}、PyTorch {data['environment']['torch']}、Transformers {data['environment']['transformers']}；WSL2 Ubuntu 24.04。",
             "- 目标Qwen2.5-1.5B-Instruct，草稿Qwen2.5-0.5B-Instruct；固定revision、完整配置与来源记录在原始JSON。FP16、SDPA、batch=1。",
             "- 四条手写调参提示词与四条独立测试提示词分离；测试按文本/代码 × 长短上下文 × 16/64输出形成8种配置。短输入41/46 token，长输入278/286 token。不是标准任务榜单或企业流量。",
             f"- 成本余量margin只在调参集从0/0.05/0.10中选择，冻结为{data['selected_margin']:.2f}；每个请求的新策略只使用本请求过去的观测。测试结果不反向调参。",
             f"- 预热覆盖direct/fixed4/heuristic/confidence/cost五条策略路径；fixed1/2和关闭暂停的消融未单独预热。测试每轮以固定随机种子交错方法顺序，重复{data['repeats']}次，报告每配置中位数和跨配置速度比几何平均。原始JSON保留最小/最大值。",
             "- 使用CUDA同步墙钟，计入prefill、草稿补算、验证、策略及CPU控制。输入编码、权重加载、文件写入与正确性对照在计时外。TTFT不含网络和排队。",
             "- 性能回放禁用EOS以控制输出长度；可能继续生成自然停止点之后的内容，不能据此评估语义质量或自然会话分布。独立正确性检查使用真实EOS。",
             "- 主表所有方法双模型常驻，统一运行条件；另测目标单独常驻的显存，不把双模型基线的显存冒充单模型需求。", "",
             "## 整体对照", "",
             "| 方法 | 几何平均速度比 | 快于直接生成的配置 | 各配置中位延迟之和(ms) |",
             "| --- | ---: | ---: | ---: |"]
    for method, r in summary["overall"].items():
        lines.append(f"| {method} | {r['geomean_speedup']:.3f}× | {r['wins']}/{r['cases']} | {r['sum_case_median_ms']:.1f} |")
    lookup = {(r["case"], r["method"]): r for r in summary["by_case"]}
    lines += ["", "上述8种配置等权，并非按生产流量加权；中位延迟之和也不是并发吞吐。", "",
              "## 各配置延迟中位数（ms）", "",
              "| 配置 | direct | fixed2 | fixed4 | heuristic | confidence | cost | cost_no_stop |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for case in data["workload"]["test"]:
        values = [f"{lookup[(case['id'], m)]['latency_median_ms']:.1f}" for m in ("direct", "fixed2", "fixed4", "heuristic", "confidence", "cost", "cost_no_stop")]
        lines.append("| " + case["id"].removeprefix("test_") + " | " + " | ".join(values) + " |")
    lines += ["", "## 耗时、接受情况与显存", "",
              "| 方法 | 草稿接受/提议 | 每请求草稿耗时均值(ms) | 验证耗时均值(ms) | 策略自身耗时均值(ms) | allocated峰值(MiB) |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        proposed, accepted = sum(r["proposed"] for r in subset), sum(r["accepted"] for r in subset)
        rate = f"{accepted}/{proposed} ({accepted/proposed:.1%})" if proposed else "—"
        lines.append(f"| {method} | {rate} | {statistics.mean(r['draft_ms'] for r in subset):.2f} | "
                     f"{statistics.mean(r['verify_ms'] for r in subset):.2f} | {statistics.mean(r['controller_ms'] for r in subset):.3f} | "
                     f"{max(r['peak_allocated_bytes'] for r in subset)/2**20:.1f} |")
    solo = data["target_only_memory_check"]
    lines += ["", f"目标单独常驻的额外检查：allocated峰值{solo['peak_allocated_bytes']/2**20:.1f} MiB；"
              f"主表双模型常驻初始allocated为{data['environment']['loaded_allocated_bytes']/2**20:.1f} MiB。"
              "这些是PyTorch活跃张量，不含Windows桌面占用。reserved内存池值也保留在JSON。", "",
              "策略自身耗时只包含choose/observe，不含草稿模型推理；后者往往才是主要代价。"
              "验证耗时不含首次目标prefill，因此表内分项不会简单相加等于总延迟。"
              "接受/提议会把拒绝后的未使用尾部计入提议分母；成本策略内部估计则只统计实际匹配前缀与首个拒绝。", "",
              "## 收益、消融与失败边界", ""]
    cost, ablation = summary["overall"]["cost"], summary["overall"]["cost_no_stop"]
    lines.append(f"成本策略的几何平均速度比为{cost['geomean_speedup']:.3f}×，关闭暂停后为{ablation['geomean_speedup']:.3f}×。"
                 "这项消融同时保留校准和探测；两者均未免除草稿首轮预填充成本。不要把两个结果的差值全部归因于纯Python判断开销。")
    slower = [r for r in summary["by_case"] if r["method"] != "direct" and r["proposed"] and r["speedup"] < 1]
    if slower:
        r = max(slower, key=lambda x: x["accepted"] / x["proposed"])
        lines += ["", f"接受率与速度不等价的实测例子：{r['case']} / {r['method']} 接受率"
                  f"{r['accepted']/r['proposed']:.1%}，速度比仅{r['speedup']:.3f}×。"
                  "草稿逐步生成、首次补算、验证块变长以及拒绝尾部浪费都会抵消减少目标forward的收益。"]
    lines += ["", "成本模型用独立接受概率和近似验证成本外推，可能误判；短输出还要承担3轮校准和2轮探测，长上下文增加草稿首次同步成本。"
              "暂停保持草稿权重在显存，恢复时又要追上遗漏历史。当前结果不等于找到了全局最优策略。", "",
              f"调参每个候选仅跑一轮、调参集很小，超参数选择可能受测量噪声影响；测试有{data['repeats']}次重复，仍不足以给出稳定的尾延迟结论或统计显著性承诺。"
              "固定顺序的配置之间也可能有温度/频率漂移。扩大公开任务集、更多重复和功耗/时钟记录属于后续实验。", "",
              "## 正确性与适用边界", "",
              "CPU检查覆盖接受/拒绝、bonus、不同输出预算、首token/EOS接受/EOS纠正、缓存长度、跨请求隔离、策略停用/再探测、目标和草稿forward异常释放，"
              "以及真实随机小Qwen2对照完整前缀无缓存生成。真实GPU性能回放每次也比较所有新增token ID。", "",
              "数学上的相同目标分数可保证贪心选择；FP16的不同块大小可能有数值差异。本次通过是有限输入下的严格检查，不是所有输入的数值等价证明。"
              "没有随机采样分布检查，没有语义质量评测，也没有其他设备、框架全栈或多GPU的性能比较。", "",
              "## 原始文件与复现", "",
              f"- `results/full_evaluation.json`：任务、种子、模型版本、环境、源代码SHA-256、调参结果、{len(rows)}次回放与逐轮事件。",
              "- `results/full_evaluation.log`：模型加载、正确性与回放进度。",
              "- `results/unit_tests.log`：CPU检查及PowerShell test入口验证。",
              "- `run_speculative.ps1 -Mode evaluate`：重新运行完整实验；`report.py` 从完整JSON重建本报告。",
              "- [架构与实现](架构与实现.md)：接口、缓存不变量、公式假设、教学与面试顺序。", "",
              "## 参考与贡献范围", "",
              "投机解码依据[原始论文](https://arxiv.org/abs/2211.17192)，动态参照依据[HF官方说明](https://huggingface.co/blog/dynamic_speculation_lookahead)。"
              "本项目实现共享解码器、缓存与正确性闭环、时间与接受反馈相结合的工程策略及实验；不将已有动态投机概念当作原创。", ""]
    (ROOT / "实验报告.md").write_text("\n".join(lines), encoding="utf-8")
    print("实验报告.md generated")


if __name__ == "__main__":
    main()

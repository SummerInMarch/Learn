"""Generate the report from immutable raw measurements, without running GPU work."""
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def read(name):
    return json.loads((RESULTS / name).read_text(encoding='utf-8'))


def geomean(values):
    return math.exp(statistics.mean(map(math.log, values)))


def compare(rows, baseline, metric):
    ratios = [row['measurements'][baseline][metric] / row['measurements']['auto'][metric] for row in rows]
    return geomean(ratios), sum(value > 1 for value in ratios)


def main():
    test, tune, correct, model = [read(name) for name in
        ['test_evaluation.json', 'tune_evaluation.json', 'correctness.json', 'model_evaluation.json']]
    rows = test['records']
    modelrows = model['records']
    policy = read('policy.json')['selected']
    out = ['# 项目三：实机实验报告', '', '## 结论与交付', '',
        f'完成 CUDA C++ 单 token GQA Attention、单块与四种 KV 分块、稳定 softmax 合并、冻结 shape 策略、PyTorch 接口和真实模型接入。'
        f'{correct["tests"]} 项 GPU 功能/边界测试通过，其中 {len(correct["comparisons"])} 组注意力数值对照；'
        f'正式测试 {len(rows)} 组 shape × 9 种方法，共 {len(rows)*9} 个方法/shape 对照通过。'
        f'完整模型 {len(modelrows)} 次性能回放与 {len(model["framework_checks"])} 个框架生成对照全部逐 ID 一致。', '',
        '算子分块改善了自己的单块实现，但未整体超过成熟 SDPA。完整模型的小幅正负变化不足以证明稳定加速；本项目交付的是可运行实现、测量与适用边界。', '',
        'Nsight 硬件计数器与 Compute Sanitizer 的正式检查受 Windows/WDDM 配置限制，**未通过、未完成有效采集**。CUDA 时间线与启动资源采集成功。不能宣称已获得无越界/无竞争的 sanitizer 证明，或实测了 DRAM 带宽与 achieved occupancy。', '',
        '## 环境与测量口径', '',
        f'{test["environment"]["gpu"]}，{test["environment"]["total_memory_bytes"]/2**20:.0f} MiB 专用显存，'
        f'{test["environment"]["sm_count"]} SM，WSL2 Ubuntu 24.04，Python {test["environment"]["python"]}，'
        f'PyTorch {test["environment"]["torch"]}，CUDA runtime {test["environment"]["cuda_runtime"]}，'
        'nvcc 12.6.85，GCC 13.3。全部算子性能测量为 FP16 输入/输出、FP32 累加；FP32 另作正确性检查。', '',
        f'性能前记录：`{test["environment"]["nvidia_smi"].strip().splitlines()[-1]}`。'
        '没有锁定 GPU 时钟、功耗或独占桌面 GPU；温度、DVFS、其他桌面工作与 CPU 提交可造成噪声。', '',
        f'调参使用 {len(tune["records"])} 组 shape，长度为 192/768/3072。冻结 `T≤{policy["threshold"]} → single`，'
        f'否则 `split{policy["chunk"]}`；候选与原始延迟见 policy.json 与 tune_evaluation.json。'
        '256 与 512 阈值在调参点决策相同，选择前者是并列项的确定性处理，不代表找到精确临界长度。', '',
        '正式测试：B=1/2/4；(Hq,Hkv,D)=(14,2,64)/(16,4,128)/(8,8,64)/(16,2,256)；'
        'T=1/31/128/512/1025/2048/4097/8192，调参与测试长度不重叠。', '',
        f'每个方法先预热 10 次，捕获 16 次算子调用，每次样本 replay {test["iterations"]} 次、'
        f'共 {test["repeats"]} 个 CUDA Event 样本，以中位数作为 Graph latency。'
        '另测普通 eager 循环：预热 5 次，每轮 30 次调用、3 个墙钟样本。编译、输入创建、数学参考和模型加载不在计时内。', '',
        '各 shape 内随机打乱方法顺序，每个方法的多个样本连续采集；不是严格逐轮交错，也没有统计显著性检验。Graph 重用热输入并摊薄 Python 提交；不能直接当作端到端延迟。'
        'eager 强制 Flash 的计时还包含后端 context manager；因此正式主对照使用 sdpa_auto，Flash 的 graph 数据用于核实优化后端。', '',
        '## 算子对照', '',
        '速度比=基线延迟/auto 延迟，>1 表示 auto 更快。每个 shape 先取中位数，再对速度比取几何平均；“胜出”仅指样本中位数较小，不代表统计显著。', '',
        '| 范围 | shape 数 | 相对自有 single（Graph） | 相对 SDPA auto（Graph） | 相对 SDPA auto（eager） |',
        '| --- | ---: | ---: | ---: | ---: |']
    for title, subset in [('全部', rows), ('短上下文 T≤128', [r for r in rows if r['shape'][3] <= 128]),
                          ('长上下文 T≥1025', [r for r in rows if r['shape'][3] >= 1025])]:
        own, _ = compare(subset, 'single', 'graph_median_us')
        device, wins = compare(subset, 'sdpa_auto', 'graph_median_us')
        eager, ewins = compare(subset, 'sdpa_auto', 'eager_median_us')
        out.append(f'| {title} | {len(subset)} | {own:.3f}× | {device:.3f}×（{wins} 胜） | {eager:.3f}×（{ewins} 胜） |')
    flash, fwins = compare(rows, 'sdpa_flash', 'graph_median_us')
    out += ['', f'相对强制 Flash 的 Graph 几何平均速度比为 {flash:.3f}×，{fwins}/{len(rows)} 个 shape 的中位数更快。'
            '所有 shape 的 Flash 均实际可用；未将数学后端作为唯一性能基线。', '',
            '下面固定 B=1、Hq=14、Hkv=2、D=64，仅改变历史长度。单位 µs，均为 Graph 中位数。', '',
            '| T | single | auto | SDPA auto | 强制 Flash | auto 相对 SDPA |',
            '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        if row['shape'][0] == 1 and row['shape'][1:3] == [14, 2]:
            t = row['measurements']
            values = [t[name]['graph_median_us'] for name in ['single', 'auto', 'sdpa_auto', 'sdpa_flash']]
            out.append(f'| {row["shape"][3]} | ' + ' | '.join(f'{v:.2f}' for v in values) + f' | {values[2]/values[1]:.3f}× |')
    maximum = max(m['max_abs'] for row in rows for m in row['measurements'].values())
    out += ['', 'single 与 auto 在 T≤256 时运行相同 CUDA 路径；表中仍可能存在差异，反映独立采样、时钟和顺序噪声。'
            '不应把同一内核的这些差异解读为策略优化。', '',
            '## 正确性与数值', '',
            f'独立 FP64 einsum/softmax 参考；正式性能 shape 的所有方法最大绝对误差为 {maximum:.8f}。'
            '普通 FP16 对照容差 atol=rtol=0.002，普通 FP32 为 0.00002；极大 logits 的 FP32 稳定性检查单独使用 0.002。', '',
            'GPU 检查覆盖 FP16/FP32、T=1 与分块尾部、GQA/MQA/普通多头、D=64/128/256、多 batch、'
            'uniform/大 logits、外层非连续 stride、非默认 CUDA stream、自定义 scale、非法 shape/dtype/梯度/策略；'
            '还检查行归约、稳定 Softmax、无 affine 权重的 RMSNorm 前置练习。', '',
            '模型适配检查确认自定义 decode 被调用，显式 mask 与 causal prefill 保留原 SDPA 行为，且注册相同 mask formatter。'
            '有限样本通过不构成任意输入的数值等价证明；没有反向传播或随机采样分布检查。', '',
            '## CUDA 时间线与瓶颈证据', '',
            'PyTorch/CUPTI 成功保存六份 Chrome trace。每条路径执行 20 次。以下取 T=4097、B=1、Hq=14、Hkv=2、D=64 的首个对应 kernel 启动信息；'
            '寄存器、shared memory 与 grid 是真实启动元数据，occupancy estimate 是静态估算，不是硬件计数器。', '',
            '| 路径 | kernel | grid | block | registers/thread | shared bytes |',
            '| --- | --- | --- | --- | ---: | ---: |']
    launch_summary = []
    for method in ['single', 'split128', 'sdpa_auto']:
        trace = read(f'timeline_{method}_4097.json')
        events = [e for e in trace['traceEvents'] if e.get('cat') == 'kernel']
        by_name = {}
        for event in events:
            by_name.setdefault(event['name'], []).append(event)
        for index, (name, group) in enumerate(by_name.items()):
            event = group[0]
            a = event['args']
            out.append(f'| {method} | 第 {index+1} 类（共 {len(group)} 次） | {a.get("grid")} | {a.get("block")} | '
                       f'{a.get("registers per thread")} | {a.get("shared memory")} |')
            launch_summary.append({'method': method, 'kernel': name, 'calls': len(group),
                'grid': a.get('grid'), 'block': a.get('block'), 'registers_per_thread': a.get('registers per thread'),
                'shared_bytes': a.get('shared memory'), 'estimated_occupancy_percent': a.get('est. achieved occupancy %'),
                'instrumented_median_kernel_us': statistics.median(e['dur'] for e in group)})
    (RESULTS / 'launch_summary.json').write_text(json.dumps(launch_summary, indent=2), encoding='utf-8')
    out += ['', '自有 single 只有 14 个 CTA，而设备有 24 个 SM，无法同时覆盖全部 SM；T=4097 时每块循环长、shared 占用随 T 增长。'
            'split128 将主内核 grid 扩为 14×33=462 个 CTA，shared 从 17428 降至 1552 bytes，但增加合并内核、scratch 和调度。'
            '这与相对 single 的长上下文改善一致；不代表所有 shape 均更快。', '',
            '时间线还确认 SDPA 的短输入为成熟 Flash kernel、长输入使用 split-KV 与合并 kernel。'
            '本实现逐 query head 重读 KV、没有显式跨 head 共享、未使用 Tensor Core，且四个 warp 逐 token 循环；这些是与成熟实现存在差距的设计因素。'
            '由于没有 DRAM/L2 计数器，尚不能量化各因素的贡献，不能把推断写成已经证明的带宽瓶颈。', '',
            'results 中 logical_kv_GBs 仅为唯一 K/V 字节数÷延迟；不包含 GQA 重读、scratch、缓存层级和实际事务数，不能作为实测显存带宽或带宽利用率。', '',
            '## NVIDIA 工具限制', '',
            'Compute Sanitizer memcheck/racecheck/synccheck 均退出 99，日志显示 `Failed to initialize WDDM debugger interface` 和 `Device not supported`。'
            '目标程序自身运行并通过数值对照，工具初始化失败不能算检查通过，racecheck 的工具错误也不能直接当作已检测到 CUDA shared-memory 竞争。', '',
            'Nsight Compute 两条路径均退出 1，报 `ERR_NVGPUCTRPERM`。未改 Windows 调试接口、注册表、驱动权限或重启系统。'
            '原始命令、退出码和日志见 profile_tools.json 与对应 .log。后续若具备宿主机权限，应重跑这些检查再补充结论。'
            '官方说明：[性能计数器权限错误](https://developer.nvidia.com/ERR_NVGPUCTRPERM)。', '',
            '## 真实模型接入', '',
            '共享项目一已验证来源的 Qwen2.5-0.5B-Instruct，FP16、24 层、14 query heads、2 KV heads、D=64，单请求贪心。'
            '四条自然提示词分别与原框架 generate 对照，包含 EOS 停止；三条方法共 12 次对照通过。', '',
            '性能使用文本/代码×128/1024 输入 token×16/64 输出 token，共八配置，三个方法各三次重复，方法顺序按轮打乱。'
            '上下文由固定提示词重复构造，性能禁用 EOS，不代表自然任务质量。每个 shape/方法先完成同样输出预算的预热。', '',
            '计时从模型已加载、输入已在 GPU 后开始，分别记录首轮 forward+argmax（prefill）、后续 decode 和总耗时。'
            '包含 Python、缓存更新、非 Attention 层与模型适配；不包含 tokenizer、网络、排队或模型加载。', '',
            '| 配置 | SDPA 总 ms | single 总 ms | auto 总 ms | auto 总速度比 | SDPA decode ms/token | auto decode ms/token |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    model_ratios = []
    for case in model['cases']:
        selected = [r for r in modelrows if r['case'] == case['name']]
        totals = {method: statistics.median(r['total_ms'] for r in selected if r['method'] == method)
                  for method in ['sdpa', 'single', 'auto']}
        decode = {method: statistics.median(r['decode_step_ms'] for r in selected if r['method'] == method)
                  for method in ['sdpa', 'auto']}
        ratio = totals['sdpa'] / totals['auto']
        model_ratios.append(ratio)
        out.append(f'| {case["name"]} | {totals["sdpa"]:.2f} | {totals["single"]:.2f} | {totals["auto"]:.2f} | '
                   f'{ratio:.3f}× | {decode["sdpa"]:.2f} | {decode["auto"]:.2f} |')
    out += ['', f'auto 相对 SDPA 的八配置总耗时几何平均速度比 {geomean(model_ratios):.3f}×，'
            f'范围 {min(model_ratios):.3f}–{max(model_ratios):.3f}×；约 1% 的总体差异不足以在当前重复次数和噪声下宣称稳定收益。'
            '算子 Graph 调参不能保证 eager 模型最优；不得将相对 single 的算子倍数套到整模。', '',
            f'所有 {len(modelrows)} 次性能回放的 token ID 一致；每次自定义方法有 `24×(输出 token 数−1)` 次 custom_decode，'
            'prefill 的 24 层回退 SDPA，因此已经验证实际接入而非只有独立算子跑分。', '',
            f'模型实验最大 PyTorch 活跃张量峰值 {max(r["peak_allocated_MiB"] for r in modelrows):.1f} MiB；'
            '不包含桌面和其他进程，也不等于驱动总占用。缓存长度应为输入长度+输出长度−1，最后生成的 token 尚未送入下一轮 forward。', '',
            '## 原始结果与复现', '',
            '- `correctness.json`：12 项测试与 234 组数值误差。',
            '- `tune_evaluation.json` / `policy.json`：独立调参、候选与冻结规则。',
            '- `test_evaluation.json`：96×9 对照、所有 Graph/eager 样本、误差、环境与源码 SHA-256。',
            '- `model_evaluation.json`：任务原始 ID、逐轮生成 ID、计时、缓存、显存与路径计数。',
            '- `timeline_*.json` / `profiling.json` / `launch_summary.json`：CUDA 时间线和启动资源证据。',
            '- `profile_tools.json` / `.log`：工具失败的命令、原因和退出码。',
            '- `delivery_checks.json` / `cleanup.json`：交付一致性检查与最终进程清理。', '',
            '执行 `report.py` 只读原始测量、重建 Markdown 和 launch_summary，不改变任何原始测量值。'
            '入口与环境重建见 README.md 和 环境与复现.md；理解机制见 架构与实现.md。', '',
            '## 未验证与下一轮研究', '',
            '没有随机采样、训练、分页/量化 KV、多 GPU、生产并发或其他显卡验证。未来可以在独立调参集研究跨 GQA query head 共享 KV、'
            '更好的 warp 分工或 KV tile、按 batch/head 数选择 split 和可复用 workspace，并在工具权限具备后采集硬件计数器。'
            '这些是后续方向，不计为当前已经完成的优化。', '']
    (ROOT / '实验报告.md').write_text('\n'.join(out), encoding='utf-8')
    print('Generated 实验报告.md from raw evidence')


if __name__ == '__main__':
    main()

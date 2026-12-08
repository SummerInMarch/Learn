"""Build the v2 performance report from all cases, including fallback/regressions."""
import json,math,random,statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/v2'
def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def gm(x):return statistics.geometric_mean(x)

def main():
 test=read('test.json');correct=read('correctness.json');model=read('model.json')
 assert test['complete'] and model['complete'] and correct['passed']
 rows=test['records'];data=model['records'];rng=random.Random(20261204)
 robust=0
 for row in rows:
  a=row['measurements']['auto_v2']['graph_us'];b=row['measurements']['sdpa_auto']['graph_us']
  paired=[y/x for x,y in zip(a,b)]
  boot=sorted(statistics.median(rng.choices(paired,k=len(paired))) for _ in range(1000))
  row['paired_median_ratio_bootstrap_95']=[boot[24],boot[974]]
  robust+=boot[24]>1
 # Derived uncertainty summary stays separate from immutable raw samples.
 (OUT/'paired_summary.json').write_text(json.dumps([
  {'shape':r['shape'],'bootstrap_95':r['paired_median_ratio_bootstrap_95']} for r in rows],indent=2),encoding='utf-8')
 speed=lambda other,metric='graph_median_us':gm([r['measurements'][other][metric]/r['measurements']['auto_v2'][metric] for r in rows])
 wins=sum(r['measurements']['sdpa_auto']['graph_median_us']>r['measurements']['auto_v2']['graph_median_us'] for r in rows)
 lines=['# 项目三性能优化报告（2026-12-04）','','## 结论', '',
  f'参考 GitHub 公开设计后，新增 CUDA 向量内核、Triton SIMT、GQA Tensor Core、独立 shape 选择，以及项目一的整模型 CUDA Graph 路径。'
  f'新独立测试 72 shape，auto v2 相对同批旧 auto 的算子 Graph 几何平均速度比 **{speed("auto_v1"):.3f}×**，'
  f'相对 SDPA auto 为 **{speed("sdpa_auto"):.3f}×**，相对强制 Flash 为 **{speed("sdpa_flash"):.3f}×**；'
  f'{wins}/72 个 shape 的中位数较 SDPA 更快。没有 T=1 特例。', '',
  f'普通 eager 调用相对 SDPA 的速度比只有 **{speed("sdpa_auto","eager_median_us"):.3f}×**。'
  'Triton 调度、Python 验证与分配开销仍明显，因此算子设备收益必须结合整模型图执行，不能把 Graph 数字直接当作普通调用速度。', '',
  f'{correct["tests"]} 项 GPU 测试通过，包含首版回归、新 CUDA/Triton、未对齐指针、逻辑长度更新、NaN 尾部屏蔽与重放复用。'
  f'正式算子对照为 72×8={72*8} 个方法/shape，全部符合独立 FP64 参考容差。'
  f'完整模型 {len(data)} 次回放与 {len(model["framework_checks"])} 个框架对照通过逐 ID 检查；'
  '图路径的低分差回退及其成本计入总耗时，不能只选无回退样本。', '',
  '## 来源与范围', '',
  '查阅 FlashInfer、FlashAttention、nano-vLLM 和 llama.cpp 的固定 commit、文件与许可证，见 [GitHub调研与优化方案](GitHub调研与优化方案.md)。'
  '本轮独立实现受控范围，不将已有向量化、Tensor Core 或 CUDA Graph 说成原创。项目一仍保留原连续批处理 Engine；'
  '新增 graph_runner 是单活动请求延迟路径，尚未替代批处理服务，不把本报告吞吐含义扩大到服务或成熟引擎。', '',
  '首版代码、原始结果与文档在 history/v1 保留。新旧速度必须在本轮相同 shape 对照；'
  '首版 96 shape 与本轮 72 shape 不同，不能直接对两份整体速度比作前后相除。', '',
  '## 设备与实验设计', '',
  f'{test["environment"]["gpu"]}，8GB 专用显存，PyTorch {test["environment"]["torch"]}，'
  f'CUDA runtime {test["environment"]["cuda_runtime"]}，WSL2 Ubuntu 24.04。所有算子性能实验为 FP16，累加/softmax/合并为 FP32。', '',
  '调参：B=1/4，四种 head 配置，T=192/768/3072，共24 shape；只在此选择后端。'
  '正式保留测试：B=1/2/4，(Hq,Hkv,D)=(14,2,64)/(16,4,128)/(16,2,256)/(8,8,64)，'
  'T=63/255/513/1536/4095/8191，共72 shape。按 D、GQA/MHA、T≤256/更长分桶，规则见 results/v2/policy.json。', '',
  f'每方法预热10次，Graph捕获16次调用；每样本 replay {test["iterations"]} 次，'
  f'共 {test["rounds"]} 轮。每轮随机打乱全部方法的顺序，用CUDA Event计时。'
  '前五轮另外测30次普通 eager 调用并同步，以中位数汇总。编译、捕获、输入构造和数学参考在算子计时之外。', '',
  f'对每个 shape 的九轮配对速度比作1000次中位数 bootstrap，{robust}/72 个下界大于1。'
  '这是在本次样本和配对假设下的描述区间，不能消除桌面负载、DVFS、温度、相关噪声，也不代表跨设备或生产流量的总体置信承诺。', '',
  '## 所有方法的算子对照', '',
  '表中速度比为 SDPA auto 延迟/当前方法延迟，先取每 shape 中位数，再等权取几何平均。>1 才更快。', '',
  '| 方法 | Graph 速度比 | eager 速度比 |', '| --- | ---: | ---: |']
 for name in rows[0]['measurements']:
  graph=gm(r['measurements']['sdpa_auto']['graph_median_us']/r['measurements'][name]['graph_median_us'] for r in rows)
  eager=gm(r['measurements']['sdpa_auto']['eager_median_us']/r['measurements'][name]['eager_median_us'] for r in rows)
  lines.append(f'| {name} | {graph:.3f}× | {eager:.3f}× |')
 lines+=['','## 不同 head 配置的 auto v2 结果','','| 配置 | shape 数 | Graph 相对 SDPA | 更快 shape |',
         '| --- | ---: | ---: | ---: |']
 for key in ['64:gqa','128:gqa','256:gqa','64:mha']:
  group=[r for r in rows if r['bucket'].startswith(key)]
  ratios=[r['measurements']['sdpa_auto']['graph_median_us']/r['measurements']['auto_v2']['graph_median_us'] for r in group]
  lines.append(f'| {key} | {len(group)} | {gm(ratios):.3f}× | {sum(x>1 for x in ratios)} |')
 lines+=['','## Qwen 形状的具体延迟','','B=1、Hq=14、Hkv=2、D=64。单位µs，Graph中位数。', '',
         '| T | 旧 auto | 新 auto | SDPA auto | 新 auto 速度比 |','| ---: | ---: | ---: | ---: | ---: |']
 for r in rows:
  if r['shape'][:3]==[1,14,2]:
   m=r['measurements'];a=m['auto_v2']['graph_median_us'];b=m['sdpa_auto']['graph_median_us']
   lines.append(f'| {r["shape"][3]} | {m["auto_v1"]["graph_median_us"]:.2f} | {a:.2f} | {b:.2f} | {b/a:.3f}× |')
 lines+=['','## 机制与限制','','CUDA向量版本用八lane处理一个token、16-byte读取和在线softmax提高并行度；'
         '部分shape仍退化，保留独立数据。Triton SIMT将tile张量化，GQA Tensor Core将同一KV head的query heads打包为矩阵行，'
         'K/V在多行间重用。分块状态保持FP32，尾块和未使用的固定KV位置被屏蔽。', '',
         'Tensor Core概率在第二次乘法前转换为FP16，是与CUDA FP32加权和不同的数值路径，不能声称逐位相同。'
         '数值测试包含GQA组不是16整数倍的尾行、D=256、MQA、多batch、外层stride、未对齐存储与有效长度变化。', '',
         '真实CUDA时间线在B=1/Hq=14/Hkv=2/D=64/T=1536时记录：旧auto主内核grid为14×12，56寄存器/线程、1552bytes shared；'
         '新Tensor主内核为2×12，70寄存器/线程、20480bytes shared，合并内核为14个CTA。SDPA split-KV主内核为1×6×2，'
         '255寄存器/线程、73728bytes shared。新路径在每个KV head内重用query组，并改变计算tile和资源取舍。'
         '这些是启动元数据，不是实测occupancy或DRAM计数器；八份完整trace保存在results/v2。', '',
         '## 完整模型：包含回退的结果','','Qwen2.5-0.5B-Instruct、FP16、单请求；'
         '文本/代码×96/512/1536输入token×32/96固定输出，共12配置，五方法各五轮随机交错。'
         '长上下文由提示词重复形成，不代表真实业务质量。所有方法同权重、同输入和同输出预算；EOS另作自然提示词检查。', '',
         'Graph路径包含真实SDPA prefill、动态KV复制到固定KV、GPU位置更新、decode、top-2低分差保护及必要的原SDPA整体回退。'
         '没有提前向客户端流式发出候选token；回退在返回完整结果前发生。阈值固定0.125，不是任意输入误差上界。', '',
         '| 配置 | eager SDPA ms | graph SDPA ms | graph CUDA ms | graph Tensor ms | Tensor 总速度比 | Tensor 回退 |',
         '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
 modelratios=[];kernelincrement=[]
 for case in model['cases']:
  group=[r for r in data if r['case']==case['name']]
  med={name:statistics.median(r['total_ms'] for r in group if r['method']==name) for name in ['eager_sdpa','eager_tensor','graph_sdpa','graph_cuda','graph_tensor']}
  speedratio=med['eager_sdpa']/med['graph_tensor'];modelratios.append(speedratio)
  kernelincrement.append(med['graph_sdpa']/med['graph_tensor'])
  fallback=sum(r.get('near_tie_fallback',False) for r in group if r['method']=='graph_tensor')
  lines.append(f'| {case["name"]} | {med["eager_sdpa"]:.2f} | {med["graph_sdpa"]:.2f} | {med["graph_cuda"]:.2f} | '
               f'{med["graph_tensor"]:.2f} | {speedratio:.3f}× | {fallback}/5 |')
 lines+=['',f'包含全部配置与回退：graph Tensor 相对 eager SDPA 的总耗时几何平均速度比 **{gm(modelratios):.3f}×**，'
         f'范围 {min(modelratios):.3f}–{max(modelratios):.3f}×；相对同样启用图与保护的 graph SDPA 为 **{gm(kernelincrement):.3f}×**。'
         '后者才更接近优化内核在图后端之上的增量，不能将全部整模收益归给Attention。', '',
         f'graph Tensor 正式回放共 {sum(r["method"]=="graph_tensor" for r in data)} 次，'
         f'其中 {sum(r.get("near_tie_fallback",False) for r in data if r["method"]=="graph_tensor")} 次触发整体回退。'
         '回退配置可能比直接生成慢，是保护机制的成本，不能删除。', '',
         '不同图后端的浮点路径和回退触发次数也可能不同，因此相对graph SDPA的增量同时包含内核执行与数值保护行为，不能全部归为纯内核收益。', '',
         '编译/捕获为可复用初始化资产，本次三种图的捕获耗时(ms)：`'+json.dumps(model['capture_ms'])+'`。'
         '请求计时排除权重加载、tokenizer和图初始化；包含请求自己的prefill和固定KV拷贝。因此不宣传冷启动或端到端网络服务加速。', '',
         '## 可用于求职的表述','','可以描述：针对RTX4060 Laptop上的小batch GQA decode，参考成熟实现并独立完成'
         '向量化、Triton SIMT/Tensor Core与shape dispatch；在72组独立shape上对照SDPA/Flash，解释eager调度、整模图执行和数值保护的收益及退化。'
         '具体倍率必须带上本报告的设备、shape集合、FP16与计时方式；不能说所有shape更快、不能说超过完整vLLM/FlashInfer引擎。', '',
         '实现主要由AI协作完成，用户独立解释、修改与验证能力尚待模块学习确认；不把生成代码直接表述为已经熟练掌握的个人贡献。', '',
         '## 原始证据与未验证项','','results/v2包含tune.json、policy.json、test.json、correctness.json、model.json、'
         '配对区间、源码快照与CUDA时间线。算子测量后仅更新了默认路由与显式v1别名，CUDA/Triton计算源码保持测量版本；'
         '测量时的attention.py与evaluate_v2.py保留在source_snapshot，以哈希核验归因。', '',
         '模型计算路径与测量版本一致；测量后仅将自然EOS回退时的每token分母修正为最终返回长度，固定输出实验行为不变。测量时的graph_runner.py也已留存校验。', '',
         '未采集有效Nsight硬件计数器，Sanitizer仍受WDDM调试接口限制。没有训练、分页/量化KV、多GPU、生产并发或其他显卡验证。'
         '不以逻辑KV字节/延迟冒充实际DRAM带宽，不声称获得所有输入的数值等价证明。']
 (ROOT/'性能优化报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('Generated 性能优化报告.md')

if __name__=='__main__':main()

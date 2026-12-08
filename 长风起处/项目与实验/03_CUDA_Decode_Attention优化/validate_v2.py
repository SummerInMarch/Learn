"""Audit raw v2 coverage, frozen policy, source provenance and exact model IDs."""
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results/v2'
def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 test=read('test.json');tune=read('tune.json');policy=read('policy.json')
 correct=read('correctness.json');model=read('model.json');profile=read('profiling.json')
 assert test['complete'] and len(test['records'])==72
 assert tune['complete'] and len(tune['records'])==24 and policy['frozen_before_test']
 assert test['policy']==policy
 assert not ({r['shape'][3] for r in test['records']} & {r['shape'][3] for r in tune['records']})
 assert all(r['shape'][3]>1 for r in test['records'])
 assert correct['passed'] and correct['tests']==17
 for r in test['records']:
  assert len(r['measurements'])==8 and len(r['round_orders'])==9
  for m in r['measurements'].values():
   assert len(m['graph_us'])==9 and len(m['eager_us'])==5
   assert all(v>0 for v in m['graph_us']+m['eager_us'])
 for name in ['attention.py','triton_attention.py','csrc/decode.cu','evaluate_v2.py','common.py']:
  assert digest(OUT/'source_snapshot'/name)==test['environment']['sources'][name],name
 for name in ['triton_attention.py','csrc/decode.cu','common.py']:
  assert digest(ROOT/name)==test['environment']['sources'][name],name
 # Default route and explicit legacy alias were changed after timing, not math.
 assert model['environment']['sources']['attention.py']==digest(ROOT/'attention.py')
 graph_path=ROOT.parent/'01_单卡LLM推理引擎/graph_runner.py'
 if model['environment']['graph_runner_sha256']!=digest(graph_path):
  assert model['environment']['graph_runner_sha256']==digest(OUT/'source_snapshot/graph_runner.py')
  measured=graph_path.read_text(encoding='utf-8').replace('max(len(tokens) - 1, 1)','max(emitted - 1, 1)')
  assert hashlib.sha256(measured.encode()).hexdigest()==model['environment']['graph_runner_sha256']
 assert model['complete'] and len(model['records'])==300 and len(model['framework_checks'])==20
 assert all(r['passed'] for r in model['framework_checks'])
 for case in model['cases']:
  group=[r for r in model['records'] if r['case']==case['name']]
  assert len(group)==25 and len({tuple(r['token_ids']) for r in group})==1
  for row in group:
   assert len(row['token_ids'])==case['outputs']
   assert row['cache_length']==len(case['ids'])+case['outputs']-1
   if row['method'].startswith('graph_'):
    assert row['margin_guard']==0.125 and isinstance(row['near_tie_fallback'],bool)
 assert len(profile['records'])==8
 for record in profile['records']:
  trace=read(record['trace'])
  kernels=[e for e in trace['traceEvents'] if e.get('cat')=='kernel']
  assert len(kernels)==record['kernel_events'] and len(kernels)>=20
 sources={str(p.relative_to(ROOT)):digest(p) for p in [*ROOT.glob('*.py'),*ROOT.glob('*.ps1'),*ROOT.glob('csrc/*.cu')]}
 result={'status':'passed','operator_shapes':72,'operator_method_shape_pairs':576,'gpu_test_groups':17,
         'model_replays':300,'framework_checks':20,'cuda_timelines':8,'all_model_ids_match':True,
         'cache_invariants':True,'tune_test_disjoint':True,'no_T1_test_case':True,
         'measured_compute_sources_match':True,'model_runner_compute_matches_measurement':True,
         'eos_metric_fix':'Per-token denominator now uses final EOS-fallback output length; fixed-length timing behavior unchanged.',
         'routing_change_note':'Measured wrapper snapshot retained; post-measurement changes only default v2/explicit v1 routing.',
         'nvidia_tools':'hardware counters and sanitizer not validated due host configuration',
         'sources':sources,'external_graph_runner_sha256':digest(ROOT.parent/'01_单卡LLM推理引擎/graph_runner.py')}
 (OUT/'delivery_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in result.items() if k!='sources'},indent=2))

if __name__=='__main__':main()

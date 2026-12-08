"""Audit measured source identity, coverage, output IDs and cache invariants."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def read(name):
    return json.loads((RESULTS / name).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources(artifact, files):
    hashes = artifact['environment']['sources']
    for name in files:
        if digest(ROOT / name) != hashes[name]:
            raise AssertionError('Measured source changed: ' + name)


def main():
    correct, tune, test, model, profile = [read(name) for name in [
        'correctness.json', 'tune_evaluation.json', 'test_evaluation.json',
        'model_evaluation.json', 'profiling.json']]
    assert correct['passed'] and correct['tests'] == 12 and len(correct['comparisons']) == 234
    assert tune['complete'] and len(tune['records']) == 12
    assert test['complete'] and len(test['records']) == 96
    assert all(len(row['measurements']) == 9 and all(m['status'] == 'passed' for m in row['measurements'].values())
               for row in test['records'])
    for row in test['records']:
        assert all(len(m['graph_us']) == 5 and len(m['eager_wall_us']) == 3
                   and all(t > 0 for t in m['graph_us'] + m['eager_wall_us']) for m in row['measurements'].values())
    assert not ({r['shape'][3] for r in tune['records']} & {r['shape'][3] for r in test['records']})
    policy = read('policy.json')
    assert policy['frozen_before_test'] and policy['selected']['threshold'] == 256 and policy['selected']['chunk'] == 128
    source = (ROOT / 'attention.py').read_text(encoding='utf-8')
    assert 'return 0 if length <= 256 else 128' in source
    check_sources(correct, ['attention.py', 'csrc/decode.cu', 'test_attention.py', 'model_adapter.py'])
    check_sources(test, ['attention.py', 'csrc/decode.cu', 'evaluate.py', 'common.py'])
    check_sources(model, ['attention.py', 'csrc/decode.cu', 'model_adapter.py', 'model_evaluate.py', 'common.py'])
    check_sources(profile, ['attention.py', 'csrc/decode.cu', 'profile_attention.py'])
    check_sources(tune, ['csrc/decode.cu', 'evaluate.py', 'common.py'])
    assert model['complete'] and len(model['records']) == 72 and len(model['framework_checks']) == 12
    assert all(row['passed'] for row in model['framework_checks'])
    for case in model['cases']:
        group = [row for row in model['records'] if row['case'] == case['name']]
        assert len(group) == 9 and {row['method'] for row in group} == {'auto', 'single', 'sdpa'}
        assert len({tuple(row['token_ids']) for row in group}) == 1
        for row in group:
            assert len(row['token_ids']) == case['max_new_tokens']
            assert row['cache_length'] == len(case['input_ids']) + case['max_new_tokens'] - 1
            if row['method'] != 'sdpa':
                assert row['counts']['custom_decode'] == 24 * (case['max_new_tokens'] - 1)
                assert row['counts']['prefill'] == 24
    assert len(profile['records']) == 6
    for row in profile['records']:
        trace = read(row['trace'])
        events = [e for e in trace['traceEvents'] if e.get('cat') == 'kernel']
        assert len(events) == (20 if row['length'] == 128 or row['method'] == 'single' else 40)
    tools = read('profile_tools.json')
    assert len(tools['records']) == 5
    for record in tools['records']:
        text = (RESULTS / record['log']).read_text(encoding='utf-8')
        expected = 'WDDM debugger interface' if record['name'].startswith('sanitizer') else 'ERR_NVGPUCTRPERM'
        assert record['returncode'] != 0 and expected in text
    # Snapshot final sources; tuning preceded only the intentional policy edit.
    snapshot = RESULTS / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    hashes = {}
    for path in [*ROOT.glob('*.py'), *ROOT.glob('*.ps1'), *ROOT.glob('csrc/*.cu')]:
        name = path.relative_to(ROOT)
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, snapshot / name)
        hashes[str(name)] = digest(path)
    original_tuning = source.replace(
        '"""Frozen from 12 tuning shapes; see results/policy.json, never test-selected."""',
        '"""Frozen shape rule; single block avoids a second launch on short inputs."""').replace(
        'return 0 if length <= 256 else 128', 'return 0 if length <= 512 else 256')
    assert hashlib.sha256(original_tuning.encode()).hexdigest() == tune['environment']['sources']['attention.py']
    (snapshot / 'tune_attention.py').write_text(original_tuning, encoding='utf-8')
    result = {'status': 'passed', 'gpu_test_groups': correct['tests'], 'numerical_comparisons': 234,
              'test_shapes': 96, 'operator_method_shape_pairs': 864, 'model_replays': 72,
              'framework_checks': 12, 'cuda_timelines': 6, 'measured_core_sources_match': True,
              'tune_test_lengths_disjoint': True, 'policy_frozen': True,
              'model_token_ids_consistent': True, 'cache_invariants': True,
              'real_custom_decode_calls': True, 'sources': hashes,
              'tune_source_note': 'Exact hash-verified tuning version recovered by reverting only policy/docstring; fixed methods do not use auto.',
              'nvidia_tool_checks': 'blocked_by_host_configuration_not_passed'}
    (RESULTS / 'delivery_checks.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'sources'}, indent=2))


if __name__ == '__main__':
    # Current entry validates v2; the original validator is archived in history/v1.
    from validate_v2 import main as validate_current
    validate_current()

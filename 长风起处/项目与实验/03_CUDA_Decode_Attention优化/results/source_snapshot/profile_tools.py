"""Run real NVIDIA tools; preserve failures without pretending counters exist."""
import subprocess
import sys
import os
import signal
from pathlib import Path

from common import RESULTS, ROOT, save_json


def run(name, command, timeout=180):
    print('Running', name, flush=True)
    try:
        child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            output, _ = child.communicate(timeout=timeout)
            code = child.returncode
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                output, _ = child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                output, _ = child.communicate()
            output += '\nTIMEOUT: owned process group terminated\n'
            code = -1
    except OSError as exc:
        output, code = str(exc), -2
    (RESULTS / (name + '.log')).write_text(output, encoding='utf-8')
    print(name, 'exit', code, output[-1000:], flush=True)
    return {'name': name, 'command': command, 'returncode': code, 'log': name + '.log'}


def main():
    RESULTS.mkdir(exist_ok=True)
    records = []
    sanitizer = Path.home() / 'cuda-12.6/compute-sanitizer/compute-sanitizer'
    if not sanitizer.exists():
        sanitizer = next((Path.home() / 'cuda-12.6').rglob('compute-sanitizer'), None)
    ncu = next(path for path in (Path.home() / 'p3-profilers').rglob('ncu') if path.is_file())
    for tool in ['memcheck', 'racecheck', 'synccheck']:
        records.append(run('sanitizer_' + tool, [str(sanitizer), '--tool', tool,
            '--error-exitcode', '99', sys.executable, 'profile_attention.py', '--target', 'sanitize']))
    for strategy in ['single', 'split128']:
        records.append(run('nsight_' + strategy, [str(ncu), '--target-processes', 'all',
            '--kernel-name', 'regex:attention_partial', '--launch-count', '1',
            '--section', 'LaunchStats', '--section', 'Occupancy', '--section', 'SpeedOfLight',
            '--section', 'MemoryWorkloadAnalysis', '--csv',
            sys.executable, 'profile_attention.py', '--target', strategy]))
    save_json('profile_tools.json', {'records': records})


if __name__ == '__main__':
    main()

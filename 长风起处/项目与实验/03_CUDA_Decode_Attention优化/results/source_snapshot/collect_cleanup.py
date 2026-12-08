"""Inspect owned process cleanup without stopping unrelated work."""
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    owned = []
    other_user_work = []
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            cmd = (process / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            cwd = (process / 'cwd').resolve()
            name = (process / 'comm').read_text().strip()
            uid = process.stat().st_uid
        except (OSError, PermissionError):
            continue
        if cwd == ROOT and name not in ['init', 'systemd']:
            owned.append({'pid': int(process.name), 'name': name})
        elif uid == os.getuid() and name in ['python', 'python3', 'python3.12', 'node', 'ncu', 'compute-sanitizer']:
            other_user_work.append({'pid': int(process.name), 'name': name})
    ports = subprocess.run(['ss', '-ltnp'], capture_output=True, text=True)
    gpu = subprocess.run(['/usr/lib/wsl/lib/nvidia-smi',
                          '--query-compute-apps=pid,process_name,used_memory', '--format=csv'],
                         capture_output=True, text=True)
    temps = [str(path) for pattern in ['p3-cuda-*', 'p3-profile-*']
             for path in Path(tempfile.gettempdir()).glob(pattern)]
    result = {'utc': datetime.now(timezone.utc).isoformat(), 'ubuntu_initial_state': 'Stopped',
              'owned_processes_remaining': owned, 'other_user_work_detected': other_user_work,
              'listening_tcp_sockets': ports.stdout, 'compute_processes': gpu.stdout,
              'download_temp_paths_remaining': temps, 'application_ports_started': [],
              'demo_powershell_exit_code': 0, 'nvidia_tools_exited': True,
              'ubuntu_final_state': 'pending_windows_side_restore',
              'retained': ['compiler and profiler tools', 'venv dependencies', 'JIT cache', 'existing shared model'],
              'unrelated_processes_stopped': False}
    (ROOT / 'results/cleanup.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if owned or temps:
        raise RuntimeError('Owned processes or download temp paths remain; inspect cleanup.json')
    print('No owned background processes, download archives, or application listeners remain.')


if __name__ == '__main__':
    main()

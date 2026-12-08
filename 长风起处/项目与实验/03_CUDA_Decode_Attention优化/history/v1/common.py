"""Evidence, timing and environment helpers shared by the experiments."""
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
STRATEGIES = ['single', 'split128', 'split256', 'split512', 'split1024', 'auto']


def save_json(name, value):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def source_hashes():
    files = sorted([*ROOT.glob('*.py'), *ROOT.glob('*.ps1'), *ROOT.glob('csrc/*.cu')])
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def environment():
    props = torch.cuda.get_device_properties(0)
    return {
        'utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
        'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
        'gpu': props.name, 'total_memory_bytes': props.total_memory,
        'sm_count': props.multi_processor_count, 'capability': list(torch.cuda.get_device_capability()),
        'nvidia_smi': subprocess.run(['/usr/lib/wsl/lib/nvidia-smi',
            '--query-gpu=name,driver_version,memory.used,temperature.gpu,clocks.sm,power.draw',
            '--format=csv'], capture_output=True, text=True).stdout,
        'sources': source_hashes(),
    }


def errors(actual, expected):
    delta = (actual.double() - expected.double()).abs()
    return {'max_abs': delta.max().item(),
            'relative_l2': (delta.norm() / expected.double().norm().clamp_min(1e-12)).item()}


def graph_samples(fn, repeats=5, iterations=100):
    """Device execution under repeated CUDA graph replay; excludes Python dispatch.

    Capture one operator call, replay in a loop. Events still include any GPU idle
    gaps if the host cannot submit replays fast enough; report eager wall time too.
    """
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # A chain of calls amortizes graph replay submission, with hot input buffers.
    with torch.cuda.graph(graph):
        for _ in range(16):
            output = fn()
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (iterations * 16))
    del graph, output
    return samples


def wall_samples(fn, repeats=3, iterations=50):
    """Steady eager operator loop, including allocation/dispatch and final sync."""
    samples = []
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / iterations)
    return samples

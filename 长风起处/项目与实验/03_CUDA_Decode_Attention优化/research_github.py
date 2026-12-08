"""Pin and save selected upstream sources for reading; never execute downloads."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'local-llm-study/1.0'})
    return urllib.request.urlopen(req, timeout=60).read()


def main():
    sources = {
        'flashinfer-ai/flashinfer': ('main', ['LICENSE', 'include/flashinfer/attention/decode.cuh']),
        'Dao-AILab/flash-attention': ('main', ['LICENSE', 'csrc/flash_attn/src/flash_fwd_launch_template.h']),
        'GeeeekExplorer/nano-vllm': ('main', ['LICENSE', 'nanovllm/engine/model_runner.py']),
        'ggml-org/llama.cpp': ('master', ['LICENSE', 'docs/speculative.md', 'common/speculative.cpp']),
    }
    output = ROOT / 'references'
    output.mkdir(exist_ok=True)
    records = []
    for repo, (branch, files) in sources.items():
        commit = json.loads(fetch(f'https://api.github.com/repos/{repo}/commits/{branch}'))['sha']
        for name in files:
            data = fetch(f'https://raw.githubusercontent.com/{repo}/{commit}/{name}')
            path = output / repo.split('/')[-1] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            records.append({'repo': repo, 'commit': commit, 'path': name,
                            'url': f'https://github.com/{repo}/blob/{commit}/{name}',
                            'sha256': hashlib.sha256(data).hexdigest()})
        print(repo, commit, flush=True)
    (output / 'sources.json').write_text(json.dumps(records, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

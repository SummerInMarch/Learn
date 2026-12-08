"""Fetch verified NVIDIA profiling/sanitizer tools without a system install."""
import gzip
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def main():
    base = 'https://developer.download.nvidia.com/compute/cuda/'
    manifest = json.load(urllib.request.urlopen(base + 'redist/redistrib_12.6.3.json', timeout=60))
    records = []
    with tempfile.TemporaryDirectory(prefix='p3-profile-') as temp:
        item = manifest['cuda_sanitizer_api']['linux-x86_64']
        path = Path(temp) / 'sanitizer.tar.xz'
        print('Download sanitizer', item['size'], flush=True)
        urllib.request.urlretrieve(base + 'redist/' + item['relative_path'], path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError('sanitizer hash mismatch')
        with tarfile.open(path) as archive:
            archive.extractall(Path(temp) / 'sanitizer', filter='data')
        shutil.copytree(next((Path(temp) / 'sanitizer').iterdir()), Path.home() / 'cuda-12.6', dirs_exist_ok=True)
        records.append({'component': 'cuda_sanitizer_api', **item})
        repo = base + 'repos/ubuntu2404/x86_64/'
        packages = gzip.decompress(urllib.request.urlopen(repo + 'Packages.gz', timeout=60).read()).decode()
        package = next(p for p in packages.split('\n\n') if p.startswith('Package: nsight-compute-2024.3.2'))
        fields = dict(line.split(': ', 1) for line in package.splitlines() if ': ' in line)
        print('Download Nsight Compute', fields['Size'], flush=True)
        target = Path(temp) / 'ncu.deb'
        urllib.request.urlretrieve(repo + fields['Filename'], target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != fields['SHA256']:
            raise RuntimeError('Nsight hash mismatch')
        subprocess.run(['dpkg-deb', '-x', str(target), str(Path.home() / 'p3-profilers')], check=True)
        records.append(fields)
    output = Path(__file__).parent / 'results'
    output.mkdir(exist_ok=True)
    (output / 'profiler_setup.json').write_text(json.dumps(records, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

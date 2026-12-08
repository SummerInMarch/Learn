"""Install a minimal, checksum-verified NVIDIA compiler in the user's home."""
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def main():
    root = Path.home() / 'cuda-12.6'
    base = 'https://developer.download.nvidia.com/compute/cuda/redist/'
    manifest_url = base + 'redistrib_12.6.3.json'
    manifest = json.load(urllib.request.urlopen(manifest_url, timeout=60))
    records = []
    with tempfile.TemporaryDirectory(prefix='p3-cuda-') as temp:
        for name in ['cuda_nvcc', 'cuda_cudart', 'cuda_cccl']:
            item = manifest[name]['linux-x86_64']
            target = Path(temp) / (name + '.tar.xz')
            print('Download', name, item['size'], flush=True)
            urllib.request.urlretrieve(base + item['relative_path'], target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != item['sha256']:
                raise RuntimeError('NVIDIA archive checksum mismatch: ' + name)
            with tarfile.open(target) as archive:
                archive.extractall(Path(temp) / name, filter='data')
            source = next((Path(temp) / name).iterdir())
            shutil.copytree(source, root, dirs_exist_ok=True)
            records.append({'component': name, **item})
    subprocess.run([str(root / 'bin/nvcc'), '--version'], check=True)
    subprocess.run([__import__('sys').executable, '-m', 'pip', 'install', 'ninja==1.13.0'], check=True)
    output = Path(__file__).parent / 'results'
    output.mkdir(exist_ok=True)
    (output / 'compiler_setup.json').write_text(json.dumps({
        'manifest': manifest_url, 'cuda_home': str(root), 'components': records,
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

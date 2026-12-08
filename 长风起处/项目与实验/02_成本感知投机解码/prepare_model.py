"""从官方固定 revision 下载目标模型，校验 Git blob / LFS SHA-256。"""
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
REPO = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
FILES = ("config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE", "model.safetensors")


def digest(path, meta):
    h = hashlib.sha256() if "lfs" in meta else hashlib.sha1()
    if "lfs" not in meta:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def publish(partial, path):
    # 文件同步器可能持有不允许重命名的句柄；不干预外部进程。
    for attempt in range(3):
        try:
            partial.replace(path)
            return
        except PermissionError:
            if attempt == 2:
                shutil.copyfile(partial, path)
                try:
                    partial.unlink()
                except PermissionError:
                    print("verified download staging file is still held by an external file synchronizer", flush=True)
                return
            time.sleep(1)


def main():
    dest = ROOT / "models" / REPO.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true", timeout=60) as r:
        metadata = json.load(r)
    assert metadata["sha"] == REVISION
    index = {x["rfilename"]: x for x in metadata["siblings"]}
    records = []
    for name in FILES:
        meta, path = index[name], dest / name
        expected = meta["lfs"]["sha256"] if "lfs" in meta else meta["blobId"]
        partial = path.with_suffix(path.suffix + ".part")
        if not path.exists() and partial.exists() and partial.stat().st_size == meta["size"] and digest(partial, meta) == expected:
            publish(partial, path)
        if not (path.exists() and path.stat().st_size == meta["size"] and digest(path, meta) == expected):
            # 缓存破除参数避免代理返回过期的 CDN 签名；不记录跳转 URL。
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true&t={int(time.time())}"
            print(f"downloading {name} ({meta['size']} bytes)", flush=True)
            if "lfs" in meta:
                # 官方站经系统代理解析，官方 CDN 直连，避免大文件经过慢速代理。
                with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as head:
                    cdn_url = head.url
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                response = opener.open(cdn_url, timeout=120)
            else:
                response = urllib.request.urlopen(url, timeout=120)
            with response as r, partial.open("wb") as f:
                while chunk := r.read(8 * 1024 * 1024):
                    f.write(chunk)
            if partial.stat().st_size != meta["size"] or digest(partial, meta) != expected:
                raise RuntimeError(f"校验失败：{name}")
            publish(partial, path)
        records.append(dict(file=name, size=path.stat().st_size, digest=expected,
                            algorithm="sha256" if "lfs" in meta else "git-blob-sha1"))
        print(f"verified {name}", flush=True)
    (dest / "source_revision.json").write_text(json.dumps(dict(repo=REPO, revision=REVISION, files=records), indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # 网络异常可能含临时签名 URL，仅输出异常类型。
        raise SystemExit(f"下载或校验失败：{type(exc).__name__}") from None

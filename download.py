"""Resumable, hash-checked download for Windows Python 3.12 and the official VACE files."""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
REPO = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
MODEL = ROOT / "models" / REPO.split("/")[1]
WHEEL = "torch-2.9.1+cu128-cp312-cp312-win_amd64.whl"
WHEEL_HASH = "3a01f0b64c10a82d444d9fd06b3e8c567b1158b76b2764b8f51bfd8f535064b0"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, dest, size, sha, workers):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size and digest(dest) == sha:
        print("Verified", dest.name, flush=True)
        return
    partial = dest.with_name(dest.name + ".part")
    # Resume an existing contiguous partial file, then track completed ranges separately.
    state = dest.with_name(dest.name + ".ranges")
    if state.exists() and partial.exists():
        lines = state.read_text().splitlines()
        if lines[0] != sha:
            raise ValueError(f"Different partial download for {dest}")
        first = int(lines[1])
        done = set(map(int, lines[2:]))
    else:
        first = partial.stat().st_size if partial.exists() else 0
        done = set()
        state.write_text(f"{sha}\n{first}\n")
        partial.touch()
    chunk = 16 * 1024 * 1024
    offsets = [i for i in range(first, size, chunk) if i not in done]

    def fetch(start):
        end = min(start + chunk, size) - 1
        cur = start
        for attempt in range(12):
            try:
                request = Request(url, headers={"Range": f"bytes={cur}-{end}", "Accept-Encoding": "identity"})
                with urlopen(request, timeout=35) as response, partial.open("r+b") as f:
                    if response.status == 206:
                        if response.headers["Content-Range"] != f"bytes {cur}-{end}/{size}":
                            raise ValueError("Server supplied a different range")
                    elif cur != 0 or end != size - 1:
                        raise ValueError("No range support")
                    f.seek(cur)
                    while cur <= end:
                        buf = response.read(min(256 * 1024, end - cur + 1))
                        if not buf:
                            raise EOFError("Connection closed early")
                        f.write(buf)
                        cur += len(buf)
                    return start
            except (OSError, EOFError, ValueError, HTTPException) as exc:
                if attempt == 11:
                    raise
                print(f"Retry {dest.name} {cur}: {exc}", flush=True)
                time.sleep(min(2 ** attempt, 10))

    print("Downloading", dest.name, "from byte", first, flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool, state.open("a") as log:
        pending = [pool.submit(fetch, offset) for offset in offsets]
        for i, future in enumerate(as_completed(pending), 1):
            offset = future.result()
            print(offset, file=log, flush=True)
            if i % 5 == 0 or i == len(offsets):
                print(time.strftime("%H:%M:%S"), dest.name, i, "/", len(offsets), flush=True)
    if partial.stat().st_size != size or digest(partial) != sha:
        raise ValueError(f"SHA256 mismatch for {dest}. Check the partial file before retrying.")
    os.replace(partial, dest)
    state.unlink()
    print("Verified", dest.name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", action="store_true", help="download the Windows CUDA wheel only")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.torch:
        url = "https://download-r2.pytorch.org/whl/cu128/" + WHEEL.replace("+", "%2B")
        download(url, ROOT / ".cache" / WHEEL, 2862033275, WHEEL_HASH, args.workers)
        return
    MODEL.mkdir(exist_ok=True, parents=True)
    manifest = MODEL / "manifest.json"
    if not manifest.is_file():
        url = f"https://www.modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master&Recursive=true"
        with urlopen(url, timeout=30) as response:
            manifest.write_bytes(response.read())
    files = json.loads(manifest.read_bytes())["Data"]["Files"]
    def fetch_model(item):
        name = item["Path"]
        if name == "model_index.json" or name.startswith(("vae/", "transformer/", "text_encoder/", "tokenizer/", "scheduler/")):
            target = (MODEL / name).resolve()
            if not target.is_relative_to(MODEL.resolve()):
                raise ValueError(name)
            download(f"https://www.modelscope.cn/models/{REPO}/resolve/master/{name}",
                     target, item["Size"], item["Sha256"].lower(), max(1, args.workers // 3))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch_model, files))


if __name__ == "__main__":
    main()

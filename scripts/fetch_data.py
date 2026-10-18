"""Download a reproducible pilot subset of GenImage and ImageNet validation.

The pilot uses one parquet shard per generator. Shards are large individual files,
so this deliberately avoids the full datasets (hundreds of GB).

Usage:
    python scripts/fetch_data.py --pilot
    python scripts/fetch_data.py --url NAME=URL ...
"""

import argparse
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "raw")

PILOT = {
    "GenImage_BigGAN": (
        "https://huggingface.co/datasets/bitmind/GenImage_BigGAN/resolve/main/"
        "data/train-00000-of-00008.parquet"
    ),
    "GenImage_VQDM": (
        "https://huggingface.co/datasets/bitmind/GenImage_VQDM/resolve/main/"
        "data/train-00000-of-00032.parquet"
    ),
    "GenImage_ADM": (
        "https://huggingface.co/datasets/bitmind/GenImage_ADM/resolve/main/"
        "data/train-00000-of-00046.parquet"
    ),
    "GenImage_glide": (
        "https://huggingface.co/datasets/bitmind/GenImage_glide/resolve/main/"
        "data/train-00000-of-00021.parquet"
    ),
    "ImageNet_val": (
        "https://huggingface.co/datasets/Tsomaros/Imagenet-1k_validation/resolve/main/"
        "data/validation-00000-of-00015.parquet"
    ),
}


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "aidetect/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", 0) or 0)


def download(url: str, dest: str, retries: int = 8) -> None:
    """Download with resume and *verified* completion.

    A dropped connection can make ``read()`` return EOF early, so the file is
    only promoted to its final name when the byte count matches the server's
    Content-Length. This guards against silently truncated parquet files.
    """
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    expected = remote_size(url)
    tmp = dest + ".part"

    if os.path.exists(dest):
        if expected and os.path.getsize(dest) == expected:
            print(f"[skip] {dest} ({os.path.getsize(dest)/1e9:.2f} GB)")
            return
        bad = dest + ".corrupt"
        os.replace(dest, bad)
        print(f"[bad ] {dest} size={os.path.getsize(bad)} expected={expected}; moved aside")

    for attempt in range(1, retries + 1):
        try:
            start = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if expected and start > expected:
                os.replace(tmp, tmp + ".oversize")
                start = 0
            print(f"[get ] {os.path.basename(dest)} attempt {attempt} "
                  f"from {start/1e6:.0f} MB", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "aidetect/0.1"})
            if start:
                req.add_header("Range", f"bytes={start}-")
            with urllib.request.urlopen(req, timeout=90) as r, open(tmp, "ab") as f:
                got = start
                last = time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if time.time() - last > 5:
                        pct = f"{100*got/expected:.1f}%" if expected else "?"
                        print(f"       {got/1e9:.2f} GB ({pct})", flush=True)
                        last = time.time()
            got = os.path.getsize(tmp)
            if expected and got != expected:
                raise IOError(f"incomplete: {got} of {expected} bytes")
            os.replace(tmp, dest)
            print(f"[done] {dest} ({os.path.getsize(dest)/1e9:.2f} GB)")
            return
        except Exception as e:
            print(f"[fail] {type(e).__name__}: {e}", flush=True)
            time.sleep(min(5 * attempt, 20))
    raise RuntimeError(f"failed to download {url}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="download the pilot shard set")
    args = ap.parse_args()
    if not args.pilot:
        ap.print_help()
        return 1
    for name, url in PILOT.items():
        ext = ".parquet"
        dest = os.path.join(DATA, name, os.path.basename(url.split("?")[0]))
        if not dest.endswith(ext):
            dest += ext
        download(url, dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

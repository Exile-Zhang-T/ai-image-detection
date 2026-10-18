"""Read selected members of a large remote zip via HTTP range requests.

The CNNDetection cross-model test set is a 20 GB zip. Downloading it whole is
wasteful when only a few hundred images per generator are needed. This module
implements a seekable, block-cached HTTP file that `zipfile` can consume.
"""

from __future__ import annotations

import argparse
import io
import os
import urllib.request


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, block_size: int = 1 << 20):
        self.url = url
        self.block_size = block_size
        self._pos = 0
        self._cache: dict[int, bytes] = {}
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "aidetect/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        else:
            self._pos = self.size + offset
        return self._pos

    def _block(self, idx: int) -> bytes:
        if idx in self._cache:
            return self._cache[idx]
        start = idx * self.block_size
        end = min(start + self.block_size, self.size) - 1
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "aidetect/0.1", "Range": f"bytes={start}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            data = r.read()
        self._cache[idx] = data
        return data

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self._pos
        if n == 0 or self._pos >= self.size:
            return b""
        n = min(n, self.size - self._pos)
        out = bytearray()
        while len(out) < n:
            idx = self._pos // self.block_size
            off = self._pos % self.block_size
            block = self._block(idx)
            take = min(n - len(out), len(block) - off)
            out += block[off:off + take]
            self._pos += take
        return bytes(out)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--pattern", default="")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--extract", default="")
    ap.add_argument("--out", default="")
    return ap


def main() -> int:
    import zipfile

    args = build_parser().parse_args()
    f = HTTPRangeFile(args.url)
    print("remote size: %.2f GB" % (f.size / 1e9))
    with zipfile.ZipFile(f) as z:
        names = z.namelist()
        print("members:", len(names))
        if args.list:
            shown = 0
            for n in names:
                if args.pattern in n:
                    print(n)
                    shown += 1
                    if shown >= args.limit:
                        break
            return 0
        if args.extract:
            todo = [n for n in names if args.pattern in n and not n.endswith("/")]
            todo = todo[: args.limit]
            os.makedirs(args.out, exist_ok=True)
            for n in todo:
                data = z.read(n)
                dest = os.path.join(args.out, n.replace("/", "__"))
                with open(dest, "wb") as out:
                    out.write(data)
            print("extracted", len(todo), "to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

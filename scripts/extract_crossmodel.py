"""Extract a small multi-generator subset from the 20 GB CNNDetection zip."""

from __future__ import annotations

import argparse
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from remote_zip import HTTPRangeFile  # noqa: E402

URL = "https://huggingface.co/datasets/sywang/CNNDetection/resolve/main/CNN_synth_testset.zip"
OUT = os.path.join(ROOT, "data", "raw", "CNNDetection", "crossmodel")

GENERATORS = ["biggan", "gaugan", "stargan", "stylegan", "stylegan2", "imle", "whichfaceisreal"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--generators", default=",".join(GENERATORS))
    args = ap.parse_args()

    gens = [g.strip() for g in args.generators.split(",") if g.strip()]
    f = HTTPRangeFile(URL)
    print("remote %.1f GB" % (f.size / 1e9))

    with zipfile.ZipFile(f) as z:
        names = z.namelist()
        for gen in gens:
            real = [n for n in names if n.startswith(gen + "/") and "/0_real/" in n and not n.endswith("/")]
            fake = [n for n in names if n.startswith(gen + "/") and "/1_fake/" in n and not n.endswith("/")]
            real, fake = real[: args.per_class], fake[: args.per_class]
            print(f"{gen}: real={len(real)} fake={len(fake)}", flush=True)
            for lab, items in [(0, real), (1, fake)]:
                sub = "real" if lab == 0 else "fake"
                d = os.path.join(OUT, gen, sub)
                os.makedirs(d, exist_ok=True)
                for i, n in enumerate(items):
                    dest = os.path.join(d, "%04d.png" % i)
                    if os.path.exists(dest):
                        continue
                    with open(dest, "wb") as out:
                        out.write(z.read(n))
                print("  saved", sub, len(items), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

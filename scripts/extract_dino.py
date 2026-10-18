"""Extract frozen DINOv2 features on the same canonical images as the CLIP run."""

from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from aidetect.data import iter_parquet  # noqa: E402
from aidetect.features.dino import DINOFeatureExtractor  # noqa: E402

DATA = os.path.join(ROOT, "data", "raw")
SHARDS = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0, 3000),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1, 4000),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1, 3000),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1, 3000),
}


def canonicalize(im, size=128, quality=90):
    im = im.convert("RGB").resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "features_dino.npz"))
    ap.add_argument("--data-root", default=DATA)
    ap.add_argument("--shard-index", type=int, default=0)
    args = ap.parse_args()

    ex = DINOFeatureExtractor()
    print("device:", ex.device)
    arrays = {}
    for name, (folder, fname, label, limit) in SHARDS.items():
        actual = fname.replace("00000", f"{args.shard_index:05d}")
        path = os.path.join(args.data_root, folder, actual)
        buf, out, ys = [], {"dino": [], "dino_patch_mean": [], "dino_patch_std": []}, []
        n = 0
        for s in iter_parquet(path, source=name, label=label, limit=limit):
            buf.append(canonicalize(s.image))
            ys.append(label)
            n += 1
            if len(buf) >= 32:
                f = ex.extract(buf, batch_size=32)
                for k in out:
                    out[k].append(f[k])
                buf.clear()
                if n % 512 < 32:
                    print(f"  {name}: {n}", flush=True)
        if buf:
            f = ex.extract(buf, batch_size=32)
            for k in out:
                out[k].append(f[k])
        for k in out:
            arrays[f"{name}_{k}"] = np.concatenate(out[k], 0)
        arrays[f"{name}_y"] = np.asarray(ys)
        print(name, "done", n, flush=True)
    np.savez_compressed(args.out, **arrays)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

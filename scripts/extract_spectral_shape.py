"""Extract scale-invariant spectral shape features for the four sources."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from aidetect.data import iter_parquet  # noqa: E402
from aidetect.features.spectral import spectral_shape_features  # noqa: E402

DATA = os.path.join(ROOT, "data", "raw")
SHARDS = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1),
}


def canonicalize(im, size=128, quality=90):
    import io
    im = im.convert("RGB").resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "features_shape.npz"))
    args = ap.parse_args()

    arrays = {}
    for name, (folder, fname, label) in SHARDS.items():
        path = os.path.join(DATA, folder, fname)
        if not os.path.exists(path):
            continue
        X, y = [], []
        for i, s in enumerate(iter_parquet(path, source=name, label=label, limit=args.limit)):
            X.append(spectral_shape_features(canonicalize(s.image)))
            y.append(label)
        arrays[name + "_spectral_shape"] = np.asarray(X)
        arrays[name + "_y"] = np.asarray(y)
        print(name, np.asarray(X).shape, flush=True)

    np.savez_compressed(args.out, **arrays)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

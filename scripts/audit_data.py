"""Data audit: resolution, format, compression and content statistics.

Runs before any modelling. The purpose is to detect shortcuts that would make a
cross-generator comparison meaningless (e.g. all real images being JPEG and all
synthetic images PNG).
"""

from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "raw")

SHARDS = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet"),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet"),
    "vqdm": ("GenImage_VQDM", "train-00000-of-00032.parquet"),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet"),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=800, help="images per source")
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "data_audit.csv"))
    args = ap.parse_args()

    rows = []
    for source, (folder, fname) in SHARDS.items():
        path = os.path.join(DATA, folder, fname)
        if not os.path.exists(path):
            print(f"[skip] {source}: {path} not found")
            continue
        pf = pq.ParquetFile(path)
        n = 0
        has_label = "label" in pf.schema_arrow.names
        for batch in pf.iter_batches(batch_size=64, columns=["image"] + (["label"] if has_label else [])):
            imgs = batch.column("image")
            classes = batch.column("label") if has_label else None
            for i in range(batch.num_rows):
                cell = imgs[i].as_py()
                raw = cell.get("bytes") if isinstance(cell, dict) else cell
                if raw is None:
                    continue
                try:
                    im = Image.open(io.BytesIO(raw))
                    w, h = im.size
                    arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
                    rows.append({
                        "source": source,
                        "width": w,
                        "height": h,
                        "aspect": round(w / h, 4),
                        "format": im.format,
                        "mode": im.mode,
                        "bytes": len(raw),
                        "mean": float(arr.mean()),
                        "std": float(arr.std()),
                        "class_id": int(classes[i].as_py()) if classes is not None else -1,
                    })
                except Exception:
                    continue
                n += 1
                if n >= args.limit:
                    break
            if n >= args.limit:
                break
        print(f"[audit] {source}: {n} images")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\n=== per-source summary ===")
    g = df.groupby("source")
    summary = pd.DataFrame({
        "n": g.size(),
        "width_med": g["width"].median(),
        "height_med": g["height"].median(),
        "bytes_med_KB": (g["bytes"].median() / 1024).round(1),
        "mean_med": g["mean"].median().round(4),
        "std_med": g["std"].median().round(4),
        "formats": g["format"].agg(lambda s: ",".join(sorted(set(s.dropna())))),
    })
    print(summary.to_string())
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

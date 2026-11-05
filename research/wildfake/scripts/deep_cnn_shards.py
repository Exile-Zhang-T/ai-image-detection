"""Three-shard end-to-end pixel CNN control."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from deep_cnn import canonicalize, train_one  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
ROOTS = {
    0: os.path.join(ROOT, "ai-image-detection", "data", "raw"),
    1: os.path.join(ROOT, "ai-image-detection", "data", "rep"),
    2: os.path.join(ROOT, "ai-image-detection", "data", "rep"),
}
SPEC = {
    "real": ("ImageNet_val", "validation-{s:05d}-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-{s:05d}-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-{s:05d}-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-{s:05d}-of-00021.parquet", 1),
}
sys.path.insert(0, os.path.join(ROOT, "ai-image-detection", "src"))
from aidetect.data import iter_parquet  # noqa: E402


def load(shards, limit, cache):
    if os.path.exists(cache):
        return np.load(cache)
    out = {}
    for s in shards:
        for source, (folder, template, label) in SPEC.items():
            path = os.path.join(ROOTS[s], folder, template.format(s=s))
            out[f"{source}_{s}"] = np.asarray(
                [canonicalize(x.image) for x in iter_parquet(
                    path, source=source, label=label, limit=limit
                )],
                dtype=np.uint8,
            )
            print("loaded", source, s, len(out[f"{source}_{s}"]), flush=True)
    np.savez_compressed(cache, **out)
    print("wrote", cache)
    return np.load(cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "raw_pixels_3shard_300.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "deep_cnn_3shard.json"))
    args = ap.parse_args()
    z = load([0, 1, 2], args.limit, args.cache)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    runs = {}
    for s in range(3):
        runs[s] = []
        for seed in range(args.seeds):
            print("shard", s, "seed", seed, flush=True)
            runs[s].append(train_one(
                z[f"real_{s}"], z[f"biggan_{s}"], z[f"adm_{s}"], z[f"glide_{s}"],
                seed, device,
            ))
    summary = {}
    print(f"{'target':8s} {'AUROC':>8s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        means = [float(np.mean([r[target] for r in runs[s]])) for s in runs]
        summary[target] = {
            "mean": float(np.mean(means)),
            "range": float(np.max(means) - np.min(means)),
            "shards": [
                {"mean": means[s], "values": [r[target] for r in runs[s]]}
                for s in runs
            ],
        }
        print(f"{target:8s} {summary[target]['mean']:8.4f} "
              f"{summary[target]['range']:8.4f}  "
              f"[{', '.join(f'{x:.3f}' for x in means)}]")
    with open(args.out, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Robustness of the final fused detector under test-time degradations.

Train on clean canonical images, then evaluate on JPEG compression, downsampling,
Gaussian blur and additive noise. Degradations are applied to the native image
before the standard canonicalisation.
"""

from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from aidetect.data import iter_parquet  # noqa: E402
from aidetect.features.clip import CLIPFeatureExtractor  # noqa: E402
from aidetect.features.dino import DINOFeatureExtractor  # noqa: E402

DATA = os.path.join(ROOT, "data", "raw")
SHARDS = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1),
}
CONDS = ["clean", "jpeg70", "down0.5", "blur", "noise"]


def degrade(im: Image.Image, cond: str) -> Image.Image:
    im = im.convert("RGB")
    if cond == "clean":
        return im
    if cond == "jpeg70":
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if cond == "down0.5":
        w, h = im.size
        small = im.resize((max(1, w // 2), max(1, h // 2)), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    if cond == "blur":
        return im.filter(ImageFilter.GaussianBlur(1.5))
    if cond == "noise":
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = np.clip(a + np.random.RandomState(0).normal(0, 0.05, a.shape), 0, 1)
        return Image.fromarray((a * 255).astype(np.uint8))
    raise ValueError(cond)


def canonicalize(im, size=128, quality=90):
    im = im.convert("RGB").resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "degradation.json"))
    args = ap.parse_args()

    clip = CLIPFeatureExtractor()
    dino = DINOFeatureExtractor()
    feats = {}
    for name, (folder, fname, label) in SHARDS.items():
        path = os.path.join(DATA, folder, fname)
        for cond in CONDS:
            G, D, y = [], [], []
            buf = []
            n = 0
            for s in iter_parquet(path, source=name, label=label, limit=args.limit):
                im = canonicalize(degrade(s.image, cond))
                buf.append(im); y.append(label); n += 1
                if len(buf) >= 32:
                    G.append(clip.extract(buf)["global"])
                    D.append(dino.extract(buf)["dino_patch_std"])
                    buf.clear()
            if buf:
                G.append(clip.extract(buf)["global"])
                D.append(dino.extract(buf)["dino_patch_std"])
            feats[(name, cond)] = (np.concatenate(G, 0), np.concatenate(D, 0), np.asarray(y))
            print(name, cond, n, flush=True)

    rng = np.random.RandomState(0)
    n = args.limit
    ri = rng.permutation(n)
    rtr, rte = ri[: n // 2], ri[n // 2:]

    def block(name, cond, idx):
        g, d, _ = feats[(name, cond)]
        return np.c_[g[idx], d[idx]]

    Xtr = np.r_[block("real", "clean", rtr), block("biggan", "clean", rtr)]
    ytr = np.r_[np.zeros(len(rtr)), np.ones(len(rtr))]
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(
        sc.transform(Xtr), ytr)

    print(f"\n{'condition':10s} {'seen':>8s} {'ADM':>8s} {'GLIDE':>8s}")
    results = {}
    for cond in CONDS:
        row = {}
        for target in ["biggan", "adm", "glide"]:
            X = np.r_[block("real", cond, rte), block(target, cond, rte)]
            y = np.r_[np.zeros(len(rte)), np.ones(len(rte))]
            row[target] = roc_auc_score(y, clf.predict_proba(sc.transform(X))[:, 1])
        results[cond] = row
        print(f"{cond:10s} {row['biggan']:8.3f} {row['adm']:8.3f} {row['glide']:8.3f}")

    import json
    json.dump(results, open(args.out, "w"), indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

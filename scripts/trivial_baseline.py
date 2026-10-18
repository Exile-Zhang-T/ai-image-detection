"""How much can be detected from trivial image statistics alone?

If a classifier using only global colour, histograms, a 4x4 thumbnail, sharpness
and JPEG blockiness separates real from synthetic after canonicalisation, then the
benchmark still leaks processing information and any "generator" claim is unsafe.
"""

from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from aidetect.data import iter_parquet  # noqa: E402

DATA = os.path.join(ROOT, "data", "raw")
SHARDS = {
    "real": ("ImageNet_val", "validation-00000-of-00015.parquet", 0),
    "biggan": ("GenImage_BigGAN", "train-00000-of-00008.parquet", 1),
    "adm": ("GenImage_ADM", "train-00000-of-00046.parquet", 1),
    "glide": ("GenImage_glide", "train-00000-of-00021.parquet", 1),
}


def canonicalize(im, size=128, quality=90, cycles=1):
    im = im.convert("RGB").resize((size, size), Image.LANCZOS)
    for _ in range(cycles):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
    return im


def blockiness(gray: np.ndarray) -> float:
    """Excess absolute difference across 8-pixel JPEG block boundaries."""
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    bx = dx[:, 7::8].mean() - np.delete(dx, np.s_[7::8], axis=1).mean()
    by = dy[7::8, :].mean() - np.delete(dy, np.s_[7::8], axis=0).mean()
    return float(abs(bx) + abs(by))


def features(im: Image.Image) -> np.ndarray:
    a = np.asarray(im, dtype=np.float32) / 255.0
    gray = a.mean(axis=2)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = (mx - mn) / (mx + 1e-6)
    lap = np.abs(4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
                 - gray[1:-1, :-2] - gray[1:-1, 2:])
    thumb = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize((4, 4), Image.BOX),
                       dtype=np.float32).ravel() / 255.0
    return np.concatenate([
        a.mean(axis=(0, 1)), a.std(axis=(0, 1)),
        np.percentile(gray, [5, 25, 50, 75, 95]),
        np.histogram(gray, bins=8, range=(0, 1), density=True)[0],
        thumb,
        [lap.mean(), lap.std(), sat.mean(), sat.std(), blockiness(gray)],
    ])


def probe(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, ytr)
        s = roc_auc_score(yva, clf.predict_proba(B)[:, 1])
        if best is None or s > best[0]:
            best = (s, sc, clf)
    return best[1], best[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_trivial.npz"))
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--cycles", type=int, default=1)
    args = ap.parse_args()

    X, Y = {}, {}
    for name, (folder, fname, label) in SHARDS.items():
        path = os.path.join(DATA, folder, fname)
        X[name], Y[name] = [], []
        for s in iter_parquet(path, source=name, label=label, limit=args.limit):
            X[name].append(features(canonicalize(s.image, quality=args.quality, cycles=args.cycles)))
            Y[name].append(label)
        X[name], Y[name] = np.asarray(X[name]), np.asarray(Y[name])
        print(name, X[name].shape, flush=True)

    res = {"seen": [], "adm": [], "glide": []}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        nr, ng = len(X["real"]), len(X["biggan"])
        ri, gi = rng.permutation(nr), rng.permutation(ng)
        rtr, rva, rte = ri[: nr // 2], ri[nr // 2: int(nr * 0.65)], ri[int(nr * 0.65):]
        gtr, gva, gte = gi[: ng // 2], gi[ng // 2: int(ng * 0.65)], gi[int(ng * 0.65):]
        Xtr = np.concatenate([X["real"][rtr], X["biggan"][gtr]])
        ytr = np.concatenate([Y["real"][rtr], Y["biggan"][gtr]])
        Xva = np.concatenate([X["real"][rva], X["biggan"][gva]])
        yva = np.concatenate([Y["real"][rva], Y["biggan"][gva]])
        sc, clf = probe(Xtr, ytr, Xva, yva)

        seen = np.concatenate([X["real"][rte], X["biggan"][gte]])
        yseen = np.concatenate([Y["real"][rte], Y["biggan"][gte]])
        res["seen"].append(roc_auc_score(yseen, sc.transform(seen) @ clf.coef_[0] + clf.intercept_[0]))
        for u in ["adm", "glide"]:
            Xu = np.concatenate([X["real"][rte], X[u]])
            yu = np.concatenate([Y["real"][rte], Y[u]])
            res[u].append(roc_auc_score(yu, sc.transform(Xu) @ clf.coef_[0] + clf.intercept_[0]))

    print("\n=== trivial-statistics baseline (5 seeds) ===")
    for k, v in res.items():
        v = np.array(v)
        print(f"{k:8s} AUROC {v.mean():.4f} +- {v.std():.4f}")
    np.savez_compressed(args.cache,
                        **{f"{n}_trivial": X[n] for n in X},
                        **{f"{n}_y": Y[n] for n in Y})
    print("cached ->", args.cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

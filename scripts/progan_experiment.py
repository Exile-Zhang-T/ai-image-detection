"""Matched-size experiment on CNNDetection/ProGAN (256x256 PNG, real vs fake).

Two protocols:
  random  - stratified random split (in-distribution)
  heldout - hold out 5 object classes entirely (content shift)

Systems: CLIP global, trivial global statistics, spectral shape, CLIP+stats.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from aidetect.features.clip import CLIPFeatureExtractor  # noqa: E402
from aidetect.features.spectral import spectral_shape_features  # noqa: E402
from trivial_baseline import canonicalize, features as trivial_features  # noqa: E402

DATA = os.path.join(ROOT, "data", "raw", "CNNDetection", "progan")


def collect():
    paths, labels, classes = [], [], []
    for cls_dir in sorted(glob.glob(os.path.join(DATA, "*"))):
        if not os.path.isdir(cls_dir):
            continue
        cls = os.path.basename(cls_dir)
        for sub, lab in [("0_real", 0), ("1_fake", 1)]:
            for p in sorted(glob.glob(os.path.join(cls_dir, sub, "*.png"))):
                paths.append(p); labels.append(lab); classes.append(cls)
    return paths, np.asarray(labels), np.asarray(classes)


def probe(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for C in [0.0001, 0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(A, ytr)
        s = roc_auc_score(yva, clf.predict_proba(B)[:, 1])
        if best is None or s > best[0]:
            best = (s, sc, clf)
    return best[1], best[2]


def score(sc, clf, X):
    return sc.transform(X) @ clf.coef_[0] + clf.intercept_[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_progan.npz"))
    args = ap.parse_args()

    paths, y, cls = collect()
    if args.limit:
        paths, y, cls = paths[:args.limit], y[:args.limit], cls[:args.limit]
    print("images:", len(paths), "classes:", len(set(cls)))

    clip = CLIPFeatureExtractor()
    G, T, S, buf = [], [], [], []
    for i, p in enumerate(paths):
        im = canonicalize(Image.open(p).convert("RGB"))
        T.append(trivial_features(im))
        S.append(spectral_shape_features(im))
        buf.append(im)
        if len(buf) >= 32 or i == len(paths) - 1:
            G.append(clip.extract(buf, batch_size=32)["global"])
            buf.clear()
            if i % 512 < 32:
                print(" ", i + 1, flush=True)
    G = np.concatenate(G, 0)
    T, S = np.asarray(T), np.asarray(S)
    np.savez_compressed(args.cache, global_=G, trivial=T, shape=S, y=y, cls=cls)
    print("cached", args.cache, G.shape, T.shape, S.shape)

    rng = np.random.RandomState(0)
    systems = {"clip": G, "trivial": T, "shape": S,
               "clip+trivial": np.concatenate([G, T], 1),
               "clip+shape": np.concatenate([G, S], 1)}

    def run(train_idx, val_idx, test_idx, tag):
        print(f"\n=== {tag} ===")
        print(f"{'system':14s} {'AUROC':>8s}")
        for name, X in systems.items():
            sc, clf = probe(X[train_idx], y[train_idx], X[val_idx], y[val_idx])
            a = roc_auc_score(y[test_idx], score(sc, clf, X[test_idx]))
            print(f"{name:14s} {a:8.4f}")

    # random stratified split
    idx = rng.permutation(len(y))
    n = len(idx)
    run(idx[: int(n * 0.6)], idx[int(n * 0.6): int(n * 0.75)], idx[int(n * 0.75):], "random split")

    # class-held-out: last 5 classes alphabetically
    held = sorted(set(cls))[-5:]
    test = np.where(np.isin(cls, held))[0]
    rest = np.where(~np.isin(cls, held))[0]
    rng.shuffle(rest)
    cut = int(len(rest) * 0.8)
    run(rest[:cut], rest[cut:], test, f"held-out classes: {held}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

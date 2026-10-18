"""Within-generator detection on the matched 256x256 PNG subset.

Each generator has its own real domain (scenes, portraits, cats, horses...), so
cross-generator transfer in this benchmark confounds generator shift with domain
shift. This script measures the clean in-domain case first.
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

BASE = os.path.join(ROOT, "data", "raw", "CNNDetection", "crossmodel")
GENS = ["biggan", "gaugan", "stargan", "stylegan", "stylegan2"]


def extract(paths, clip):
    G, T, S, buf = [], [], [], []
    for i, p in enumerate(paths):
        im = canonicalize(Image.open(p).convert("RGB"))
        T.append(trivial_features(im))
        S.append(spectral_shape_features(im))
        buf.append(im)
        if len(buf) >= 32 or i == len(paths) - 1:
            G.append(clip.extract(buf, batch_size=32)["global"])
            buf.clear()
    return np.concatenate(G, 0), np.asarray(T), np.asarray(S)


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=100)
    args = ap.parse_args()

    clip = CLIPFeatureExtractor()
    systems = ["clip", "trivial", "shape"]
    print(f"{'generator':12s} " + " ".join(f"{s:>9s}" for s in systems))
    means = {s: [] for s in systems}

    for gen in GENS:
        real = sorted(glob.glob(os.path.join(BASE, gen, "real", "*.png")))[: args.per_class]
        fake = sorted(glob.glob(os.path.join(BASE, gen, "fake", "*.png")))[: args.per_class]
        paths = real + fake
        y = np.array([0] * len(real) + [1] * len(fake))
        G, T, S = extract(paths, clip)
        rng = np.random.RandomState(0)
        ri, fi = rng.permutation(len(real)), rng.permutation(len(fake))
        rtr, rva, rte = ri[: int(0.6 * len(ri))], ri[int(0.6 * len(ri)): int(0.75 * len(ri))], ri[int(0.75 * len(ri)):]
        ftr = fi[: int(0.6 * len(fi))] + len(real)
        fva = fi[int(0.6 * len(fi)): int(0.75 * len(fi))] + len(real)
        fte = fi[int(0.75 * len(fi)):] + len(real)
        tr, va, te = np.r_[rtr, ftr], np.r_[rva, fva], np.r_[rte, fte]

        row = f"{gen:12s} "
        for name, X in zip(systems, [G, T, S]):
            sc, clf = probe(X[tr], y[tr], X[va], y[va])
            a = roc_auc_score(y[te], sc.transform(X[te]) @ clf.coef_[0] + clf.intercept_[0])
            means[name].append(a)
            row += f"{a:9.3f} "
        print(row, flush=True)

    print(f"{'mean':12s} " + " ".join(f"{np.mean(v):9.3f}" for v in means.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

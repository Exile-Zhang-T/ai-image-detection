"""Cross-generator test on the matched 256x256 PNG subset.

All real and fake images are 256x256 PNG. To avoid confounding the generator
shift with a real-image shift, every fold shares the same real pool (all five
real sets), split once into train/test. Only the fake generator changes.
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
    real_paths = []
    for g in GENS:
        real_paths += sorted(glob.glob(os.path.join(BASE, g, "real", "*.png")))[: args.per_class]
    fake_paths = {g: sorted(glob.glob(os.path.join(BASE, g, "fake", "*.png")))[: args.per_class]
                  for g in GENS}
    print("real pool:", len(real_paths), {g: len(v) for g, v in fake_paths.items()})

    Gr, Tr, Sr = extract(real_paths, clip)
    Gf, Tf, Sf = {}, {}, {}
    for g in GENS:
        Gf[g], Tf[g], Sf[g] = extract(fake_paths[g], clip)
        print("extracted", g, flush=True)

    rng = np.random.RandomState(0)
    rp = rng.permutation(len(real_paths))
    rtr, rva, rte = rp[: int(0.6 * len(rp))], rp[int(0.6 * len(rp)): int(0.75 * len(rp))], rp[int(0.75 * len(rp)):]

    systems = {
        "clip": (Gr, Gf),
        "trivial": (Tr, Tf),
        "shape": (Sr, Sf),
    }
    print(f"\n{'held-out generator':20s} " + " ".join(f"{s:>10s}" for s in systems))
    means = {s: [] for s in systems}
    for held in GENS:
        train_gens = [g for g in GENS if g != held]
        row = f"{held:20s} "
        for name, (R, F) in systems.items():
            Xtr = np.concatenate([R[rtr]] + [F[g][: int(0.8 * len(F[g]))] for g in train_gens])
            ytr = np.concatenate([np.zeros(len(rtr))] + [np.ones(int(0.8 * len(F[g]))) for g in train_gens])
            Xva = np.concatenate([R[rva]] + [F[g][int(0.8 * len(F[g])):] for g in train_gens])
            yva = np.concatenate([np.zeros(len(rva))] + [np.ones(len(F[g]) - int(0.8 * len(F[g]))) for g in train_gens])
            sc, clf = probe(Xtr, ytr, Xva, yva)
            Xte = np.concatenate([R[rte], F[held]])
            yte = np.concatenate([np.zeros(len(rte)), np.ones(len(F[held]))])
            a = roc_auc_score(yte, sc.transform(Xte) @ clf.coef_[0] + clf.intercept_[0])
            means[name].append(a)
            row += f"{a:10.3f} "
        print(row)
    print(f"{'mean':20s} " + " ".join(f"{np.mean(v):10.3f}" for v in means.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

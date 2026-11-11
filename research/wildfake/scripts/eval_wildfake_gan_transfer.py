"""Content-matched cross-GAN transfer matrix.

Each GAN is paired with the real source it was trained on:
  StyleGAN/FFHQ, StarGAN/CelebA-HQ, DF-GAN/AFHQ, and BigGAN/GigaGAN/GALIP
  with ImageNet. Train on one pair, test on every other pair. This separates
  "shared GAN artifact" from "generator-specific artifact".
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = {
    "styleGAN": ("ffhq", "styleGAN"),
    "starGAN": ("celebahq", "starGAN"),
    "DF-GAN": ("afhq", "DF-GAN"),
    "GALIP": ("imagenet", "GALIP"),
    "GigaGAN": ("imagenet", "GigaGAN"),
    "BigGAN": ("imagenet", "BigGAN"),
}


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=4000, class_weight="balanced", random_state=seed
        ).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_gan_transfer.json"))
    args = ap.parse_args()
    z = np.load(args.cache, allow_pickle=True)
    groups = z["group"].astype(str)
    y = (z["y"] == 0).astype(np.int64)
    x_all = np.c_[z["l10"], z["dino"]]
    result = {"pairs": {}, "matrix": {}}
    for train_name, (real_train, fake_train) in PAIRS.items():
        result["pairs"][train_name] = {"real": real_train, "fake": fake_train}
        rtr = np.flatnonzero((groups == real_train) & (y == 0))
        ftr = np.flatnonzero((groups == fake_train) & (y == 1))
        if len(rtr) == 0 or len(ftr) == 0:
            print("skip missing", train_name, len(rtr), len(ftr))
            continue
        result["matrix"][train_name] = {}
        for test_name, (real_test, fake_test) in PAIRS.items():
            rte = np.flatnonzero((groups == real_test) & (y == 0))
            fte = np.flatnonzero((groups == fake_test) & (y == 1))
            vals = []
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                n = min(len(rtr), len(ftr), 600)
                rr = rng.choice(rtr, n, replace=False)
                ff = rng.choice(ftr, n, replace=False)
                idx = np.r_[rr, ff]
                yy = np.r_[np.zeros(n), np.ones(n)]
                perm = rng.permutation(len(idx))
                cut = int(0.8 * len(perm))
                tr, va = idx[perm[:cut]], idx[perm[cut:]]
                sc, clf = fit(x_all[tr], yy[perm[:cut]], x_all[va], yy[perm[cut:]], seed)
                xt = np.r_[rte, fte]
                yt = np.r_[np.zeros(len(rte)), np.ones(len(fte))]
                p = clf.predict_proba(sc.transform(x_all[xt]))[:, 1]
                vals.append(float(roc_auc_score(yt, p)))
            result["matrix"][train_name][test_name] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n_test_fake": int(len(fte)),
            }
            print(f"{train_name:10s} -> {test_name:10s} "
                  f"{np.mean(vals):.4f} ± {np.std(vals):.4f}")
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

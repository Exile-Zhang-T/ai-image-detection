"""Leave-one-generator-out on the independent Kaggle GenImage Conference set."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATORS = ("BigGAN", "ADM", "GLIDE", "VQDM", "SD_v1.4", "SD_v1.5",
              "Wukong", "Midjourney")


def f(z, generator, split):
    key = f"{generator}_{split}"
    return np.c_[z[key + "_l10"], z[key + "_dino"]]


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=5000,
                                 class_weight="balanced",
                                 random_state=seed).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "kaggle_genimage_features.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "kaggle_leaveout.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    runs = {}
    print(f"{'heldout':12s} {'biggan':>8s} {'all others':>10s}")
    for heldout in GENERATORS:
        groups = {
            "biggan": ("BigGAN",),
            "all_others": tuple(g for g in GENERATORS if g != heldout),
        }
        runs[heldout] = {}
        for name, sources in groups.items():
            vals = []
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                real_tr = f(z, "REAL", "train")
                real_te = f(z, "REAL", "test")
                xtr, xva = [], []
                ytr, yva = [], []
                rtr = rng.permutation(len(real_tr))
                xtr.append(real_tr[rtr[:240]])
                xva.append(real_tr[rtr[240:300]])
                ytr.append(np.zeros(240))
                yva.append(np.zeros(60))
                for source in sources:
                    x = f(z, source, "train")
                    idx = rng.permutation(len(x))
                    xtr.append(x[idx[:240]])
                    xva.append(x[idx[240:300]])
                    ytr.append(np.ones(240))
                    yva.append(np.ones(60))
                sc, clf = fit(np.r_[*xtr], np.r_[*ytr],
                              np.r_[*xva], np.r_[*yva], seed)
                xte = np.r_[real_te, f(z, heldout, "test")]
                yte = np.r_[np.zeros(len(real_te)),
                            np.ones(len(f(z, heldout, "test")))]
                vals.append(float(roc_auc_score(
                    yte, clf.predict_proba(sc.transform(xte))[:, 1]
                )))
            runs[heldout][name] = vals
        print(f"{heldout:12s} {np.mean(runs[heldout]['biggan']):8.4f} "
              f"{np.mean(runs[heldout]['all_others']):10.4f}")
    summary = {
        heldout: {
            name: {"mean": float(np.mean(v)), "values": v}
            for name, v in row.items()
        }
        for heldout, row in runs.items()
    }
    with open(args.out, "w") as fh:
        json.dump({"generators": GENERATORS, "runs": runs, "summary": summary},
                  fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

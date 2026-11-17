"""Leave-one-generator-out diversity control."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = ("biggan", "vqdm", "midjourney", "wukong")


def f(z, source):
    return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced",
                                 random_state=seed).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "multigen_features.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "leaveout_gen.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    runs = {}
    print(f"{'heldout':12s} {'train set':14s} {'AUROC':>8s}")
    for heldout in ("vqdm", "midjourney", "wukong"):
        groups = {
            "biggan_only": ("biggan",),
            "all_others": tuple(x for x in ALL if x != heldout),
        }
        runs[heldout] = {}
        for name, sources in groups.items():
            vals = []
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                real = f(z, "real")
                ri = rng.permutation(len(real))
                rtr, rva = ri[:150], ri[150:195]
                xtr, xva = [real[rtr]], [real[rva]]
                ytr, yva = [np.zeros(len(rtr))], [np.zeros(len(rva))]
                for source in sources:
                    x = f(z, source)
                    idx = rng.permutation(len(x))
                    xtr.append(x[idx[:150]])
                    xva.append(x[idx[150:195]])
                    ytr.append(np.ones(150))
                    yva.append(np.ones(45))
                sc, clf = fit(np.r_[*xtr], np.r_[*ytr],
                              np.r_[*xva], np.r_[*yva], seed)
                x = f(z, heldout)
                test = np.r_[real[195:], x]
                y = np.r_[np.zeros(len(real) - 195), np.ones(len(x))]
                vals.append(float(roc_auc_score(
                    y, clf.predict_proba(sc.transform(test))[:, 1]
                )))
            runs[heldout][name] = vals
            print(f"{heldout:12s} {name:14s} {np.mean(vals):8.4f}")
    summary = {
        heldout: {
            name: {"mean": float(np.mean(vals)), "values": vals}
            for name, vals in row.items()
        }
        for heldout, row in runs.items()
    }
    with open(args.out, "w") as fh:
        json.dump({"runs": runs, "summary": summary}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Compare BigGAN-only and multi-generator supervised training."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = {
    "biggan": ("biggan",),
    "biggan_vqdm": ("biggan", "vqdm"),
    "all_generators": ("biggan", "vqdm", "midjourney", "wukong"),
}


def features(z, source):
    return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    a, b = sc.transform(x), sc.transform(xv)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced",
                                 random_state=seed).fit(a, y)
        auc = roc_auc_score(yv, clf.predict_proba(b)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "multigen_features.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "multigen_eval.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    r, a, g = features(z, "real"), features(z, "adm"), features(z, "glide")
    runs = {name: {"adm": [], "glide": []} for name in GROUPS}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        ri = rng.permutation(len(r))
        rtr, rva, rte = ri[:150], ri[150:195], ri[195:]
        for name, sources in GROUPS.items():
            xtr = [r[rtr]]
            xva = [r[rva]]
            ytr = [np.zeros(len(rtr))]
            yva = [np.zeros(len(rva))]
            for source in sources:
                x = features(z, source)
                idx = rng.permutation(len(x))
                xtr.append(x[idx[:150]])
                xva.append(x[idx[150:195]])
                ytr.append(np.ones(150))
                yva.append(np.ones(45))
            sc, clf = fit(np.r_[*xtr], np.r_[*ytr], np.r_[*xva], np.r_[*yva], seed)
            for target, x in (("adm", a), ("glide", g)):
                test = np.r_[r[rte], x]
                y = np.r_[np.zeros(len(rte)), np.ones(len(x))]
                runs[name][target].append(
                    float(roc_auc_score(y, clf.predict_proba(sc.transform(test))[:, 1]))
                )
    summary = {}
    print(f"{'group':18s} {'ADM':>8s} {'GLIDE':>8s}")
    for name, row in runs.items():
        summary[name] = {
            target: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": vals,
            }
            for target, vals in row.items()
        }
        print(f"{name:18s} {summary[name]['adm']['mean']:8.4f} "
              f"{summary[name]['glide']['mean']:8.4f}")
    with open(args.out, "w") as f:
        json.dump({"groups": GROUPS, "runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

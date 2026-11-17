"""Same-shard-2 multi-generator test after downloading VQDM shard 2."""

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
    "all": ("biggan", "vqdm", "midjourney", "wukong"),
}


def f(z, source):
    return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    best = None
    for C in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced",
                                 random_state=seed).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "multigen_shard2_features.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "multigen_shard2_same.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    mj = np.load(os.path.join(HERE, "results", "multigen_mj_shard2.npz"))
    wk = np.load(os.path.join(HERE, "results", "multigen_wukong_shard2.npz"))
    real = f(z, "real")
    runs = {g: {"adm": [], "glide": []} for g in GROUPS}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        ri = rng.permutation(300)
        rtr, rva, rte = ri[:150], ri[150:195], ri[195:]
        for group, sources in GROUPS.items():
            xtr, xva = [real[rtr]], [real[rva]]
            ytr, yva = [np.zeros(150)], [np.zeros(45)]
            for source in sources:
                cache = {"midjourney": mj, "wukong": wk}.get(source, z)
                x = f(cache, source)
                idx = rng.permutation(300)
                xtr.append(x[idx[:150]])
                xva.append(x[idx[150:195]])
                ytr.append(np.ones(150))
                yva.append(np.ones(45))
            sc, clf = fit(np.r_[*xtr], np.r_[*ytr],
                          np.r_[*xva], np.r_[*yva], seed)
            for target in ("adm", "glide"):
                x = np.r_[real[rte], f(z, target)]
                y = np.r_[np.zeros(len(rte)), np.ones(300)]
                runs[group][target].append(
                    float(roc_auc_score(y, clf.predict_proba(sc.transform(x))[:, 1]))
                )
    summary = {}
    print(f"{'group':14s} {'ADM':>8s} {'GLIDE':>8s}")
    for group, row in runs.items():
        summary[group] = {
            k: {"mean": float(np.mean(v)), "values": v}
            for k, v in row.items()
        }
        print(f"{group:14s} {summary[group]['adm']['mean']:8.4f} "
              f"{summary[group]['glide']['mean']:8.4f}")
    with open(args.out, "w") as fh:
        json.dump({"groups": GROUPS, "runs": runs, "summary": summary}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

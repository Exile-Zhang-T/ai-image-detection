"""Formal shard-1 replication and shard-1 -> shard-2 transfer."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
GROUPS = {"biggan": ("biggan",), "biggan_vqdm": ("biggan", "vqdm")}


def f(z, source):
    return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]


def cblock(c, source, shard):
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + 300)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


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
    ap.add_argument("--shard1", default=os.path.join(HERE, "results", "multigen_shard1.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "multigen_shard1_eval.json"))
    args = ap.parse_args()
    z = np.load(args.shard1)
    c = np.load(os.path.join(ROOT, "ai-image-detection", "experiments",
                             "features_3shard.npz"))
    runs = {"same_shard": {}, "cross_shard2": {}}
    for scenario in runs:
        runs[scenario] = {group: {"adm": [], "glide": []} for group in GROUPS}
        for group, sources in GROUPS.items():
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                ri = rng.permutation(300)
                rtr, rva, rte = ri[:150], ri[150:195], ri[195:]
                xtr = [f(z, "real")[rtr]]
                xva = [f(z, "real")[rva]]
                ytr, yva = [np.zeros(150)], [np.zeros(45)]
                for source in sources:
                    idx = rng.permutation(300)
                    xtr.append(f(z, source)[idx[:150]])
                    xva.append(f(z, source)[idx[150:195]])
                    ytr.append(np.ones(150))
                    yva.append(np.ones(45))
                sc, clf = fit(np.r_[*xtr], np.r_[*ytr],
                              np.r_[*xva], np.r_[*yva], seed)
                for target in ("adm", "glide"):
                    if scenario == "same_shard":
                        xrte = f(z, "real")[rte]
                        xt = f(z, target)
                    else:
                        xrte = cblock(c, "real", 2)[rte]
                        xt = cblock(c, target, 2)
                    x = np.r_[xrte, xt]
                    y = np.r_[np.zeros(len(rte)), np.ones(len(xt))]
                    runs[scenario][group][target].append(
                        float(roc_auc_score(y, clf.predict_proba(sc.transform(x))[:, 1]))
                    )
    summary = {}
    print(f"{'scenario':14s} {'group':14s} {'ADM':>8s} {'GLIDE':>8s}")
    for scenario in runs:
        summary[scenario] = {}
        for group in GROUPS:
            summary[scenario][group] = {
                target: {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "values": vals,
                }
                for target, vals in runs[scenario][group].items()
            }
            print(f"{scenario:14s} {group:14s} "
                  f"{summary[scenario][group]['adm']['mean']:8.4f} "
                  f"{summary[scenario][group]['glide']['mean']:8.4f}")
    with open(args.out, "w") as fh:
        json.dump({"groups": GROUPS, "runs": runs, "summary": summary}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Evaluate semantic patch-relational features and one-class variants."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {
    "patch_std": [0],
    "relational": list(range(1, 15)),
    "all": list(range(15)),
}


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    a, b = sc.transform(x), sc.transform(xv)
    best = None
    for c in (0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=4000, class_weight="balanced",
                                 random_state=seed).fit(a, y)
        auc = roc_auc_score(yv, clf.predict_proba(b)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def run(zz, shard, limit, seeds):
    sl = slice(shard * limit, (shard + 1) * limit)
    r = zz["real_sem"][sl]
    g = zz["biggan_sem"][sl]
    targets = {"biggan": g, "adm": zz["adm_sem"][sl], "glide": zz["glide_sem"][sl]}
    out = {t: {name: [] for name in SETS} for t in targets}
    oneclass = {t: [] for t in targets}
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(len(r)), rng.permutation(len(g))
        rtr, rva, rte = (
            ri[:len(r)//2],
            ri[len(r)//2:int(len(r)*0.65)],
            ri[int(len(r)*0.65):],
        )
        gtr, gva, gte = (
            gi[:len(g)//2],
            gi[len(g)//2:int(len(g)*0.65)],
            gi[int(len(g)*0.65):],
        )
        for name, cols in SETS.items():
            sc, clf = fit(
                np.r_[r[rtr][:, cols], g[gtr][:, cols]],
                np.r_[np.zeros(len(rtr)), np.ones(len(gtr))],
                np.r_[r[rva][:, cols], g[gva][:, cols]],
                np.r_[np.zeros(len(rva)), np.ones(len(gva))],
                seed,
            )
            for target, fake in targets.items():
                idx = gte if target == "biggan" else np.arange(len(fake))
                x = np.r_[r[rte][:, cols], fake[idx][:, cols]]
                y = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
                out[target][name].append(
                    float(roc_auc_score(y, clf.predict_proba(sc.transform(x))[:, 1]))
                )
        # Real-only Mahalanobis on all relational features.
        cols = SETS["all"]
        sc = StandardScaler().fit(r[rtr][:, cols])
        lw = LedoitWolf().fit(sc.transform(r[rtr][:, cols]))
        for target, fake in targets.items():
            idx = gte if target == "biggan" else np.arange(len(fake))
            x = np.r_[r[rte][:, cols], fake[idx][:, cols]]
            y = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
            oneclass[target].append(
                float(roc_auc_score(y, lw.mahalanobis(sc.transform(x))))
            )
    return out, oneclass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "semantic_eval.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    sup, one = {}, {}
    for s in range(3):
        print("evaluating shard", s, flush=True)
        sup[s], one[s] = run(z, s, args.limit, args.seeds)
    summary = {}
    print(f"{'target':8s} {'features':14s} {'AUROC':>8s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        summary[target] = {}
        for name in SETS:
            means = [float(np.mean(sup[s][target][name])) for s in sup]
            summary[target][name] = {
                "mean": float(np.mean(means)),
                "range": float(np.max(means) - np.min(means)),
                "shards": [
                    {"mean": means[s], "std": float(np.std(sup[s][target][name])),
                     "values": sup[s][target][name]}
                    for s in sup
                ],
            }
            print(f"{target:8s} {name:14s} {summary[target][name]['mean']:8.4f} "
                  f"{summary[target][name]['range']:8.4f}  [{', '.join(f'{x:.3f}' for x in means)}]")
        om = [float(np.mean(one[s][target])) for s in one]
        summary[target]["oneclass"] = {
            "mean": float(np.mean(om)),
            "range": float(np.max(om) - np.min(om)),
            "values": om,
        }
        print(f"{target:8s} {'oneclass':14s} {summary[target]['oneclass']['mean']:8.4f} "
              f"{summary[target]['oneclass']['range']:8.4f}  "
              f"[{', '.join(f'{x:.3f}' for x in om)}]")
    with open(args.out, "w") as f:
        json.dump({"sets": SETS, "supervised": sup, "oneclass": one,
                   "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

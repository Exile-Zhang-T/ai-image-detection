"""Bootstrap confidence intervals for the WildFake LOGO per-generator AUROCs."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bootstrap_auc(y, p, n_boot, seed):
    rng = np.random.RandomState(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    vals = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(roc_auc_score(y[idx], p[idx]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_logo_ci.json"))
    args = ap.parse_args()
    z = np.load(args.cache, allow_pickle=True)
    x = np.c_[z["l10"], z["dino"]]
    y = (z["y"] == 0).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    tr, va, te = stratified_split(groups, conditions, 0)
    out = {}
    for g in sorted(set(groups[y == 1])):
        trm = (y[tr] == 0) | (groups[tr] != g)
        vam = (y[va] == 0) | (groups[va] != g)
        tem = (y[te] == 0) | (groups[te] == g)
        sc, clf = fit(x[tr][trm], y[tr][trm], x[va][vam], y[va][vam], 0)
        p = predict(sc, clf, x[te][tem])
        yt = y[te][tem]
        out[g] = {
            "auroc": float(roc_auc_score(yt, p)),
            "ci95": bootstrap_auc(yt, p, args.bootstrap, 0),
            "n_fake": int((yt == 1).sum()),
        }
        print(g, out[g])
    vals = np.asarray([v["auroc"] for v in out.values()])
    out["_macro"] = {
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

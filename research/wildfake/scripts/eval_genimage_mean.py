"""Evaluate DINO mean tokens on the cached GenImage shards."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mean", default=os.path.join(HERE, "results", "genimage_mean_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "genimage_mean_eval.json"))
    args = ap.parse_args()
    m = np.load(args.mean, allow_pickle=True)
    out = {"same_shard": {}, "pooled": {}}
    for shard in range(3):
        rng = np.random.RandomState(shard)
        idx = rng.permutation(800)
        tr, va, te = idx[:500], idx[500:650], idx[650:]
        get = lambda s: m[f"{s}_{shard}_mean"]
        xtr = np.r_[get("real")[tr], get("biggan")[tr]]
        xva = np.r_[get("real")[va], get("biggan")[va]]
        ytr = np.r_[np.zeros(500), np.ones(500)]
        yva = np.r_[np.zeros(150), np.ones(150)]
        sc, clf = fit(xtr, ytr, xva, yva, 0)
        out["same_shard"][str(shard)] = {}
        for target in ("adm", "glide"):
            xte = np.r_[get("real")[te], get(target)]
            yte = np.r_[np.zeros(len(te)), np.ones(800)]
            out["same_shard"][str(shard)][target] = float(
                roc_auc_score(yte, predict(sc, clf, xte))
            )
    real = np.concatenate([m[f"real_{s}_mean"] for s in range(3)])
    big = np.concatenate([m[f"biggan_{s}_mean"] for s in range(3)])
    rng = np.random.RandomState(0)
    ri, bi = rng.permutation(len(real)), rng.permutation(len(big))
    rtr, rva, rte = ri[:1200], ri[1200:1500], ri[1500:]
    btr, bva = bi[:1200], bi[1200:1500]
    xtr = np.r_[real[rtr], big[btr]]
    xva = np.r_[real[rva], big[bva]]
    ytr = np.r_[np.zeros(1200), np.ones(1200)]
    yva = np.r_[np.zeros(300), np.ones(300)]
    sc, clf = fit(xtr, ytr, xva, yva, 0)
    for target in ("adm", "glide"):
        xte = np.r_[real[rte], np.concatenate([m[f"{target}_{s}_mean"] for s in range(3)])]
        yte = np.r_[np.zeros(len(rte)), np.ones(2400)]
        out["pooled"][target] = float(roc_auc_score(yte, predict(sc, clf, xte)))
    print(json.dumps(out, indent=2))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

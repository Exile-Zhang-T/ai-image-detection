"""Leak-free feature-group ablation for the patch-token classifier."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = {
    "token_norm": list(range(0, 5)),
    "covariance": list(range(5, 11)),
    "similarity": list(range(11, 20)),
    "adjacency": list(range(20, 24)),
    "cls": list(range(24, 28)),
    "local": [28],
    "all": list(range(29)),
}
GAN = ("styleGAN", "starGAN", "DF-GAN")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_feature_groups.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x = z["features"]
    runs = {}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout in GAN:
            train_gans = [g for g in GAN if g != heldout]
            trm = np.isin(np.arange(len(groups)), tr) & (
                (groups == "ffhq") | np.isin(groups, train_gans)
            )
            vam = np.isin(np.arange(len(groups)), va) & (
                (groups == "ffhq") | np.isin(groups, train_gans)
            )
            tem = np.isin(np.arange(len(groups)), te) & (
                (groups == "ffhq") | (groups == heldout)
            )
            ytr = np.isin(groups[trm], train_gans).astype(np.int64)
            yva = np.isin(groups[vam], train_gans).astype(np.int64)
            yte = (groups[tem] == heldout).astype(np.int64)
            for name, cols in GROUPS.items():
                sc, clf = fit(x[trm][:, cols], ytr, x[vam][:, cols], yva, seed)
                p = predict(sc, clf, x[tem][:, cols])
                runs.setdefault((heldout, name), []).append(
                    float(roc_auc_score(yte, p))
                )
    out = {
        g: {name: {"mean": float(np.mean(v)), "values": v}
            for (h, name), v in runs.items() if h == g}
        for g in GAN
    }
    print(json.dumps(out, indent=2))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

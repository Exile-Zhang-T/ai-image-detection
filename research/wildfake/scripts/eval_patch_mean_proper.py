"""Leak-free check: DINO mean token versus patch statistics on face GANs."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAN = ("styleGAN", "starGAN", "DF-GAN")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_mean_proper.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["row_idx"].astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_patch = z["features"]
    x_mean = z["mean_tokens"]
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]]
    spaces = {
        "patch": x_patch,
        "mean": x_mean,
        "patch+mean": np.c_[x_patch, x_mean],
        "clip": x_clip,
    }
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
            for name, x in spaces.items():
                sc, clf = fit(x[trm], ytr, x[vam], yva, seed)
                p = predict(sc, clf, x[tem])
                runs.setdefault((heldout, name), []).append(
                    float(roc_auc_score(yte, p))
                )
    out = {
        g: {
            name: {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": v}
            for (h, name), v in runs.items() if h == g
        }
        for g in GAN
    }
    print(json.dumps(out, indent=2))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

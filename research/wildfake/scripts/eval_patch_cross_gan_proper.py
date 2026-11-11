"""Leak-free cross-GAN transfer matrix for patch and CLIP features."""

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
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_cross_gan_proper.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["row_idx"].astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    spaces = {
        "patch": z["features"],
        "patch+mean": np.c_[z["features"], z["mean_tokens"]],
        "clip": np.c_[c["l10"][idx], c["dino"][idx]],
    }
    runs = {}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for train_fake in GAN:
            for test_fake in GAN:
                trm = np.isin(np.arange(len(groups)), tr) & (
                    (groups == "ffhq") | (groups == train_fake)
                )
                vam = np.isin(np.arange(len(groups)), va) & (
                    (groups == "ffhq") | (groups == train_fake)
                )
                tem = np.isin(np.arange(len(groups)), te) & (
                    (groups == "ffhq") | (groups == test_fake)
                )
                ytr = (groups[trm] == train_fake).astype(np.int64)
                yva = (groups[vam] == train_fake).astype(np.int64)
                yte = (groups[tem] == test_fake).astype(np.int64)
                for name, x in spaces.items():
                    sc, clf = fit(x[trm], ytr, x[vam], yva, seed)
                    p = predict(sc, clf, x[tem])
                    runs.setdefault((name, train_fake, test_fake), []).append(
                        float(roc_auc_score(yte, p))
                    )
    out = {}
    for name in spaces:
        out[name] = {}
        for train_fake in GAN:
            out[name][train_fake] = {
                test_fake: {
                    "mean": float(np.mean(runs[(name, train_fake, test_fake)])),
                    "std": float(np.std(runs[(name, train_fake, test_fake)])),
                }
                for test_fake in GAN
            }
        print(name, json.dumps(out[name], indent=2))
    with open(args.out, "w") as fh:
        json.dump({"matrix": out}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

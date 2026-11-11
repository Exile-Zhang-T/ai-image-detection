"""Cross-GAN transfer with matched real source for the target domain."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_content_control.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["row_idx"].astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    spaces = {
        "patch": z["features"],
        "patch+mean": np.c_[z["features"], z["mean_tokens"]],
        "mean": z["mean_tokens"],
        "clip": np.c_[c["l10"][idx], c["dino"][idx]],
    }
    pairs = {
        "face": ("styleGAN", "ffhq"),
        "star": ("starGAN", "celebahq"),
        "animal": ("DF-GAN", "afhq"),
    }
    tr, va, te = stratified_split(groups, conditions, 0)
    out = {}
    for train_name, (train_fake, train_real) in pairs.items():
        trm = np.isin(np.arange(len(groups)), tr) & (
            (groups == train_fake) | (groups == train_real)
        )
        vam = np.isin(np.arange(len(groups)), va) & (
            (groups == train_fake) | (groups == train_real)
        )
        ytr = (groups[trm] == train_fake).astype(np.int64)
        yva = (groups[vam] == train_fake).astype(np.int64)
        out[train_name] = {}
        for test_name, (test_fake, test_real) in pairs.items():
            tem = np.isin(np.arange(len(groups)), te) & (
                (groups == test_fake) | (groups == test_real)
            )
            yte = (groups[tem] == test_fake).astype(np.int64)
            out[train_name][test_name] = {}
            for name, x in spaces.items():
                sc, clf = fit(x[trm], ytr, x[vam], yva, 0)
                p = predict(sc, clf, x[tem])
                out[train_name][test_name][name] = float(roc_auc_score(yte, p))
        print(train_name, out[train_name])
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

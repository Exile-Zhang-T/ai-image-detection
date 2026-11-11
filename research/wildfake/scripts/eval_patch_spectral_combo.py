"""Leak-free patch + spectral combination screen."""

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
    ap.add_argument("--spectral", default=os.path.join(HERE, "kaggle_outputs", "wildfake_spectral.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_spectral_combo.json"))
    args = ap.parse_args()
    p = np.load(args.patch, allow_pickle=True)
    s = np.load(args.spectral, allow_pickle=True)
    g = p["group"].astype(str)
    c = p["condition"].astype(str)
    idx = p["row_idx"].astype(np.int64)
    spec = s["features"][idx]
    spaces = {
        "patch": p["features"],
        "spectral": spec,
        "patch+spectral": np.c_[p["features"], spec],
    }
    runs = {}
    for seed in range(5):
        tr, va, te = stratified_split(g, c, seed)
        for heldout in GAN:
            train_gans = [x for x in GAN if x != heldout]
            trm = np.isin(np.arange(len(g)), tr) & (
                (g == "ffhq") | np.isin(g, train_gans)
            )
            vam = np.isin(np.arange(len(g)), va) & (
                (g == "ffhq") | np.isin(g, train_gans)
            )
            tem = np.isin(np.arange(len(g)), te) & (
                (g == "ffhq") | (g == heldout)
            )
            ytr = np.isin(g[trm], train_gans).astype(np.int64)
            yva = np.isin(g[vam], train_gans).astype(np.int64)
            yte = (g[tem] == heldout).astype(np.int64)
            for name, x in spaces.items():
                sc, clf = fit(x[trm], ytr, x[vam], yva, seed)
                z = predict(sc, clf, x[tem])
                runs.setdefault((heldout, name), []).append(
                    float(roc_auc_score(yte, z))
                )
    out = {
        heldout: {
            name: {"mean": float(np.mean(v)), "values": v}
            for (h, name), v in runs.items() if h == heldout
        }
        for heldout in GAN
    }
    print(json.dumps(out, indent=2))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

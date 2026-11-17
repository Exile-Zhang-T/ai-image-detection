"""Leak-free layer-wise patch-token ablation on the three-GAN face LOGO."""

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
    ap.add_argument("--layers", default=os.path.join(HERE, "results", "wildfake_patch_layers.npz"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_layer_ablation.json"))
    args = ap.parse_args()
    z = np.load(args.layers, allow_pickle=True)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_all = z["features"]
    layers = z["layers"].tolist()
    spaces = {f"layer{L}": x_all[:, i * 29:(i + 1) * 29]
              for i, L in enumerate(layers)}
    spaces["all_layers"] = x_all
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
        heldout: {
            name: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v)),
                "values": v,
            }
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

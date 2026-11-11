"""Train a StyleGAN/FFHQ patch detector and test it on OpenFake."""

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
    ap.add_argument("--wildfake", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--openfake", default=os.path.join(HERE, "results", "openfake_patch_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "stylegan_to_openfake.json"))
    args = ap.parse_args()
    w = np.load(args.wildfake, allow_pickle=True)
    o = np.load(args.openfake, allow_pickle=True)
    g = w["group"].astype(str)
    train_mask = (g == "styleGAN") | (g == "ffhq")
    ytr = (g[train_mask] == "styleGAN").astype(np.int64)
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(ytr))
    tr, va = idx[: int(.8 * len(idx))], idx[int(.8 * len(idx)):]
    yte = o["test_y"]
    out = {}
    for name, xtr, xte in (
        ("patch", w["features"][train_mask], o["test_features"]),
        ("mean", w["mean_tokens"][train_mask], o["test_mean"]),
        ("patch+mean", np.c_[w["features"][train_mask], w["mean_tokens"][train_mask]],
         np.c_[o["test_features"], o["test_mean"]]),
    ):
        sc, clf = fit(xtr[tr], ytr[tr], xtr[va], ytr[va], 0)
        p = predict(sc, clf, xte)
        out[name] = float(roc_auc_score(yte, p))
        print(name, out[name])
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

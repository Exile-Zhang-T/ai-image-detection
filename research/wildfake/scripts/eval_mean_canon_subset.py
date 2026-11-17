"""Native-vs-canonical DINO mean-token check on the local 3,220-row subset."""

from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    z = np.load(
        os.path.join(HERE, "results", "wildfake_patch_features_corrected.npz"),
        allow_pickle=True,
    )
    zc = np.load(
        os.path.join(HERE, "results", "wildfake_patch_features_canon.npz"),
        allow_pickle=True,
    )
    c = np.load(
        os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
        allow_pickle=True,
    )
    g = z["group"].astype(str)
    cond = z["condition"].astype(str)
    y = (z["y"] == 1).astype(np.int64)
    idx = z["row_idx"].astype(np.int64)
    spaces = {
        "native_mean": z["mean_tokens"].astype(np.float32),
        "canon_mean": zc["mean_tokens"].astype(np.float32),
        "clip": np.c_[c["l10"][idx], c["dino"][idx]].astype(np.float32),
    }
    out = {}
    for heldout in ("styleGAN", "starGAN", "DF-GAN"):
        others = ["styleGAN", "starGAN", "DF-GAN"]
        others.remove(heldout)
        out[heldout] = {}
        for name, x in spaces.items():
            vals = []
            for seed in range(5):
                tr, va, te = stratified_split(g, cond, seed)
                trm = np.isin(np.arange(len(g)), tr) & (
                    (g == "ffhq") | np.isin(g, others)
                )
                vam = np.isin(np.arange(len(g)), va) & (
                    (g == "ffhq") | np.isin(g, others)
                )
                tem = np.isin(np.arange(len(g)), te) & (
                    (g == heldout) | (g == "ffhq")
                )
                ytr = np.isin(g[trm], others).astype(np.int64)
                yva = np.isin(g[vam], others).astype(np.int64)
                yte = (g[tem] == heldout).astype(np.int64)
                sc, clf = fit(x[trm], ytr, x[vam], yva, seed)
                vals.append(float(roc_auc_score(
                    yte, predict(sc, clf, x[tem])
                )))
            out[heldout][name] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": vals,
            }
    path = os.path.join(HERE, "results", "wildfake_mean_canon_subset.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()

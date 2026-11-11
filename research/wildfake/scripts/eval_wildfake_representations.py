"""Compare CLIP-only, DINO-only and concatenated representations under LOGO."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAN = {"BigGAN", "starGAN", "styleGAN", "DF-GAN", "GALIP", "GigaGAN"}
OTHER = {"VQGAN", "VQVAE", "MAGE", "MAE"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_representations.json"))
    args = ap.parse_args()
    z = np.load(args.cache, allow_pickle=True)
    y = (z["y"] == 0).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    tr, va, te = stratified_split(groups, conditions, 0)
    real_groups = sorted(set(groups[y == 0]))
    fake_groups = sorted(set(groups[y == 1]))
    reps = {
        "clip": z["l10"],
        "dino": z["dino"],
        "concat": np.c_[z["l10"], z["dino"]],
    }
    out = {}
    for name, x in reps.items():
        heldout = {}
        for g in fake_groups:
            trm = (y[tr] == 0) | (groups[tr] != g)
            vam = (y[va] == 0) | (groups[va] != g)
            tem = (y[te] == 0) | (groups[te] == g)
            sc, clf = fit(x[tr][trm], y[tr][trm], x[va][vam], y[va][vam], 0)
            p = predict(sc, clf, x[te][tem])
            heldout[g] = float(roc_auc_score(y[te][tem], p))
        gan = [v for k, v in heldout.items() if k in GAN]
        other = [v for k, v in heldout.items() if k in OTHER]
        diff = [v for k, v in heldout.items() if k not in GAN and k not in OTHER]
        out[name] = {
            "heldout": heldout,
            "macro": float(np.mean(list(heldout.values()))),
            "gan": float(np.mean(gan)),
            "diffusion": float(np.mean(diff)),
            "other": float(np.mean(other)),
            "min": min(heldout.items(), key=lambda kv: kv[1]),
        }
        print(name, "macro", round(out[name]["macro"], 4),
              "gan", round(out[name]["gan"], 4),
              "diffusion", round(out[name]["diffusion"], 4),
              "min", out[name]["min"])
    with open(args.out, "w") as fh:
        json.dump({"summary": out, "real_groups": real_groups}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

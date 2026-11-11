"""Full-data cross-GAN transfer with a fixed matched real source."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = {
    "styleGAN": "ffhq",
    "starGAN": "celebahq",
    "DF-GAN": "imagenet",
    "BigGAN": "imagenet",
    "GALIP": "imagenet",
    "GigaGAN": "imagenet",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--patch",
        default=os.path.join(
            HERE, "kaggle_outputs", "wildfake_patch_features_corrected.npz"
        ),
    )
    ap.add_argument(
        "--clip",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_full_cross_gan.json"),
    )
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["index"].astype(np.int64)
    y_real = (z["y"] == 1).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    spaces = {
        "patch": z["features"].astype(np.float32),
        "dino_mean": z["mean_tokens"].astype(np.float32),
        "clip": np.c_[c["l10"][idx], c["dino"][idx]].astype(np.float32),
    }
    fakes = sorted(REAL)
    runs = {m: {train: {test: [] for test in fakes} for train in fakes}
            for m in spaces}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for train_fake in fakes:
            source = REAL[train_fake]
            for test_fake in fakes:
                trm = (groups[tr] == train_fake) | (groups[tr] == source)
                vam = (groups[va] == train_fake) | (groups[va] == source)
                tem = (groups[te] == test_fake) | (groups[te] == source)
                for method, x in spaces.items():
                    sc, clf = fit(
                        x[tr][trm], y_real[tr][trm],
                        x[va][vam], y_real[va][vam], seed,
                    )
                    p = predict(sc, clf, x[te][tem])
                    runs[method][train_fake][test_fake].append(
                        float(roc_auc_score(y_real[te][tem], p))
                    )
                print(
                    f"seed {seed} {train_fake}->{test_fake} "
                    + " ".join(
                        f"{m}={np.mean(runs[m][train_fake][test_fake]):.3f}"
                        for m in spaces
                    ),
                    flush=True,
                )
    out = {"seeds": args.seeds, "real_source": REAL, "results": {}}
    for method, matrix in runs.items():
        out["results"][method] = {
            train: {
                test: {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "values": [float(v) for v in vals],
                }
                for test, vals in row.items()
            }
            for train, row in matrix.items()
        }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

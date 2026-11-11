"""WildFake-trained DINO/patch probes on the independent GenImage shards."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--wildfake",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument(
        "--wildfake-patch",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_patch_features.npz"),
    )
    ap.add_argument(
        "--genimage-patch",
        default=os.path.join(HERE, "results", "genimage_patch_features.npz"),
    )
    ap.add_argument(
        "--genimage-mean",
        default=os.path.join(HERE, "results", "genimage_mean_features.npz"),
    )
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_to_genimage.json"),
    )
    args = ap.parse_args()

    w = np.load(args.wildfake, allow_pickle=True)
    wp = np.load(args.wildfake_patch, allow_pickle=True)
    g = w["group"].astype(str)
    c = w["condition"].astype(str)
    y_real = (w["y"] == 1).astype(np.int64)
    means = {
        "dino_mean": wp["mean_tokens"].astype(np.float32),
        "patch_clean": np.delete(wp["features"], [20, 21], axis=1).astype(np.float32),
    }
    gm = np.load(args.genimage_mean, allow_pickle=True)
    gp = np.load(args.genimage_patch, allow_pickle=True)
    results = {}
    for name, x in means.items():
        shard_results = {}
        for heldout in ("adm", "glide"):
            for shard in range(3):
                if name == "dino_mean":
                    real = gm[f"real_{shard}_mean"]
                    fake = gm[f"{heldout}_{shard}_mean"]
                else:
                    real = gp[f"real_{shard}"]
                    fake = gp[f"{heldout}_{shard}"]
                    real = np.delete(real, [20, 21], axis=1)
                    fake = np.delete(fake, [20, 21], axis=1)
                tr, va, _ = stratified_split(g, c, 0)
                sc, clf = fit(x[tr], y_real[tr], x[va], y_real[va], 0)
                p_real = predict(sc, clf, real)
                p_fake = predict(sc, clf, fake)
                # Fit on WildFake; GenImage is entirely an external test set.
                y = np.r_[np.zeros(len(fake)), np.ones(len(real))]
                p = np.r_[p_fake, p_real]
                shard_results[f"{heldout}_{shard}"] = {
                    "auroc": float(roc_auc_score(y, p)),
                    "real_mean": float(p_real.mean()),
                    "fake_mean": float(p_fake.mean()),
                }
                print(name, heldout, shard, shard_results[f"{heldout}_{shard}"], flush=True)
        results[name] = shard_results
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"protocol": "WildFake fit; GenImage external test",
                   "results": results}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Full-data cross-GAN transfer with each side's native real source."""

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
        "--patch",
        default=os.path.join(
            HERE, "kaggle_outputs", "wildfake_patch_features_corrected.npz"
        ),
    )
    ap.add_argument(
        "--clip",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_full_cross_source.json"),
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
    pairs = (
        ("styleGAN", "ffhq", "starGAN", "celebahq"),
        ("starGAN", "celebahq", "styleGAN", "ffhq"),
    )
    runs = {m: {f"{a}/{b}->{d}/{e}": [] for a, b, d, e in pairs}
            for m in spaces}
    source_runs = {m: {"ffhq": [], "celebahq": []} for m in spaces}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for train_f, train_r, test_f, test_r in pairs:
            trm = np.isin(np.arange(len(y_real)), tr) & (
                (groups == train_f) | (groups == train_r)
            )
            vam = np.isin(np.arange(len(y_real)), va) & (
                (groups == train_f) | (groups == train_r)
            )
            tem = np.isin(np.arange(len(y_real)), te) & (
                (groups == test_f) | (groups == test_r)
            )
            ytr = (groups[trm] == train_r).astype(np.int64)
            yva = (groups[vam] == train_r).astype(np.int64)
            yte = (groups[tem] == test_r).astype(np.int64)
            for method, x in spaces.items():
                sc, clf = fit(x[trm], ytr, x[vam], yva, seed)
                p = predict(sc, clf, x[tem])
                runs[method][
                    f"{train_f}/{train_r}->{test_f}/{test_r}"
                ].append(float(roc_auc_score(yte, p)))
        # Real-only source classifier, tested on each GAN vs its native source.
        for real_name, fake_name in (("ffhq", "styleGAN"),
                                     ("celebahq", "starGAN")):
            trm = np.isin(np.arange(len(y_real)), tr) & (y_real == 1) & (
                (groups == "ffhq") | (groups == "celebahq")
            )
            vam = np.isin(np.arange(len(y_real)), va) & (y_real == 1) & (
                (groups == "ffhq") | (groups == "celebahq")
            )
            tem = np.isin(np.arange(len(y_real)), te) & (
                (groups == fake_name) | (groups == real_name)
            )
            ysrc_tr = (groups[trm] == real_name).astype(np.int64)
            ysrc_va = (groups[vam] == real_name).astype(np.int64)
            yte = (groups[tem] == real_name).astype(np.int64)
            for method, x in spaces.items():
                sc, clf = fit(x[trm], ysrc_tr, x[vam], ysrc_va, seed)
                p = predict(sc, clf, x[tem])
                source_runs[method][real_name].append(
                    float(roc_auc_score(yte, p))
                )
    out = {"seeds": args.seeds, "results": {}, "real_only_source_control": {}}
    for method, rows in runs.items():
        out["results"][method] = {
            name: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": [float(v) for v in vals],
            }
            for name, vals in rows.items()
        }
        out["real_only_source_control"][method] = {
            name: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": [float(v) for v in vals],
            }
            for name, vals in source_runs[method].items()
        }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    for method, rows in out["results"].items():
        print(method, {k: round(v["mean"], 3) for k, v in rows.items()})
    print("source control", {
        method: {k: round(v["mean"], 3)
                 for k, v in rows.items()}
        for method, rows in out["real_only_source_control"].items()
    })
    print("wrote", args.out)


if __name__ == "__main__":
    main()

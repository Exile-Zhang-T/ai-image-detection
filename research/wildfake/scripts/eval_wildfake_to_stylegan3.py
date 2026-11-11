"""WildFake-trained CLIP/DINO probes on the independent StyleGAN3 faces."""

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
        default=os.path.join(
            HERE, "kaggle_outputs", "wildfake_patch_features_corrected.npz"
        ),
    )
    ap.add_argument(
        "--stylegan3",
        default=os.path.join(HERE, "results", "stylegan3_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_to_stylegan3.json"),
    )
    args = ap.parse_args()
    w = np.load(args.wildfake, allow_pickle=True)
    wp = np.load(args.wildfake_patch, allow_pickle=True)
    s = np.load(args.stylegan3, allow_pickle=True)
    groups = w["group"].astype(str)
    conditions = w["condition"].astype(str)
    y_tr = (w["y"] == 1).astype(np.int64)
    x_clip = np.c_[w["l10"], w["dino"]].astype(np.float32)
    x_mean = wp["mean_tokens"].astype(np.float32)
    x_clip_s = np.c_[s["l10"], s["dino"]].astype(np.float32)
    x_mean_s = s["mean_tokens"].astype(np.float32)
    y_te = s["y"].astype(np.int64)
    out = {"protocol": {
        "train": "WildFake 30k",
        "test": "10000 Real vs Fake Faces StyleGAN3",
        "n_test": int(len(y_te)),
        "n_real": int((y_te == 1).sum()),
        "n_fake": int((y_te == 0).sum()),
        "seeds": args.seeds,
    }, "results": {}, "in_domain": {}}
    for seed in range(args.seeds):
        tr, va, _ = stratified_split(groups, conditions, seed)
        preds = {}
        for name, xtr, xte in (
            ("clip", x_clip, x_clip_s),
            ("dino_mean", x_mean, x_mean_s),
        ):
            sc, clf = fit(xtr[tr], y_tr[tr], xtr[va], y_tr[va], seed)
            preds[name] = predict(sc, clf, xte)
        preds["fusion"] = 0.5 * (preds["clip"] + preds["dino_mean"])
        for name, p in preds.items():
            out["results"].setdefault(name, []).append({
                "seed": seed,
                "auroc": float(roc_auc_score(y_te, p)),
                "real_mean": float(p[y_te == 1].mean()),
                "fake_mean": float(p[y_te == 0].mean()),
            })
            print(name, seed, out["results"][name][-1], flush=True)
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(y_te))
        n_te = int(0.2 * len(perm))
        n_va = int(0.15 * len(perm))
        te_i = perm[:n_te]
        va_i = perm[n_te:n_te + n_va]
        tr_i = perm[n_te + n_va:]
        in_preds = {}
        for name, x in (("clip", x_clip_s), ("dino_mean", x_mean_s)):
            sc, clf = fit(x[tr_i], y_te[tr_i], x[va_i], y_te[va_i], seed)
            in_preds[name] = predict(sc, clf, x[te_i])
        in_preds["fusion"] = 0.5 * (in_preds["clip"] + in_preds["dino_mean"])
        for name, p in in_preds.items():
            out["in_domain"].setdefault(name, []).append({
                "seed": seed,
                "auroc": float(roc_auc_score(y_te[te_i], p)),
            })
    out["summary"] = {
        name: {
            "auroc_mean": float(np.mean([r["auroc"] for r in rows])),
            "auroc_std": float(np.std([r["auroc"] for r in rows])),
        }
        for name, rows in out["results"].items()
    }
    out["summary"]["in_domain"] = {
        name: {
            "auroc_mean": float(np.mean([r["auroc"] for r in rows])),
            "auroc_std": float(np.std([r["auroc"] for r in rows])),
        }
        for name, rows in out["in_domain"].items()
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(out["summary"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()

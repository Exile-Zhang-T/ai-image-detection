"""Leave-one-condition-out checks on the full WildFake cache."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--patch",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_patch_features_corrected.npz"),
    )
    ap.add_argument(
        "--clip",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_full_condition_holdout.json"),
    )
    args = ap.parse_args()

    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["index"].astype(np.int64)
    y_real = (z["y"] == 1).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_patch = z["features"].astype(np.float32)
    x_mean = z["mean_tokens"].astype(np.float32)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]].astype(np.float32)
    pairs = (
        ("styleGAN", "ffhq"),
        ("starGAN", "celebahq"),
        ("DF-GAN", "imagenet"),
        ("BigGAN", "imagenet"),
    )
    methods = {
        "patch": x_patch,
        "dino_mean": x_mean,
        "clip": x_clip,
    }
    methods["mean_clip_0.5"] = None
    result = {f"{fake}/{real}": {} for fake, real in pairs}
    for seed in range(args.seeds):
        for fake, real in pairs:
            name = f"{fake}/{real}"
            base = (groups == fake) | (groups == real)
            for method, x in methods.items():
                vals = {}
                for cond in sorted(set(conditions[base])):
                    trm = base & (conditions != cond)
                    tem = base & (conditions == cond)
                    rng = np.random.RandomState(seed)
                    tr_idx = np.flatnonzero(trm)
                    rng.shuffle(tr_idx)
                    n_val = max(1, int(0.2 * len(tr_idx)))
                    va_idx, fit_idx = tr_idx[:n_val], tr_idx[n_val:]
                    y_fit = y_real[fit_idx]
                    y_va = y_real[va_idx]
                    if method == "mean_clip_0.5":
                        sc, clf = fit(
                            x_mean[fit_idx], y_fit, x_mean[va_idx], y_va, seed
                        )
                        pm = predict(sc, clf, x_mean[tem])
                        sc, clf = fit(
                            x_clip[fit_idx], y_fit, x_clip[va_idx], y_va, seed
                        )
                        pc = predict(sc, clf, x_clip[tem])
                        p = 0.5 * pm + 0.5 * pc
                    else:
                        sc, clf = fit(x[fit_idx], y_fit, x[va_idx], y_va, seed)
                        p = predict(sc, clf, x[tem])
                    vals[cond] = float(roc_auc_score(y_real[tem], p))
                row = {
                    "mean": float(np.mean(list(vals.values()))),
                    "min": float(np.min(list(vals.values()))),
                    "max": float(np.max(list(vals.values()))),
                    "per_condition": vals,
                }
                result[name].setdefault(method, []).append(row)
                print(name, seed, method, round(row["mean"], 3),
                      "min", round(row["min"], 3), flush=True)
    out = {"seeds": args.seeds, "results": {}}
    for pair, methods_out in result.items():
        out["results"][pair] = {}
        for method, rows in methods_out.items():
            out["results"][pair][method] = {
                "mean": float(np.mean([r["mean"] for r in rows])),
                "std": float(np.std([r["mean"] for r in rows])),
                "min": float(np.min([r["min"] for r in rows])),
                "per_condition": {
                    cond: float(np.mean([
                        r["per_condition"][cond] for r in rows
                    ]))
                    for cond in rows[0]["per_condition"]
                },
            }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

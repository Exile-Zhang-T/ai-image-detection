"""Unseen-generator plus held-out-condition check on the full WildFake cache."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split
from eval_wildfake_patch_full_multiseed import macro, nearest_real_source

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
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_full_logo_condition.json"),
    )
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["index"].astype(np.int64)
    y_real = (z["y"] == 1).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_mean = z["mean_tokens"].astype(np.float32)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]].astype(np.float32)
    fake_names = sorted(set(groups[y_real == 0]))
    tr0, _, _ = stratified_split(groups, conditions, 0)
    source_map = nearest_real_source(x_clip, y_real, groups, tr0)
    methods = ("mean", "clip", "fusion", "source_only_clip")
    runs = {m: {g: [] for g in fake_names} for m in methods}
    condition_rows = {}
    for seed in range(args.seeds):
        for heldout in fake_names:
            source = source_map[heldout]
            base = ((y_real == 0) & (groups != heldout)) | (
                (y_real == 1) & (groups == source)
            )
            vals = {m: [] for m in methods}
            for cond in sorted(set(conditions[base])):
                trainable = base & (conditions != cond)
                testable = (groups == source) | (
                    (groups == heldout) & (conditions == cond)
                )
                testable &= conditions == cond
                tr_idx = np.flatnonzero(trainable)
                rng = np.random.RandomState(seed)
                rng.shuffle(tr_idx)
                n_val = max(2, int(0.2 * len(tr_idx)))
                va_idx, fit_idx = tr_idx[:n_val], tr_idx[n_val:]
                yfit, yva = y_real[fit_idx], y_real[va_idx]
                if len(set(yfit)) < 2 or len(set(yva)) < 2:
                    continue
                te_idx = np.flatnonzero(testable)
                yte = y_real[te_idx]
                sc, clf = fit(x_mean[fit_idx], yfit, x_mean[va_idx], yva, seed)
                pm = predict(sc, clf, x_mean[te_idx])
                sc, clf = fit(x_clip[fit_idx], yfit, x_clip[va_idx], yva, seed)
                pc = predict(sc, clf, x_clip[te_idx])
                vals["mean"].append(float(roc_auc_score(yte, pm)))
                vals["clip"].append(float(roc_auc_score(yte, pc)))
                vals["fusion"].append(
                    float(roc_auc_score(yte, 0.5 * (pm + pc)))
                )
                src_train = (y_real == 1) & (conditions != cond)
                src_idx = np.flatnonzero(src_train)
                rng.shuffle(src_idx)
                src_n_val = max(2, int(0.2 * len(src_idx)))
                src_va, src_fit = src_idx[:src_n_val], src_idx[src_n_val:]
                ysrc_fit = (groups[src_fit] == source).astype(np.int64)
                ysrc_va = (groups[src_va] == source).astype(np.int64)
                if len(set(ysrc_fit)) == 2 and len(set(ysrc_va)) == 2:
                    sc, clf = fit(
                        x_clip[src_fit], ysrc_fit,
                        x_clip[src_va], ysrc_va, seed,
                    )
                    vals["source_only_clip"].append(
                        float(roc_auc_score(yte, predict(sc, clf, x_clip[te_idx])))
                    )
            condition_rows[f"{seed}/{heldout}"] = {
                m: float(np.mean(v)) for m, v in vals.items()
            }
            for method in methods:
                runs[method][heldout].append(np.mean(vals[method]))
            print(heldout, {m: round(np.mean(vals[m]), 3) for m in methods},
                  flush=True)
    out = {"seeds": args.seeds, "source_map": source_map,
           "condition_rows": condition_rows, "results": {}}
    for method, per in runs.items():
        out["results"][method] = {
            g: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v)),
                "values": [float(x) for x in v],
            }
            for g, v in per.items()
        }
        out["results"][method]["_macro"] = macro({
            g: out["results"][method][g]["mean"] for g in fake_names
        })
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    for method in methods:
        print(method, out["results"][method]["_macro"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()

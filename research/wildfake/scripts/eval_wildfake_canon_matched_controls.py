"""Matched-source controls for the completed canonical mean cache."""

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
        "--canon",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_dino_canon_mean.npz"),
    )
    ap.add_argument(
        "--clip",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_canon_matched_controls.json"),
    )
    args = ap.parse_args()
    z = np.load(args.canon, allow_pickle=True)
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
    methods = ("canon_mean", "clip", "fusion")
    runs = {m: {g: [] for g in fake_names} for m in methods}
    source_runs = {m: {g: [] for g in fake_names} for m in methods}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout in fake_names:
            source = source_map[heldout]
            trm = (y_real[tr] == 1) | (groups[tr] != heldout)
            vam = (y_real[va] == 1) | (groups[va] != heldout)
            tem = (y_real[te] == 1) | (groups[te] == heldout)
            tr_idx, va_idx, te_idx = tr[trm], va[vam], te[tem]
            matched = (
                (groups[te_idx] == heldout) | (groups[te_idx] == source)
            )
            preds = {}
            for name, x in (("canon_mean", x_mean), ("clip", x_clip)):
                sc, clf = fit(x[tr_idx], y_real[tr_idx],
                              x[va_idx], y_real[va_idx], seed)
                preds[name] = predict(sc, clf, x[te_idx])
            preds["fusion"] = 0.5 * (preds["canon_mean"] + preds["clip"])
            for name, p in preds.items():
                runs[name][heldout].append(
                    float(roc_auc_score(y_real[te_idx][matched], p[matched]))
                )
            src_tr = (y_real[tr] == 1)
            src_va = (y_real[va] == 1)
            ys_tr = (groups[tr][src_tr] == source).astype(np.int64)
            ys_va = (groups[va][src_va] == source).astype(np.int64)
            src_preds = {}
            for name, x in (("canon_mean", x_mean), ("clip", x_clip)):
                sc, clf = fit(x[tr][src_tr], ys_tr,
                              x[va][src_va], ys_va, seed)
                p = predict(sc, clf, x[te_idx])
                src_preds[name] = p
                source_runs[name][heldout].append(
                    float(roc_auc_score(y_real[te_idx][matched], p[matched]))
                )
            source_runs["fusion"][heldout].append(
                float(roc_auc_score(
                    y_real[te_idx][matched],
                    0.5 * (src_preds["canon_mean"] + src_preds["clip"])[matched],
                ))
            )
        print("seed", seed, flush=True)
    out = {"seeds": args.seeds, "source_map": source_map,
           "matched_fake_vs_real": {}, "source_control": {}}
    for target, source in ((runs, False), (source_runs, True)):
        key = "source_control" if source else "matched_fake_vs_real"
        for name in methods:
            rows = target[name]
            out[key][name] = {
                g: {
                    "mean": float(np.nanmean(v)),
                    "std": float(np.nanstd(v)),
                    "values": [float(x) for x in v],
                }
                for g, v in rows.items()
            }
            out[key][name]["_macro"] = macro({
                g: out[key][name][g]["mean"] for g in fake_names
            })
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("matched", {
        k: v["_macro"] for k, v in out["matched_fake_vs_real"].items()
    })
    print("source", {
        k: v["_macro"] for k, v in out["source_control"].items()
    })
    print("wrote", args.out)


if __name__ == "__main__":
    main()

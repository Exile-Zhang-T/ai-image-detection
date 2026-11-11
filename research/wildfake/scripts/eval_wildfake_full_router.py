"""Validation-selected mean/CLIP disagreement routing on full WildFake."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split
from eval_wildfake_patch_full_multiseed import macro, nearest_real_source

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def selected_disagreement(pm, pc, t):
    return np.where(np.abs(pm - pc) > t, pc, 0.5 * (pm + pc))


def selected_confidence(pm, pc):
    return np.where(
        np.abs(pm - 0.5) >= np.abs(pc - 0.5), pm, pc
    )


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
        default=os.path.join(HERE, "results", "wildfake_full_router.json"),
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
    methods = ("mean", "clip", "average", "disagree_clip", "confidence")
    runs = {
        protocol: {m: {g: [] for g in fake_names} for m in methods}
        for protocol in ("all_real", "matched_real")
    }
    thresholds = {}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout in fake_names:
            trm = (y_real[tr] == 1) | (groups[tr] != heldout)
            vam = (y_real[va] == 1) | (groups[va] != heldout)
            tem = (y_real[te] == 1) | (groups[te] == heldout)
            tr_idx, va_idx, te_idx = tr[trm], va[vam], te[tem]
            sc, clf = fit(x_mean[tr_idx], y_real[tr_idx],
                          x_mean[va_idx], y_real[va_idx], seed)
            pm_va = predict(sc, clf, x_mean[va_idx])
            pm_te = predict(sc, clf, x_mean[te_idx])
            sc, clf = fit(x_clip[tr_idx], y_real[tr_idx],
                          x_clip[va_idx], y_real[va_idx], seed)
            pc_va = predict(sc, clf, x_clip[va_idx])
            pc_te = predict(sc, clf, x_clip[te_idx])

            grid = np.r_[np.linspace(0.0, 0.8, 17), 1.01]
            best_t, best_auc = 0.0, -1.0
            for t in grid:
                pv = selected_disagreement(pm_va, pc_va, float(t))
                auc = float(roc_auc_score(y_real[va_idx], pv))
                if auc > best_auc:
                    best_auc, best_t = auc, float(t)
            thresholds[f"{seed}/{heldout}"] = best_t

            preds = {
                "mean": pm_te,
                "clip": pc_te,
                "average": 0.5 * (pm_te + pc_te),
                "disagree_clip": selected_disagreement(pm_te, pc_te, best_t),
                "confidence": selected_confidence(pm_te, pc_te),
            }
            matched = source_map[heldout]
            masks = {
                "all_real": np.ones(len(te_idx), dtype=bool),
                "matched_real": (groups[te_idx] == heldout) | (
                    groups[te_idx] == matched
                ),
            }
            for protocol, mask in masks.items():
                for method, p in preds.items():
                    runs[protocol][method][heldout].append(
                        float(roc_auc_score(y_real[te_idx][mask], p[mask]))
                    )
            print(
                f"seed {seed} {heldout:28s} t={best_t:.2f}"
                f" avg={runs['all_real']['average'][heldout][-1]:.3f}"
                f" route={runs['all_real']['disagree_clip'][heldout][-1]:.3f}",
                flush=True,
            )
    out = {"seeds": args.seeds, "thresholds": thresholds, "results": {}}
    for protocol in ("all_real", "matched_real"):
        out["results"][protocol] = {}
        for method in methods:
            out["results"][protocol][method] = {
                g: {
                    "mean": float(np.mean(v)),
                    "std": float(np.std(v)),
                    "values": [float(x) for x in v],
                }
                for g, v in runs[protocol][method].items()
            }
            out["results"][protocol][method]["_macro"] = macro({
                g: out["results"][protocol][method][g]["mean"]
                for g in fake_names
            })
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    for protocol in ("all_real", "matched_real"):
        print("\n", protocol)
        for method in methods:
            print(method, out["results"][protocol][method]["_macro"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()

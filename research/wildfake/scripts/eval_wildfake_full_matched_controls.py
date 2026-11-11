"""Source-matched WildFake controls for the full 30k cache."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split
from eval_wildfake_patch_full_multiseed import (
    macro,
    nearest_real_source,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ("patch", "dino_mean", "clip", "mean_clip_0.5")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--patch",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_patch_features.npz"),
    )
    ap.add_argument(
        "--clip",
        default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"),
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_full_matched_controls.json"),
    )
    args = ap.parse_args()

    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["index"].astype(np.int64)
    if not (idx.min() == 0 and idx.max() == len(c["y"]) - 1):
        raise ValueError("patch index is not the full CLIP range")
    for key in ("group", "condition", "y"):
        if not np.array_equal(c[key][idx], z[key]):
            raise ValueError(f"patch and CLIP {key} do not align")

    y = (z["y"] == 1).astype(np.int64)  # 0=fake, 1=real
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_patch = z["features"].astype(np.float32)
    x_mean = z["mean_tokens"].astype(np.float32)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]].astype(np.float32)
    fake_names = sorted(set(groups[y == 0]))
    real_names = sorted(set(groups[y == 1]))
    tr0, _, _ = stratified_split(groups, conditions, 0)
    source_map = nearest_real_source(x_clip, y, groups, tr0)
    print("nearest source", json.dumps(source_map, sort_keys=True), flush=True)

    runs = {m: {g: [] for g in fake_names} for m in METHODS}
    source_runs = {m: {g: [] for g in fake_names} for m in METHODS}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout in fake_names:
            matched = source_map[heldout]
            real_train = (groups == matched) & (y == 1)
            fake_train = (y == 0) & (groups != heldout)
            tr_mask = np.isin(np.arange(len(y)), tr) & (real_train | fake_train)
            va_mask = np.isin(np.arange(len(y)), va) & (real_train | fake_train)
            te_mask = np.isin(np.arange(len(y)), te) & (
                (groups == heldout) | (groups == matched)
            )
            ytr = y[tr_mask]
            yva = y[va_mask]
            yte = y[te_mask]
            preds = {}
            for name, x in (
                ("patch", x_patch),
                ("dino_mean", x_mean),
                ("clip", x_clip),
            ):
                sc, clf = fit(x[tr_mask], ytr, x[va_mask], yva, seed)
                preds[name] = predict(sc, clf, x[te_mask])
            preds["mean_clip_0.5"] = 0.5 * preds["dino_mean"] + 0.5 * preds["clip"]
            for name, p in preds.items():
                runs[name][heldout].append(float(roc_auc_score(yte, p)))

            # Real-only source control: train on matched real vs other real,
            # then apply it to heldout fakes vs matched real.
            other_real = (y == 1) & (groups != matched)
            src_tr = np.isin(np.arange(len(y)), tr) & (
                (groups == matched) | other_real
            )
            src_va = np.isin(np.arange(len(y)), va) & (
                (groups == matched) | other_real
            )
            ys_tr = (groups[src_tr] == matched).astype(np.int64)
            ys_va = (groups[src_va] == matched).astype(np.int64)
            source_preds = {}
            for name, x in (
                ("patch", x_patch),
                ("dino_mean", x_mean),
                ("clip", x_clip),
            ):
                sc, clf = fit(x[src_tr], ys_tr, x[src_va], ys_va, seed)
                source_preds[name] = predict(sc, clf, x[te_mask])
            source_preds["mean_clip_0.5"] = (
                0.5 * source_preds["dino_mean"] + 0.5 * source_preds["clip"]
            )
            for name, p in source_preds.items():
                source_runs[name][heldout].append(
                    float(roc_auc_score(yte, p))
                )
            print(
                f"seed {seed} {heldout:28s} source={matched:10s}"
                f" patch={runs['patch'][heldout][-1]:.3f}"
                f" mean={runs['dino_mean'][heldout][-1]:.3f}"
                f" clip={runs['clip'][heldout][-1]:.3f}"
                f" source_clip={source_runs['clip'][heldout][-1]:.3f}",
                flush=True,
            )

    out = {
        "protocol": {
            "seeds": args.seeds,
            "source_map": source_map,
            "train": "all fakes except heldout + matched real only",
            "test": "heldout fake vs matched real",
        },
        "matched_fake_vs_real": {},
        "real_only_source_control": {},
    }
    for group_name, target in (
        ("matched_fake_vs_real", runs),
        ("real_only_source_control", source_runs),
    ):
        for method in METHODS:
            out[group_name][method] = {
                g: {
                    "mean": float(np.mean(v)),
                    "std": float(np.std(v)),
                    "values": [float(x) for x in v],
                }
                for g, v in target[method].items()
            }
            out[group_name][method]["_macro"] = macro({
                g: out[group_name][method][g]["mean"] for g in fake_names
            })
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    for group_name in ("matched_fake_vs_real", "real_only_source_control"):
        print("\n", group_name)
        for method in METHODS:
            print(method, out[group_name][method]["_macro"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Source-conditioned mean/CLIP routing with validation-only choices."""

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
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_full_source_router.json"),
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
    source_of_group = {g: g for g in sorted(set(groups[y_real == 1]))}
    source_of_group.update(source_map)
    methods = ("mean", "clip", "average", "source_route")
    runs = {p: {m: {g: [] for g in fake_names} for m in methods}
            for p in ("all_real", "matched_real")}
    choices = {}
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
            src_va = np.asarray([
                source_of_group.get(g, "other") for g in groups[va_idx]
            ])
            src_te = np.asarray([
                source_of_group.get(g, "other") for g in groups[te_idx]
            ])
            choice = {}
            for source in sorted(set(src_te)):
                vm = src_va == source
                if vm.sum() < 2 or len(set(y_real[va_idx][vm])) < 2:
                    choice[source] = "average"
                    continue
                candidates = {
                    "mean": pm_va[vm],
                    "clip": pc_va[vm],
                    "average": 0.5 * (pm_va[vm] + pc_va[vm]),
                }
                choice[source] = max(
                    candidates,
                    key=lambda name: roc_auc_score(
                        y_real[va_idx][vm], candidates[name]
                    ),
                )
            route = np.choose(
                np.asarray([
                    {"mean": 0, "clip": 1, "average": 2}[choice.get(s, "average")]
                    for s in src_te
                ]),
                np.stack([pm_te, pc_te, 0.5 * (pm_te + pc_te)]),
            )
            preds = {
                "mean": pm_te,
                "clip": pc_te,
                "average": 0.5 * (pm_te + pc_te),
                "source_route": route,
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
            choices[f"{seed}/{heldout}"] = choice
            print(
                f"seed {seed} {heldout:28s} choice={choice}"
                f" route={runs['all_real']['source_route'][heldout][-1]:.3f}",
                flush=True,
            )
    out = {"seeds": args.seeds, "source_map": source_map,
           "choices": choices, "results": {}}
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
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    for protocol in ("all_real", "matched_real"):
        print("\n", protocol)
        for method in methods:
            print(method, out["results"][protocol][method]["_macro"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()

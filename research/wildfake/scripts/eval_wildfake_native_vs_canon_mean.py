"""Compare native and canonical DINO mean-token probes on WildFake."""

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
        "--native",
        default=os.path.join(
            HERE, "kaggle_outputs", "wildfake_patch_features_corrected.npz"
        ),
    )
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
        default=os.path.join(HERE, "results", "wildfake_native_vs_canon_mean.json"),
    )
    args = ap.parse_args()
    z = np.load(args.native, allow_pickle=True)
    zc = np.load(args.canon, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["index"].astype(np.int64)
    if not np.array_equal(zc["index"], idx):
        raise ValueError("canonical mean rows are not aligned")
    y_real = (z["y"] == 1).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_native = z["mean_tokens"].astype(np.float32)
    x_canon = zc["mean_tokens"].astype(np.float32)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]].astype(np.float32)
    fake_names = sorted(set(groups[y_real == 0]))
    tr0, _, _ = stratified_split(groups, conditions, 0)
    source_map = nearest_real_source(x_clip, y_real, groups, tr0)
    methods = ("native_mean", "canon_mean", "clip", "native_fusion", "canon_fusion")
    runs = {
        p: {m: {g: [] for g in fake_names} for m in methods}
        for p in ("all_real", "matched_real")
    }
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout in fake_names:
            trm = (y_real[tr] == 1) | (groups[tr] != heldout)
            vam = (y_real[va] == 1) | (groups[va] != heldout)
            tem = (y_real[te] == 1) | (groups[te] == heldout)
            sc, clf = fit(x_native[tr[trm]], y_real[tr[trm]],
                          x_native[va[vam]], y_real[va[vam]], seed)
            pn = predict(sc, clf, x_native[te[tem]])
            sc, clf = fit(x_canon[tr[trm]], y_real[tr[trm]],
                          x_canon[va[vam]], y_real[va[vam]], seed)
            pc = predict(sc, clf, x_canon[te[tem]])
            sc, clf = fit(x_clip[tr[trm]], y_real[tr[trm]],
                          x_clip[va[vam]], y_real[va[vam]], seed)
            pclip = predict(sc, clf, x_clip[te[tem]])
            preds = {
                "native_mean": pn,
                "canon_mean": pc,
                "clip": pclip,
                "native_fusion": 0.5 * (pn + pclip),
                "canon_fusion": 0.5 * (pc + pclip),
            }
            matched = source_map[heldout]
            masks = {
                "all_real": np.ones(len(te[tem]), dtype=bool),
                "matched_real": (
                    (groups[te[tem]] == heldout) | (groups[te[tem]] == matched)
                ),
            }
            for protocol, mask in masks.items():
                for method, p in preds.items():
                    runs[protocol][method][heldout].append(
                        float(roc_auc_score(y_real[te[tem]][mask], p[mask]))
                    )
        print("seed", seed, flush=True)
    out = {"seeds": args.seeds, "results": {}}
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

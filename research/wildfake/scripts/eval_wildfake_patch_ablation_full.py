"""Feature-family ablation for the corrected full WildFake patch cache."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split
from eval_wildfake_patch_full_multiseed import macro

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--patch",
        default=os.path.join(
            HERE, "kaggle_outputs", "wildfake_patch_features_corrected.npz"
        ),
    )
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=os.path.join(HERE, "results", "wildfake_patch_ablation_full.json"),
    )
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    y_real = (z["y"] == 1).astype(np.int64)
    x = z["features"].astype(np.float32)
    fake_names = sorted(set(groups[y_real == 0]))
    sets = {
        "norm1": x[:, [0]],
        "top4": x[:, [0, 5, 9, 12]],
        "no_svd": x[:, :5],
        "no_sim": np.c_[x[:, :11], x[:, 20:]],
        "all29": x,
    }
    runs = {name: {g: [] for g in fake_names} for name in sets}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout in fake_names:
            tr_mask = (y_real[tr] == 1) | (groups[tr] != heldout)
            va_mask = (y_real[va] == 1) | (groups[va] != heldout)
            te_mask = (y_real[te] == 1) | (groups[te] == heldout)
            for name, xx in sets.items():
                sc, clf = fit(
                    xx[tr][tr_mask], y_real[tr][tr_mask],
                    xx[va][va_mask], y_real[va][va_mask], seed,
                )
                p = predict(sc, clf, xx[te][te_mask])
                runs[name][heldout].append(
                    float(roc_auc_score(y_real[te][te_mask], p))
                )
    out = {"seeds": args.seeds, "results": {}}
    for name, per in runs.items():
        means = {g: float(np.mean(v)) for g, v in per.items()}
        out["results"][name] = {
            "per_generator": means,
            "summary": macro(means),
        }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    for name, row in out["results"].items():
        print(name, row["summary"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()

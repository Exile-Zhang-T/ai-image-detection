"""Test whether cross-generator transfer is predicted by shift alignment.

For a frozen feature f, define delta_g = mean(f | generator g) - mean(f | real).
If generator signatures share a direction, cos(delta_g, delta_h) should predict
how well a detector trained on g transfers to h.

We also evaluate a parameter-light direction classifier
    score(x) = <f(x) - mean_real, delta_g> / ||delta_g||
which uses no discriminative training at all.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


def bootstrap_auc(y, s, n=500, seed=0):
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n):
        idx = rng.randint(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_canon128.npz"))
    ap.add_argument("--feature", default="global")
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "shift_analysis.json"))
    args = ap.parse_args()

    z = np.load(args.cache)
    gens = [k.split("_")[0] for k in z.files if k.endswith("_" + args.feature)]
    gens = sorted(set(gens))
    print("feature:", args.feature, "| sources:", gens)

    rng = np.random.RandomState(1)
    real = z["real_" + args.feature]
    ri = rng.permutation(len(real))
    fit_i, eval_i = ri[: len(ri) // 2], ri[len(ri) // 2:]
    mean_real = real[fit_i].mean(0)
    real_eval = real[eval_i]

    deltas, halves = {}, {}
    for g in gens:
        if g == "real":
            continue
        X = z[g + "_" + args.feature]
        idx = rng.permutation(len(X))
        halves[g] = (idx[: len(idx) // 2], idx[len(idx) // 2:])
        deltas[g] = X[halves[g][0]].mean(0) - mean_real

    print("\n=== pairwise cosine between shift directions ===")
    names = sorted(deltas)
    print("        " + "".join(f"{n:>10s}" for n in names))
    cos_mat = {}
    for a in names:
        row = f"{a:8s}"
        for b in names:
            c = float(unit(deltas[a]) @ unit(deltas[b]))
            cos_mat[f"{a}|{b}"] = c
            row += f"{c:10.3f}"
        print(row)

    print("\n=== direction classifier (no training), held-out halves ===")
    rows = []
    for g in names:
        X = z[g + "_" + args.feature][halves[g][1]]
        y = np.concatenate([np.zeros(len(real_eval)), np.ones(len(X))])
        s = np.concatenate([
            (real_eval - mean_real) @ unit(deltas[g]),
            (X - mean_real) @ unit(deltas[g]),
        ])
        auc = float(roc_auc_score(y, s))
        lo, hi = bootstrap_auc(y, s)
        rows.append({"generator": g, "auc": auc, "ci_low": lo, "ci_high": hi})
        print(f"{g:8s} AUROC={auc:.4f}  95% CI [{lo:.3f}, {hi:.3f}]")

    print("\n=== zero-training transfer: direction from row, evaluated on column ===")
    print("        " + "".join(f"{n:>10s}" for n in names))
    transfer = {}
    for src in names:
        d = unit(deltas[src])
        row = f"{src:8s}"
        for tgt in names:
            X = z[tgt + "_" + args.feature][halves[tgt][1]]
            y = np.concatenate([np.zeros(len(real_eval)), np.ones(len(X))])
            s = np.concatenate([(real_eval - mean_real) @ d, (X - mean_real) @ d])
            auc = float(roc_auc_score(y, s))
            transfer[f"{src}|{tgt}"] = auc
            row += f"{auc:10.3f}"
        print(row)

    out = {"feature": args.feature, "cosine": cos_mat,
           "oracle_direction": rows, "transfer": transfer}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

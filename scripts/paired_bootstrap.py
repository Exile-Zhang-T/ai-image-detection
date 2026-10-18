"""Paired bootstrap tests for the key comparisons.

Same test samples, two systems; resample test indices with replacement and
measure the AUROC difference. Reports a 95% CI and a one-sided p-value for the
hypothesis that the second system is better.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fit_scores(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def paired(y, s1, s2, n_boot=2000, seed=0):
    rng = np.random.RandomState(seed)
    d0 = roc_auc_score(y, s2) - roc_auc_score(y, s1)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(set(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s2[idx]) - roc_auc_score(y[idx], s1[idx]))
    vals = np.asarray(vals)
    return d0, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float((vals <= 0).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_clip_layers_fine.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    z = np.load(args.cache)
    n = {s: len(z["real_y"]) if s == "real" else len(z[f"{s}_l8"]) for s in ["real", "biggan", "adm", "glide"]}

    pairs = [(8, 10, "L10 - L8"), (10, 12, "L12 - L10")]
    print(f"{'comparison':12s} {'target':7s} {'dAUROC':>8s} {'95% CI':>20s} {'p(<=0)':>8s}")
    for a, b, label in pairs:
        for target in ["adm", "glide"]:
            deltas = []
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                ri, gi = rng.permutation(n["real"]), rng.permutation(n["biggan"])
                rtr, rte = ri[: n["real"] // 2], ri[int(n["real"] * 0.65):]
                gtr = gi[: n["biggan"] // 2]
                Xtr_a = np.r_[z[f"real_l{a}"][rtr], z[f"biggan_l{a}"][gtr]]
                Xtr_b = np.r_[z[f"real_l{b}"][rtr], z[f"biggan_l{b}"][gtr]]
                ytr = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
                Xte_a = np.r_[z[f"real_l{a}"][rte], z[f"{target}_l{a}"]]
                Xte_b = np.r_[z[f"real_l{b}"][rte], z[f"{target}_l{b}"]]
                yte = np.r_[np.zeros(len(rte)), np.ones(len(z[f"{target}_y"]))]
                s1 = fit_scores(Xtr_a, ytr, Xte_a)
                s2 = fit_scores(Xtr_b, ytr, Xte_b)
                d, lo, hi, p = paired(yte, s1, s2, n_boot=800, seed=seed)
                deltas.append((d, lo, hi, p))
            d = np.mean([x[0] for x in deltas])
            lo = np.mean([x[1] for x in deltas])
            hi = np.mean([x[2] for x in deltas])
            p = np.mean([x[3] for x in deltas])
            print(f"{label:12s} {target:7s} {d:8.3f} [{lo:6.3f}, {hi:6.3f}] {p:8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

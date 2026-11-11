"""Generic 5-seed evaluator for a feature cache produced by Uncharted scripts."""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    z = np.load(args.cache)
    n = {s: len(z[s + "_y"]) for s in ["real", "biggan", "adm", "glide"]}
    res = {k: [] for k in ["seen", "adm", "glide"]}

    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(n["real"]), rng.permutation(n["biggan"])
        rtr, rva, rte = ri[: n["real"] // 2], ri[n["real"] // 2: int(n["real"] * 0.65)], ri[int(n["real"] * 0.65):]
        gtr, gva, gte = gi[: n["biggan"] // 2], gi[n["biggan"] // 2: int(n["biggan"] * 0.65)], gi[int(n["biggan"] * 0.65):]

        Xtr = np.r_[z["real_x"][rtr], z["biggan_x"][gtr]]
        ytr = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
        Xva = np.r_[z["real_x"][rva], z["biggan_x"][gva]]
        yva = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
        sc = StandardScaler().fit(Xtr)
        best = None
        for C in [0.01, 0.1, 1.0]:
            clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(
                sc.transform(Xtr), ytr)
            a = roc_auc_score(yva, clf.predict_proba(sc.transform(Xva))[:, 1])
            if best is None or a > best[0]:
                best = (a, clf)
        clf = best[1]
        for key, idx in [("seen", rte), ("adm", None), ("glide", None)]:
            if key == "seen":
                X = np.r_[z["real_x"][rte], z["biggan_x"][gte]]
                y = np.r_[np.zeros(len(rte)), np.ones(len(gte))]
            else:
                X = np.r_[z["real_x"][rte], z[key + "_x"]]
                y = np.r_[np.zeros(len(rte)), np.ones(n[key])]
            res[key].append(roc_auc_score(y, clf.predict_proba(sc.transform(X))[:, 1]))

    print(f"{os.path.basename(args.cache):28s} {'seen':>8s} {'adm':>8s} {'glide':>8s}")
    for k, v in res.items():
        print(f"  {k:8s} {np.mean(v):8.4f} +- {np.std(v):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

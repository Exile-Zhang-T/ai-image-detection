"""Paired bootstrap for fusion and PCA gains.

Compares, on identical test samples:
  clip        : CLIP layer 10
  concat      : CLIP + DINOv2 patch std
  pca64       : CLIP layer 10, PCA-64 + whitening
  fused_pca64 : blocks standardised, concatenated, PCA-64 + whitening
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fit_scores(Xtr, ytr, Xte, pca_dims=0, blocks=False, pre_standardize=True):
    if blocks:
        n1 = Xtr.shape[1] // 2
        s1, s2 = StandardScaler().fit(Xtr[:, :n1]), StandardScaler().fit(Xtr[:, n1:])
        Xtr = np.c_[s1.transform(Xtr[:, :n1]), s2.transform(Xtr[:, n1:])]
        Xte = np.c_[s1.transform(Xte[:, :n1]), s2.transform(Xte[:, n1:])]
    if pre_standardize:
        sc = StandardScaler().fit(Xtr)
        A, B = sc.transform(Xtr), sc.transform(Xte)
    else:
        A, B = Xtr.copy(), Xte.copy()
    if pca_dims:
        pca = PCA(n_components=min(pca_dims, A.shape[1]), random_state=0).fit(A)
        A, B = pca.transform(A), pca.transform(B)
        sc2 = StandardScaler().fit(A)
        A, B = sc2.transform(A), sc2.transform(B)
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(A, ytr)
    return clf.predict_proba(B)[:, 1]


def paired(y, s1, s2, n_boot=800, seed=0):
    rng = np.random.RandomState(seed)
    d0 = roc_auc_score(y, s2) - roc_auc_score(y, s1)
    vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s2[idx]) - roc_auc_score(y[idx], s1[idx]))
    vals = np.asarray(vals)
    return d0, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float((vals <= 0).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default=os.path.join(ROOT, "experiments", "features_clip_layers_fine.npz"))
    ap.add_argument("--dino", default=os.path.join(ROOT, "experiments", "features_dino.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    A, B = np.load(args.clip), np.load(args.dino)
    srcs = ["real", "biggan", "adm", "glide"]
    n = {s: min(len(A[s + "_l10"]), len(B[s + "_dino_patch_std"])) for s in srcs}

    def raw(system, src, idx):
        if system == "clip":
            return A[src + "_l10"][idx]
        if system == "concat" or system == "fused_pca64":
            return np.c_[A[src + "_l10"][idx], B[src + "_dino_patch_std"][idx]]
        if system in ("pca64", "pca64_raw", "pca256_raw"):
            return A[src + "_l10"][idx]

    comparisons = [("clip", "concat"), ("clip", "pca64"), ("clip", "pca64_raw"),
                   ("clip", "pca256_raw")]
    print(f"{'comparison':22s} {'target':7s} {'dAUROC':>8s} {'95% CI':>20s} {'p(<=0)':>8s}")
    for base, new in comparisons:
        for target in ["adm", "glide"]:
            acc = []
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                ri, gi = rng.permutation(n["real"]), rng.permutation(n["biggan"])
                rtr, rte = ri[: n["real"] // 2], ri[int(n["real"] * 0.65):]
                gtr = gi[: n["biggan"] // 2]
                ytr = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
                yte = np.r_[np.zeros(len(rte)), np.ones(n[target])]

                def build(system):
                    Xtr = np.r_[raw(system, "real", rtr), raw(system, "biggan", gtr)]
                    Xte = np.r_[raw(system, "real", rte), raw(system, target, np.arange(n[target]))]
                    return Xtr, Xte

                Xtr_a, Xte_a = build(base)
                Xtr_b, Xte_b = build(new)
                kw_a = ({"pca_dims": 256 if base == "pca256_raw" else 64,
                         "pre_standardize": base == "pca64"}
                        if base in ("pca64", "pca64_raw", "pca256_raw") else {})
                kw_b = ({"pca_dims": 256 if new == "pca256_raw" else 64,
                         "blocks": new == "fused_pca64",
                         "pre_standardize": new == "pca64"}
                        if new in ("pca64", "pca64_raw", "pca256_raw", "fused_pca64") else {})
                s1 = fit_scores(Xtr_a, ytr, Xte_a, **kw_a)
                s2 = fit_scores(Xtr_b, ytr, Xte_b, **kw_b)
                acc.append(paired(yte, s1, s2, n_boot=600, seed=seed))
            d = np.mean([x[0] for x in acc])
            lo = np.mean([x[1] for x in acc])
            hi = np.mean([x[2] for x in acc])
            p = np.mean([x[3] for x in acc])
            print(f"{base + ' -> ' + new:22s} {target:7s} {d:8.3f} [{lo:6.3f}, {hi:6.3f}] {p:8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Sensitivity of the content-subspace result to the chosen rank.

If the AUROC collapse only appears at very large k, it may reflect destroying the
feature space rather than removing content. A monotone, early collapse is stronger
evidence for the content-shortcut hypothesis.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fit(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for C in [0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, ytr)
        a = roc_auc_score(yva, clf.predict_proba(B)[:, 1])
        if best is None or a > best[0]:
            best = (a, sc, clf)
    return best[1], best[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_canon128_v2.npz"))
    ap.add_argument("--feature", default="global")
    args = ap.parse_args()

    z = np.load(args.cache)
    key = args.feature
    Xr, cid = z["real_" + key], z["real_class_id"]
    rng = np.random.RandomState(0)
    nr = len(Xr)
    ri = rng.permutation(nr)
    rtr, rva, rte = ri[: nr // 2], ri[nr // 2: int(nr * 0.65)], ri[int(nr * 0.65):]

    classes = [c for c in np.unique(cid[rtr]) if c >= 0]
    mus = []
    for c in classes:
        idx = rtr[cid[rtr] == c]
        if len(idx) >= 20:
            mus.append(Xr[idx].mean(0))
    M = np.asarray(mus) - np.asarray(mus).mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    real_mean = Xr[rtr].mean(0)

    gy = z["biggan_y"]
    gi = rng.permutation(len(gy))
    gtr, gva, gte = gi[: len(gi) // 2], gi[len(gi) // 2: int(len(gi) * 0.65)], gi[int(len(gi) * 0.65):]

    print(f"feature={key}  classes={len(classes)}  d={Xr.shape[1]}")
    print(f"{'k':>4s} {'kappa_big':>10s} {'kappa_adm':>10s} {'kappa_glide':>12s} "
          f"{'seen':>7s} {'adm':>7s} {'glide':>7s}")

    for k in [0, 2, 5, 10, 20, 40, 60, 80]:
        if k == 0:
            C = np.zeros((0, Xr.shape[1]))
        else:
            kk = min(k, Vt.shape[0])
            C = Vt[:kk]

        def proj(X):
            return X if len(C) == 0 else X - (X @ C.T) @ C

        kappas = []
        for g in ["biggan", "adm", "glide"]:
            d = z[g + "_" + key].mean(0) - real_mean
            kappas.append(np.linalg.norm(C @ d) / (np.linalg.norm(d) + 1e-12))

        Xtr = proj(np.concatenate([Xr[rtr], z["biggan_" + key][gtr]]))
        ytr = np.concatenate([np.zeros(len(rtr)), np.ones(len(gtr))])
        Xva = proj(np.concatenate([Xr[rva], z["biggan_" + key][gva]]))
        yva = np.concatenate([np.zeros(len(rva)), np.ones(len(gva))])
        sc, clf = fit(Xtr, ytr, Xva, yva)

        def val(X, y):
            return roc_auc_score(y, sc.transform(proj(X)) @ clf.coef_[0] + clf.intercept_[0])

        seen = val(np.concatenate([Xr[rte], z["biggan_" + key][gte]]),
                   np.concatenate([np.zeros(len(rte)), np.ones(len(gte))]))
        adm = val(np.concatenate([Xr[rte], z["adm_" + key]]),
                  np.concatenate([np.zeros(len(rte)), np.ones(len(z["adm_y"]))]))
        glide = val(np.concatenate([Xr[rte], z["glide_" + key]]),
                    np.concatenate([np.zeros(len(rte)), np.ones(len(z["glide_y"]))]))
        print(f"{k:4d} {kappas[0]:10.3f} {kappas[1]:10.3f} {kappas[2]:12.3f} "
              f"{seen:7.3f} {adm:7.3f} {glide:7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

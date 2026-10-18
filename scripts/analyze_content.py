"""Estimate the content subspace and test the content-shortcut hypothesis (H1).

The content subspace is spanned by class-mean deviations of *real* training images.
We report:
  kappa_g = ||Pi_C delta_g|| / ||delta_g||
and retrain probes after projecting the content subspace out of every feature.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["global", "patch_mean", "patch_std", "spectral"]


def fit_eval(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, ytr)
        a = roc_auc_score(yva, clf.predict_proba(B)[:, 1])
        if best is None or a > best[0]:
            best = (a, sc, clf)
    return best[1], best[2]


def auc(sc, clf, X, y):
    s = sc.transform(X) @ clf.coef_[0] + clf.intercept_[0]
    return float(roc_auc_score(y, s))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_canon128_v2.npz"))
    ap.add_argument("--rank", type=int, default=40, help="content subspace dimension")
    ap.add_argument("--min-per-class", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "content_analysis.json"))
    args = ap.parse_args()

    z = np.load(args.cache)
    rng = np.random.RandomState(0)
    nr = len(z["real_y"])
    ri = rng.permutation(nr)
    rtr = ri[: nr // 2]
    rva = ri[nr // 2: int(nr * 0.65)]
    rte = ri[int(nr * 0.65):]
    cid = z["real_class_id"]

    out = {}
    for key in KEYS:
        Xr = z["real_" + key]
        # class means from real training images only
        classes = [c for c in np.unique(cid[rtr]) if c >= 0]
        mus = []
        for c in classes:
            idx = rtr[cid[rtr] == c]
            if len(idx) >= args.min_per_class:
                mus.append(Xr[idx].mean(0))
        M = np.asarray(mus)
        M = M - M.mean(0, keepdims=True)
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        k = min(args.rank, Vt.shape[0])
        C = Vt[:k]                      # (k, d) orthonormal rows
        real_mean = Xr[rtr].mean(0)

        # kappa for each generator direction
        kappa = {}
        for g in ["biggan", "adm", "glide"]:
            delta = z[g + "_" + key].mean(0) - real_mean
            proj = C @ delta
            kappa[g] = float(np.linalg.norm(proj) / (np.linalg.norm(delta) + 1e-12))

        # probe with and without content projection
        def project(X):
            return X - (X @ C.T) @ C

        gy = z["biggan_y"]
        gi = rng.permutation(len(gy))
        gtr, gva, gte = gi[: len(gi) // 2], gi[len(gi) // 2: int(len(gi) * 0.65)], gi[int(len(gi) * 0.65):]

        res = {"kappa": kappa, "rank": k, "probe": {}}
        for mode, fn in [("full", lambda x: x), ("content_removed", project)]:
            Xtr = fn(np.concatenate([Xr[rtr], z["biggan_" + key][gtr]]))
            ytr = np.concatenate([np.zeros(len(rtr)), np.ones(len(gtr))])
            Xva = fn(np.concatenate([Xr[rva], z["biggan_" + key][gva]]))
            yva = np.concatenate([np.zeros(len(rva)), np.ones(len(gva))])
            sc, clf = fit_eval(Xtr, ytr, Xva, yva)

            seen = auc(sc, clf, fn(np.concatenate([Xr[rte], z["biggan_" + key][gte]])),
                       np.concatenate([np.zeros(len(rte)), np.ones(len(gte))]))
            adm = auc(sc, clf, fn(np.concatenate([Xr[rte], z["adm_" + key]])),
                      np.concatenate([np.zeros(len(rte)), np.ones(len(z["adm_y"]))]))
            glide = auc(sc, clf, fn(np.concatenate([Xr[rte], z["glide_" + key]])),
                        np.concatenate([np.zeros(len(rte)), np.ones(len(z["glide_y"]))]))
            res["probe"][mode] = {"seen": seen, "adm": adm, "glide": glide}
        out[key] = res

    print(f"{'feature':12s} {'kappa(biggan)':>14s} {'kappa(adm)':>11s} {'kappa(glide)':>12s}")
    for k, r in out.items():
        print(f"{k:12s} {r['kappa']['biggan']:14.3f} {r['kappa']['adm']:11.3f} "
              f"{r['kappa']['glide']:12.3f}")

    print("\n=== AUROC: full vs content-removed ===")
    for k, r in out.items():
        f, c = r["probe"]["full"], r["probe"]["content_removed"]
        print(f"{k:12s} seen {f['seen']:.3f}->{c['seen']:.3f} | "
              f"adm {f['adm']:.3f}->{c['adm']:.3f} | "
              f"glide {f['glide']:.3f}->{c['glide']:.3f}")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

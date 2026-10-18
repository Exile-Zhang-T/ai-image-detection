"""Control: is the "content subspace" semantic, or generic real-image structure?

We replace true ImageNet classes with random groups of the same sizes, recompute
the subspace, and repeat the projection experiment. If random-group subspaces
produce the same collapse, the effect is not about semantic content.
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


def evaluate(Xr, z, key, rtr, rva, rte, gtr, gva, gte, C):
    def proj(X):
        return X if len(C) == 0 else X - (X @ C.T) @ C

    Xtr = proj(np.concatenate([Xr[rtr], z["biggan_" + key][gtr]]))
    ytr = np.concatenate([np.zeros(len(rtr)), np.ones(len(gtr))])
    Xva = proj(np.concatenate([Xr[rva], z["biggan_" + key][gva]]))
    yva = np.concatenate([np.zeros(len(rva)), np.ones(len(gva))])
    sc, clf = fit(Xtr, ytr, Xva, yva)

    def val(X, y):
        return roc_auc_score(y, sc.transform(proj(X)) @ clf.coef_[0] + clf.intercept_[0])

    return (
        val(np.concatenate([Xr[rte], z["biggan_" + key][gte]]),
            np.concatenate([np.zeros(len(rte)), np.ones(len(gte))])),
        val(np.concatenate([Xr[rte], z["adm_" + key]]),
            np.concatenate([np.zeros(len(rte)), np.ones(len(z["adm_y"]))])),
        val(np.concatenate([Xr[rte], z["glide_" + key]]),
            np.concatenate([np.zeros(len(rte)), np.ones(len(z["glide_y"]))])),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_canon128_v2.npz"))
    ap.add_argument("--feature", default="global")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    z = np.load(args.cache)
    key = args.feature
    Xr, cid = z["real_" + key], z["real_class_id"]
    rng = np.random.RandomState(0)
    nr = len(Xr)
    ri = rng.permutation(nr)
    rtr, rva, rte = ri[: nr // 2], ri[nr // 2: int(nr * 0.65)], ri[int(nr * 0.65):]

    gy = z["biggan_y"]
    gi = rng.permutation(len(gy))
    gtr, gva, gte = gi[: len(gi) // 2], gi[len(gi) // 2: int(len(gi) * 0.65)], gi[int(len(gi) * 0.65):]

    # true-class group sizes
    classes = [c for c in np.unique(cid[rtr]) if c >= 0]
    sizes = [int((cid[rtr] == c).sum()) for c in classes]
    sizes = [s for s in sizes if s >= 20]
    print(f"feature={key} | true groups={len(sizes)} | sizes {min(sizes)}-{max(sizes)}")

    # true-class subspace
    mus = []
    for c in classes:
        idx = rtr[cid[rtr] == c]
        if len(idx) >= 20:
            mus.append(Xr[idx].mean(0))
    M = np.asarray(mus) - np.asarray(mus).mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)

    print("\n=== true-class subspace ===")
    print(f"{'k':>3s} {'seen':>7s} {'adm':>7s} {'glide':>7s}")
    for k in [2, 5, 10]:
        s, a, g = evaluate(Xr, z, key, rtr, rva, rte, gtr, gva, gte, Vt[:k])
        print(f"{k:3d} {s:7.3f} {a:7.3f} {g:7.3f}")

    print("\n=== random-group control (mean +- std over seeds) ===")
    print(f"{'k':>3s} {'seen':>16s} {'adm':>16s} {'glide':>16s}")
    for k in [2, 5, 10]:
        vals = []
        for seed in range(args.seeds):
            r2 = np.random.RandomState(100 + seed)
            perm = r2.permutation(rtr)
            groups, pos = [], 0
            for s in sizes:
                if pos + s <= len(perm):
                    groups.append(perm[pos:pos + s])
                    pos += s
            mus = np.asarray([Xr[g].mean(0) for g in groups])
            M = mus - mus.mean(0, keepdims=True)
            _, _, Vt = np.linalg.svd(M, full_matrices=False)
            vals.append(evaluate(Xr, z, key, rtr, rva, rte, gtr, gva, gte, Vt[:k]))
        v = np.asarray(vals)
        print(f"{k:3d} " + " ".join(
            f"{v[:, i].mean():.3f}+-{v[:, i].std():.3f}".rjust(16) for i in range(3)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

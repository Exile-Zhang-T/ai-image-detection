"""Are CLIP and spectral-shape cues complementary? (H2)

Compares three systems on identical splits:
  A: CLIP global only
  B: spectral shape only
  C: feature concatenation
  D: average of the two calibrated scores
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


def load(cache, key, sources):
    z = np.load(cache)
    out = {}
    for s in sources:
        out[s] = (z[s + "_" + key], z[s + "_y"])
    return out


def probe(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, ytr)
        a = roc_auc_score(yva, clf.predict_proba(B)[:, 1])
        if best is None or a > best[0]:
            best = (a, sc, clf)
    return best[1], best[2]


def scores(sc, clf, X):
    return sc.transform(X) @ clf.coef_[0] + clf.intercept_[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-cache", default=os.path.join(ROOT, "experiments", "features_canon128_lanczos.npz"))
    ap.add_argument("--shape-cache", default=os.path.join(ROOT, "experiments", "features_shape.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    sources = ["real", "biggan", "adm", "glide"]
    A = load(args.clip_cache, "global", sources)
    B = load(args.shape_cache, "spectral_shape", ["real", "biggan", "adm", "glide"])
    # align lengths
    n = {s: min(len(A[s][0]), len(B[s][0])) for s in sources}
    A = {s: (A[s][0][:n[s]], A[s][1][:n[s]]) for s in sources}
    B = {s: (B[s][0][:n[s]], B[s][1][:n[s]]) for s in sources}
    print("aligned sizes:", n)

    res = {"A_clip": [], "B_shape": [], "C_concat": [], "D_score_avg": []}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        nr, ng = n["real"], n["biggan"]
        ri, gi = rng.permutation(nr), rng.permutation(ng)
        rtr, rva, rte = ri[: nr // 2], ri[nr // 2: int(nr * 0.65)], ri[int(nr * 0.65):]
        gtr, gva, gte = gi[: ng // 2], gi[ng // 2: int(ng * 0.65)], gi[int(ng * 0.65):]

        def block(D, idx_r, idx_g):
            return np.concatenate([D["real"][0][idx_r], D["biggan"][0][idx_g]])

        ytr = np.concatenate([np.zeros(len(rtr)), np.ones(len(gtr))])
        yva = np.concatenate([np.zeros(len(rva)), np.ones(len(gva))])

        systems = {}
        scA, clfA = probe(block(A, rtr, gtr), ytr, block(A, rva, gva), yva)
        scB, clfB = probe(block(B, rtr, gtr), ytr, block(B, rva, gva), yva)
        Xtr_c = np.concatenate([block(A, rtr, gtr), block(B, rtr, gtr)], axis=1)
        Xva_c = np.concatenate([block(A, rva, gva), block(B, rva, gva)], axis=1)
        scC, clfC = probe(Xtr_c, ytr, Xva_c, yva)

        def eval_all(XA, XB):
            y = np.concatenate([np.zeros(len(rte)), np.ones(len(gte))])
            return roc_auc_score(y, scores(scA, clfA, XA)), \
                   roc_auc_score(y, scores(scB, clfB, XB))

        def eval_concat(XA, XB, y):
            return roc_auc_score(y, scores(scC, clfC, np.concatenate([XA, XB], axis=1)))

        # seen
        XA = block(A, rte, gte)
        XB = block(B, rte, gte)
        a_seen, b_seen = eval_all(XA, XB)
        c_seen = eval_concat(XA, XB, np.concatenate([np.zeros(len(rte)), np.ones(len(gte))]))
        # score average on seen: calibrate by rank-normalising each score on validation, then average
        sA = scores(scA, clfA, XA); sB = scores(scB, clfB, XB)
        d_seen = roc_auc_score(np.concatenate([np.zeros(len(rte)), np.ones(len(gte))]),
                               (sA - sA.mean()) / sA.std() + (sB - sB.mean()) / sB.std())

        res["A_clip"].append(("seen", a_seen))
        res["B_shape"].append(("seen", b_seen))
        res["C_concat"].append(("seen", c_seen))
        res["D_score_avg"].append(("seen", d_seen))

        for unseen in ["adm", "glide"]:
            XA = np.concatenate([A["real"][0][rte], A[unseen][0]])
            XB = np.concatenate([B["real"][0][rte], B[unseen][0]])
            y = np.concatenate([np.zeros(len(rte)), np.ones(n[unseen])])
            sA = scores(scA, clfA, XA); sB = scores(scB, clfB, XB)
            res["A_clip"].append((unseen, roc_auc_score(y, sA)))
            res["B_shape"].append((unseen, roc_auc_score(y, sB)))
            res["C_concat"].append((unseen, eval_concat(XA, XB, y)))
            res["D_score_avg"].append((unseen, roc_auc_score(
                y, (sA - sA.mean()) / sA.std() + (sB - sB.mean()) / sB.std())))

    print(f"\n{'system':14s} {'seen':>16s} {'adm':>16s} {'glide':>16s}")
    for name, vals in res.items():
        cells = []
        for split in ["seen", "adm", "glide"]:
            v = np.array([x for s, x in vals if s == split])
            cells.append(f"{v.mean():.4f}+-{v.std():.4f}")
        print(f"{name:14s} " + " ".join(f"{c:>16s}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

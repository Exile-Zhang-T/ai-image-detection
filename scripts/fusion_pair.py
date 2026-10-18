"""Generic fusion of two feature blocks from possibly different caches."""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def probe(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, ytr)
        s = roc_auc_score(yva, clf.predict_proba(B)[:, 1])
        if best is None or s > best[0]:
            best = (s, sc, clf)
    return best[1], best[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-a", required=True)
    ap.add_argument("--key-a", required=True)
    ap.add_argument("--cache-b", required=True)
    ap.add_argument("--key-b", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--pca-dims", type=int, default=0, help="joint PCA on concatenated features")
    ap.add_argument("--standardize-blocks", action="store_true")
    args = ap.parse_args()

    A, B = np.load(args.cache_a), np.load(args.cache_b)
    sources = ["real", "biggan", "adm", "glide"]
    n = {s: min(len(A[s + "_" + args.key_a]), len(B[s + "_" + args.key_b])) for s in sources}
    print("aligned:", n)

    out = {k: {"seen": [], "adm": [], "glide": []} for k in ["A", "B", "concat"]}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(n["real"]), rng.permutation(n["biggan"])
        rtr, rva, rte = ri[: n["real"] // 2], ri[n["real"] // 2: int(n["real"] * 0.65)], ri[int(n["real"] * 0.65):]
        gtr, gva, gte = gi[: n["biggan"] // 2], gi[n["biggan"] // 2: int(n["biggan"] * 0.65)], gi[int(n["biggan"] * 0.65):]

        def blocks(split_r, split_g):
            return (A["real_" + args.key_a][split_r], A["biggan_" + args.key_a][split_g],
                    B["real_" + args.key_b][split_r], B["real_" + args.key_b][split_r] if False else B["biggan_" + args.key_b][split_g])

        ar, ag, br, bg = blocks(rtr, gtr)
        XA = np.concatenate([ar, ag]); XB = np.concatenate([br, bg])
        ytr = np.concatenate([np.zeros(len(rtr)), np.ones(len(gtr))])
        ar, ag, br, bg = blocks(rva, gva)
        XAv = np.concatenate([ar, ag]); XBv = np.concatenate([br, bg])
        yva = np.concatenate([np.zeros(len(rva)), np.ones(len(gva))])
        pca = None
        sa = sb = None
        if args.standardize_blocks:
            sa, sb = StandardScaler().fit(XA), StandardScaler().fit(XB)
        if args.pca_dims:
            Ztr = np.c_[sa.transform(XA) if sa is not None else XA,
                        sb.transform(XB) if sb is not None else XB]
            pca = PCA(n_components=min(args.pca_dims, Ztr.shape[1]), random_state=0).fit(Ztr)

        def C_(X, Y):
            Z = np.c_[sa.transform(X) if sa is not None else X,
                      sb.transform(Y) if sb is not None else Y]
            return pca.transform(Z) if pca is not None else Z

        scA, clfA = probe(XA, ytr, XAv, yva)
        scB, clfB = probe(XB, ytr, XBv, yva)
        scC, clfC = probe(C_(XA, XB), ytr, C_(XAv, XBv), yva)

        def ev(sc, clf, X, y):
            return roc_auc_score(y, sc.transform(X) @ clf.coef_[0] + clf.intercept_[0])

        ar, ag, br, bg = blocks(rte, gte)
        XA = np.concatenate([ar, ag]); XB = np.concatenate([br, bg])
        y = np.concatenate([np.zeros(len(rte)), np.ones(len(gte))])
        out["A"]["seen"].append(ev(scA, clfA, XA, y))
        out["B"]["seen"].append(ev(scB, clfB, XB, y))
        out["concat"]["seen"].append(ev(scC, clfC, C_(XA, XB), y))
        for u in ["adm", "glide"]:
            XAu = np.concatenate([A["real_" + args.key_a][rte], A[u + "_" + args.key_a][:n[u]]])
            XBu = np.concatenate([B["real_" + args.key_b][rte], B[u + "_" + args.key_b][:n[u]]])
            yu = np.concatenate([np.zeros(len(rte)), np.ones(n[u])])
            out["A"][u].append(ev(scA, clfA, XAu, yu))
            out["B"][u].append(ev(scB, clfB, XBu, yu))
            out["concat"][u].append(ev(scC, clfC, C_(XAu, XBu), yu))

    print(f"\n{'system':10s} {'seen':>16s} {'adm':>16s} {'glide':>16s}")
    for k, d in out.items():
        cells = [f"{np.mean(d[s]):.4f}+-{np.std(d[s]):.4f}" for s in ["seen", "adm", "glide"]]
        print(f"{k:10s} " + " ".join(f"{c:>16s}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

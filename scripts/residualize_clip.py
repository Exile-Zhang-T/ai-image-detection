"""Is CLIP's advantage over trivial statistics genuine?

Estimate the subspace spanned by 40 global image statistics from the training
split, project it out of the CLIP features, and re-evaluate. If CLIP collapses to
the trivial baseline, its extra accuracy was global-statistics driven.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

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
    ap.add_argument("--clip", default=os.path.join(ROOT, "experiments", "features_canon128_lanczos.npz"))
    ap.add_argument("--trivial", default=os.path.join(ROOT, "experiments", "features_trivial.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    c = np.load(args.clip)
    t = np.load(args.trivial)
    sources = ["real", "biggan", "adm", "glide"]
    n = {s: min(len(c[s + "_global"]), len(t[s + "_trivial"])) for s in sources}
    print("aligned:", n)

    res = {"clip": {"seen": [], "adm": [], "glide": []},
           "clip_minus_stats": {"seen": [], "adm": [], "glide": []}}

    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        nr, ng = n["real"], n["biggan"]
        ri, gi = rng.permutation(nr), rng.permutation(ng)
        rtr, rva, rte = ri[: nr // 2], ri[nr // 2: int(nr * 0.65)], ri[int(nr * 0.65):]
        gtr, gva, gte = gi[: ng // 2], gi[ng // 2: int(ng * 0.65)], gi[int(ng * 0.65):]

        # Regress CLIP features on the trivial statistics and keep the residual.
        Ttr = np.concatenate([t["real_trivial"][rtr], t["biggan_trivial"][gtr]])
        Ctr = np.concatenate([c["real_global"][rtr], c["biggan_global"][gtr]])
        t_mean, c_mean = Ttr.mean(0), Ctr.mean(0)
        A = np.c_[Ttr - t_mean, np.ones(len(Ttr))]
        beta = np.linalg.lstsq(A, Ctr - c_mean, rcond=None)[0]

        def rv(T, C):
            return C - (np.c_[T - t_mean, np.ones(len(T))] @ beta)

        for mode in ["clip", "clip_minus_stats"]:
            fn = (lambda x: x) if mode == "clip" else rv
            Ttr_b = np.concatenate([t["real_trivial"][rtr], t["biggan_trivial"][gtr]])
            Ctr_b = np.concatenate([c["real_global"][rtr], c["biggan_global"][gtr]])
            Xtr = Ctr_b if mode == "clip" else rv(Ttr_b, Ctr_b)
            ytr = np.concatenate([np.zeros(len(rtr)), np.ones(len(gtr))])
            Tva = np.concatenate([t["real_trivial"][rva], t["biggan_trivial"][gva]])
            Cva = np.concatenate([c["real_global"][rva], c["biggan_global"][gva]])
            Xva = Cva if mode == "clip" else rv(Tva, Cva)
            yva = np.concatenate([np.zeros(len(rva)), np.ones(len(gva))])
            sc, clf = probe(Xtr, ytr, Xva, yva)

            Tseen = np.concatenate([t["real_trivial"][rte], t["biggan_trivial"][gte]])
            Cseen = np.concatenate([c["real_global"][rte], c["biggan_global"][gte]])
            seen = Cseen if mode == "clip" else rv(Tseen, Cseen)
            yseen = np.concatenate([np.zeros(len(rte)), np.ones(len(gte))])
            res[mode]["seen"].append(roc_auc_score(
                yseen, sc.transform(seen) @ clf.coef_[0] + clf.intercept_[0]))
            for u in ["adm", "glide"]:
                Tu = np.concatenate([t["real_trivial"][rte], t[u + "_trivial"][:n[u]]])
                Cu = np.concatenate([c["real_global"][rte], c[u + "_global"][:n[u]]])
                Xu = Cu if mode == "clip" else rv(Tu, Cu)
                yu = np.concatenate([np.zeros(len(rte)), np.ones(n[u])])
                res[mode][u].append(roc_auc_score(
                    yu, sc.transform(Xu) @ clf.coef_[0] + clf.intercept_[0]))

    print(f"\n{'system':18s} {'seen':>16s} {'adm':>16s} {'glide':>16s}")
    for mode, d in res.items():
        cells = []
        for split in ["seen", "adm", "glide"]:
            v = np.array(d[split])
            cells.append(f"{v.mean():.4f}+-{v.std():.4f}")
        print(f"{mode:18s} " + " ".join(f"{x:>16s}" for x in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

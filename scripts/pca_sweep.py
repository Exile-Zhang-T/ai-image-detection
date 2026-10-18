"""How many dimensions carry the transferable signal?

Fit PCA on the training features only, sweep the retained dimension, and
re-train the probe. Low k tests whether the signal lives in a few directions;
high k tests whether low-variance directions are noise.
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


def probe(X, y, Xv, yv):
    sc = StandardScaler().fit(X)
    A, B = sc.transform(X), sc.transform(Xv)
    best = None
    for C in [0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, y)
        s = roc_auc_score(yv, clf.predict_proba(B)[:, 1])
        if best is None or s > best[0]:
            best = (s, sc, clf)
    return best[1], best[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_clip_layers_fine.npz"))
    ap.add_argument("--key", default="l10")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    z = np.load(args.cache)
    k = args.key
    n = {s: len(z[s + "_" + k]) for s in ["real", "biggan", "adm", "glide"]}
    dims = [8, 16, 32, 64, 128, 256, n["real"] // 2]
    res = {d: {"seen": [], "adm": [], "glide": []} for d in dims}

    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(n["real"]), rng.permutation(n["biggan"])
        rtr, rva, rte = ri[: n["real"] // 2], ri[n["real"] // 2: int(n["real"] * 0.65)], ri[int(n["real"] * 0.65):]
        gtr, gva, gte = gi[: n["biggan"] // 2], gi[n["biggan"] // 2: int(n["biggan"] * 0.65)], gi[int(n["biggan"] * 0.65):]
        Xtr = np.concatenate([z["real_" + k][rtr], z["biggan_" + k][gtr]])
        ytr = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
        Xva = np.concatenate([z["real_" + k][rva], z["biggan_" + k][gva]])
        yva = np.r_[np.zeros(len(rva)), np.ones(len(gva))]

        for d in dims:
            pca = PCA(n_components=min(d, Xtr.shape[1]), random_state=0).fit(Xtr)
            sc, clf = probe(pca.transform(Xtr), ytr, pca.transform(Xva), yva)
            seen = np.concatenate([z["real_" + k][rte], z["biggan_" + k][gte]])
            yseen = np.r_[np.zeros(len(rte)), np.ones(len(gte))]
            res[d]["seen"].append(roc_auc_score(
                yseen, clf.predict_proba(sc.transform(pca.transform(seen)))[:, 1]))
            for u in ["adm", "glide"]:
                Xu = np.concatenate([z["real_" + k][rte], z[u + "_" + k]])
                yu = np.r_[np.zeros(len(rte)), np.ones(n[u])]
                res[d][u].append(roc_auc_score(
                    yu, clf.predict_proba(sc.transform(pca.transform(Xu)))[:, 1]))
        print("seed", seed, "done", flush=True)

    print(f"\n{'dims':>6s} {'seen':>16s} {'adm':>16s} {'glide':>16s}")
    for d, v in res.items():
        cells = [f"{np.mean(v[s]):.4f}+-{np.std(v[s]):.4f}" for s in ["seen", "adm", "glide"]]
        print(f"{d:6d} " + " ".join(f"{c:>16s}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

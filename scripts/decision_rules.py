"""Compare decision rules on a fixed representation.

The layer analysis suggested that the probe uses class-conditional covariance
structure, not just the mean shift. If true, generative classifiers (LDA/QDA)
should transfer better than a discriminative linear probe.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class NearestCentroidScore(BaseEstimator, ClassifierMixin):
    """Score = distance to real centroid minus distance to fake centroid."""

    def fit(self, X, y):
        self.mu0_ = X[y == 0].mean(0)
        self.mu1_ = X[y == 1].mean(0)
        return self

    def decision_function(self, X):
        d0 = ((X - self.mu0_) ** 2).sum(1)
        d1 = ((X - self.mu1_) ** 2).sum(1)
        return d0 - d1


RULES = {
    "logreg": lambda: __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(
        C=0.1, max_iter=4000, class_weight="balanced"),
    "lda_shrink": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    "qda_0.1": lambda: QuadraticDiscriminantAnalysis(reg_param=0.1),
    "qda_0.5": lambda: QuadraticDiscriminantAnalysis(reg_param=0.5),
    "qda_0.9": lambda: QuadraticDiscriminantAnalysis(reg_param=0.9),
    "centroid": lambda: NearestCentroidScore(),
    "knn15": lambda: KNeighborsClassifier(n_neighbors=15, weights="distance"),
}


def scores(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_clip_layers_fine.npz"))
    ap.add_argument("--key", default="l10")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--pca-dims", type=int, default=0)
    ap.add_argument("--whiten-pca", action="store_true", help="standardise PCA outputs")
    ap.add_argument("--no-pre-standardize", action="store_true", help="fit PCA on raw features")
    args = ap.parse_args()

    z = np.load(args.cache)
    k = args.key
    n = {s: len(z[s + "_" + k]) for s in ["real", "biggan", "adm", "glide"]}
    res = {r: {"seen": [], "adm": [], "glide": []} for r in RULES}

    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(n["real"]), rng.permutation(n["biggan"])
        rtr, rte = ri[: n["real"] // 2], ri[int(n["real"] * 0.65):]
        gtr, gte = gi[: n["biggan"] // 2], gi[int(n["biggan"] * 0.65):]
        Xtr = np.concatenate([z["real_" + k][rtr], z["biggan_" + k][gtr]])
        ytr = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
        sc = None if args.no_pre_standardize else StandardScaler().fit(Xtr)
        A = Xtr if sc is None else sc.transform(Xtr)
        pca = None
        sc2 = None
        if args.pca_dims:
            pca = PCA(n_components=min(args.pca_dims, A.shape[1]), random_state=0).fit(A)
            A = pca.transform(A)
            if args.whiten_pca:
                sc2 = StandardScaler().fit(A)
                A = sc2.transform(A)

        def T(X):
            Z = X if sc is None else sc.transform(X)
            Z = pca.transform(Z) if pca is not None else Z
            return sc2.transform(Z) if sc2 is not None else Z

        real_te = T(z["real_" + k][rte])

        for name, make in RULES.items():
            clf = make().fit(A, ytr)
            seen_X = np.concatenate([real_te, T(z["biggan_" + k][gte])])
            seen_y = np.r_[np.zeros(len(rte)), np.ones(len(gte))]
            res[name]["seen"].append(roc_auc_score(seen_y, scores(clf, seen_X)))
            for u in ["adm", "glide"]:
                Xu = np.concatenate([real_te, T(z[u + "_" + k])])
                yu = np.r_[np.zeros(len(rte)), np.ones(n[u])]
                res[name][u].append(roc_auc_score(yu, scores(clf, Xu)))
        print("seed", seed, "done", flush=True)

    print(f"\n{'rule':12s} {'seen':>16s} {'adm':>16s} {'glide':>16s}")
    for name, d in res.items():
        cells = [f"{np.mean(d[s]):.4f}+-{np.std(d[s]):.4f}" for s in ["seen", "adm", "glide"]]
        print(f"{name:12s} " + " ".join(f"{c:>16s}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

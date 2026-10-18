"""Test-time augmentation: horizontal flip, feature vs score averaging."""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def probe(X, y):
    sc = StandardScaler().fit(X)
    A = sc.transform(X)
    best = None
    for C in [0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, y)
        s = roc_auc_score(y, clf.predict_proba(A)[:, 1])
        if best is None or s > best[0]:
            best = (s, sc, clf)
    return best[1], best[2]


def sc_scores(sc, clf, X):
    return clf.predict_proba(sc.transform(X))[:, 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default=os.path.join(ROOT, "experiments", "features_clip_layers_fine.npz"))
    ap.add_argument("--flip", default=os.path.join(ROOT, "experiments", "features_clip_l10_flip.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    A, B = np.load(args.orig), np.load(args.flip)
    srcs = ["real", "biggan", "adm", "glide"]
    n = {s: min(len(A[s + "_l10"]), len(B[s + "_l10"])) for s in srcs}
    out = {k: {"seen": [], "adm": [], "glide": []}
           for k in ["orig", "flip", "feat_avg", "score_avg"]}

    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(n["real"]), rng.permutation(n["biggan"])
        rtr, rte = ri[: n["real"] // 2], ri[int(n["real"] * 0.65):]
        gtr, gte = gi[: n["biggan"] // 2], gi[int(n["biggan"] * 0.65):]

        def block(split_r, split_g, C):
            return (np.concatenate([C["real_l10"][split_r], C["biggan_l10"][split_g]]),
                    np.r_[np.zeros(len(split_r)), np.ones(len(split_g))])

        Xo, ytr = block(rtr, gtr, A)
        Xf, _ = block(rtr, gtr, B)
        sc, clf = probe(Xo, ytr)
        scf, clff = probe(Xf, ytr)
        sca, clfa = probe((Xo + Xf) / 2, ytr)

        def evals(XAo, XAf):
            yo = np.r_[np.zeros(len(rte)), np.ones(len(gte))]
            out["orig"][sy].append(roc_auc_score(yo, sc_scores(sc, clf, XAo)))
            out["flip"][sy].append(roc_auc_score(yo, sc_scores(scf, clff, XAf)))
            out["feat_avg"][sy].append(roc_auc_score(yo, sc_scores(sca, clfa, (XAo + XAf) / 2)))
            out["score_avg"][sy].append(roc_auc_score(
                yo, sc_scores(sc, clf, XAo) + sc_scores(scf, clff, XAf)))

        XAo, _ = block(rte, gte, A); XAf, _ = block(rte, gte, B)
        sy = "seen"; evals(XAo, XAf)
        for u in ["adm", "glide"]:
            idx = np.arange(n[u])
            XAo = np.concatenate([A["real_l10"][rte], A[u + "_l10"][idx]])
            XAf = np.concatenate([B["real_l10"][rte], B[u + "_l10"][idx]])
            sy = u
            yo = np.r_[np.zeros(len(rte)), np.ones(n[u])]
            out["orig"][u].append(roc_auc_score(yo, sc_scores(sc, clf, XAo)))
            out["flip"][u].append(roc_auc_score(yo, sc_scores(scf, clff, XAf)))
            out["feat_avg"][u].append(roc_auc_score(yo, sc_scores(sca, clfa, (XAo + XAf) / 2)))
            out["score_avg"][u].append(roc_auc_score(
                yo, sc_scores(sc, clf, XAo) + sc_scores(scf, clff, XAf)))

    print(f"\n{'variant':12s} {'seen':>16s} {'adm':>16s} {'glide':>16s}")
    for k, d in out.items():
        cells = [f"{np.mean(d[s]):.4f}+-{np.std(d[s]):.4f}" for s in ["seen", "adm", "glide"]]
        print(f"{k:12s} " + " ".join(f"{c:>16s}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

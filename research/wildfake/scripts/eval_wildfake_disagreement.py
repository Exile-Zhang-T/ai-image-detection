"""CLIP-vs-DINO disagreement as an uncertainty/abstention signal.

Two independent probes are fitted on the same rows. We ask whether their
disagreement rises on generators where the ensemble is wrong. This is a
selective-prediction mechanism, not a new feature: it can only help if errors
are predictable from disagreement.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stratified_split(groups, conditions, seed, val_frac=0.15, test_frac=0.15):
    rng = np.random.RandomState(seed)
    tr, va, te = [], [], []
    for group in sorted(set(groups)):
        for condition in sorted(set(conditions)):
            idx = np.flatnonzero((groups == group) & (conditions == condition))
            rng.shuffle(idx)
            n = len(idx)
            nt = max(1, int(round(test_frac * n)))
            nv = max(1, int(round(val_frac * n)))
            te.extend(idx[:nt])
            va.extend(idx[nt:nt + nv])
            tr.extend(idx[nt + nv:])
    return np.asarray(tr), np.asarray(va), np.asarray(te)


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=4000, class_weight="balanced", random_state=seed
        ).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def pred(sc, clf, x):
    return clf.predict_proba(sc.transform(x))[:, 1]


def selective_metrics(y, p, threshold, disagreement, coverage):
    n = max(1, int(round(coverage * len(y))))
    keep = np.argsort(disagreement)[:n]
    yk, pk = y[keep], p[keep]
    if len(set(yk)) < 2:
        return {"coverage": coverage, "auroc": None, "n": int(len(yk))}
    real_k = pk[yk == 0]
    matched_threshold = float(np.quantile(real_k, 0.99))
    return {
        "coverage": coverage,
        "n": int(len(yk)),
        "auroc": float(roc_auc_score(yk, pk)),
        "tpr_at_fixed_threshold": float(np.mean(pk[yk == 1] > threshold)),
        "fpr_at_fixed_threshold": float(np.mean(pk[yk == 0] > threshold)),
        "tpr_at_matched_fpr1": float(np.mean(pk[yk == 1] > matched_threshold)),
        "fpr_at_matched_fpr1": float(np.mean(pk[yk == 0] > matched_threshold)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_disagreement.json"))
    args = ap.parse_args()
    z = np.load(args.cache, allow_pickle=True)
    y = (z["y"] == 0).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    results = {}
    for seed in range(3):
        tr, va, te = stratified_split(groups, conditions, seed)
        sc_c, clf_c = fit(z["l10"][tr], y[tr], z["l10"][va], y[va], seed)
        sc_d, clf_d = fit(z["dino"][tr], y[tr], z["dino"][va], y[va], seed)
        pc = pred(sc_c, clf_c, z["l10"][te])
        pd = pred(sc_d, clf_d, z["dino"][te])
        p = (pc + pd) / 2
        threshold = float(np.quantile(
            (pred(sc_c, clf_c, z["l10"][va][y[va] == 0])
             + pred(sc_d, clf_d, z["dino"][va][y[va] == 0])) / 2,
            0.99,
        ))
        dis = np.abs(pc - pd)
        yt, gt = y[te], groups[te]
        real = yt == 0
        wrong = (p > threshold).astype(int) != yt
        overall = {
            "auroc": float(roc_auc_score(yt, p)),
            "threshold": threshold,
            "fpr": float(np.mean(p[real] > threshold)),
            "tpr": float(np.mean(p[(yt == 1) & ~real] > threshold)),
            "error_detection_auroc": float(roc_auc_score(wrong, dis)),
        }
        per_group = {}
        order = np.argsort(dis)
        keep50 = np.zeros(len(yt), bool)
        keep50[order[: max(1, int(0.5 * len(yt)))]] = True
        for group in sorted(set(gt[~real])):
            mask = ((gt == group) & ~real) | real
            group_fake = (gt == group) & ~real
            kept_group = keep50[group_fake]
            per_group[group] = {
                "auroc": float(roc_auc_score(yt[mask], p[mask])),
                "mean_disagreement": float(np.mean(dis[(gt == group) & ~real])),
                "fake_error_rate": float(np.mean(wrong[(gt == group) & ~real])),
                "kept_fraction_at_50pct_coverage": float(np.mean(kept_group)),
                "error_rate_kept_at_50pct_coverage": (
                    float(np.mean(wrong[group_fake][kept_group]))
                    if kept_group.any() else None
                ),
            }
        rho, pval = spearmanr(
            [v["auroc"] for v in per_group.values()],
            [v["mean_disagreement"] for v in per_group.values()],
        )
        results[seed] = {
            "overall": overall,
            "per_generator": per_group,
            "spearman_auroc_vs_disagreement": {
                "rho": float(rho), "p": float(pval)
            },
            "selective": [
                selective_metrics(yt, p, threshold, dis, c)
                for c in (0.5, 0.7, 0.8, 0.9, 1.0)
            ],
        }
        print("seed", seed, overall)
        print("spearman", results[seed]["spearman_auroc_vs_disagreement"])
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

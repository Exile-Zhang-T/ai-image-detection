"""Measure whether data shards are linearly identifiable from frozen features."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))


def block(c, source, shard):
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + 300)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


def fit_eval(a, b, seed):
    rng = np.random.RandomState(seed)
    ai, bi = rng.permutation(len(a)), rng.permutation(len(b))
    atr, ate = ai[:150], ai[150:]
    btr, bte = bi[:150], bi[150:]
    x = np.r_[a[atr], b[btr]]
    y = np.r_[np.zeros(len(atr)), np.ones(len(btr))]
    xv = np.r_[a[ate], b[bte]]
    yv = np.r_[np.zeros(len(ate)), np.ones(len(bte))]
    sc = StandardScaler().fit(x)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=5000,
                                 class_weight="balanced",
                                 random_state=seed).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    pred = best[1].predict(sc.transform(xv))
    return {
        "auroc": float(best[0]),
        "balanced_acc": float(balanced_accuracy_score(yv, pred)),
        "mean_distance": float(np.linalg.norm(a.mean(0) - b.mean(0))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "ai-image-detection",
                                                    "experiments", "features_3shard.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "shard_audit.json"))
    args = ap.parse_args()
    c = np.load(args.cache)
    sources = ("real", "biggan", "adm", "glide")
    out = {}
    for source in sources:
        out[source] = {}
        for i, j in ((0, 1), (0, 2), (1, 2)):
            vals = [fit_eval(block(c, source, i), block(c, source, j), s)
                    for s in range(5)]
            out[source][f"{i}-{j}"] = {
                k: {
                    "mean": float(np.mean([v[k] for v in vals])),
                    "std": float(np.std([v[k] for v in vals])),
                }
                for k in ("auroc", "balanced_acc", "mean_distance")
            }
    print(f"{'source':8s} {'shards':7s} {'AUROC':>8s} {'balACC':>8s} {'mean distance':>12s}")
    for source, rows in out.items():
        for pair, row in rows.items():
            print(f"{source:8s} {pair:7s} {row['auroc']['mean']:8.4f} "
                  f"{row['balanced_acc']['mean']:8.4f} "
                  f"{row['mean_distance']['mean']:12.3f}")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

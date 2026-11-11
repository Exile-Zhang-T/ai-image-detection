"""Unlabeled target-batch feature alignment."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))


def block(c, source, shard, n=300):
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + n)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


def source_feature(extra, source):
    return np.c_[extra[source + "_l10"], extra[source + "_dino_patch_std"]]


def coral(xs, xt):
    ms, mt = xs.mean(0), xt.mean(0)
    cs = np.cov(xs, rowvar=False) + np.eye(xs.shape[1]) * 1e-3
    ct = np.cov(xt, rowvar=False) + np.eye(xt.shape[1]) * 1e-3
    es, vs = np.linalg.eigh(cs)
    et, vt = np.linalg.eigh(ct)
    ws = (vs * np.sqrt(np.maximum(es, 1e-8))) @ vs.T
    wt_inv = (vt * (1.0 / np.sqrt(np.maximum(et, 1e-8)))) @ vt.T
    return (xt - mt) @ wt_inv @ ws + ms


def fit(x, y, seed):
    sc = StandardScaler().fit(x)
    best = None
    for C in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced",
                                 random_state=seed).fit(sc.transform(x), y)
        # No target labels are used for this choice.
        score = -np.mean((clf.coef_.ravel() ** 2))
        if best is None or score > best[0]:
            best = (score, sc, clf)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "test_time_alignment.json"))
    args = ap.parse_args()
    c = np.load(os.path.join(ROOT, "ai-image-detection", "experiments",
                             "features_3shard.npz"))
    s0 = np.load(os.path.join(HERE, "results", "multigen_features.npz"))
    s1 = np.load(os.path.join(HERE, "results", "multigen_shard1.npz"))
    real = np.r_[block(c, "real", 0), block(c, "real", 1)]
    big = np.r_[block(c, "biggan", 0), block(c, "biggan", 1)]
    vq = np.r_[source_feature(s0, "vqdm"), source_feature(s1, "vqdm")]
    xsrc = np.r_[real, big, vq]
    ysrc = np.r_[np.zeros(len(real)), np.ones(len(big) + len(vq))]
    targets = {"adm": block(c, "adm", 2), "glide": block(c, "glide", 2)}
    rtest = block(c, "real", 2)
    runs = {"raw": {}, "mean": {}, "zscore": {}, "coral": {}}
    for seed in range(args.seeds):
        sc, clf = fit(xsrc, ysrc, seed)
        for name, target in targets.items():
            xall = np.r_[rtest, target]
            variants = {
                "raw": sc.transform(xall),
                "mean": sc.transform(xall) - sc.transform(xall).mean(0),
                "zscore": StandardScaler().fit_transform(sc.transform(xall)),
                "coral": coral(sc.transform(xsrc), sc.transform(xall)),
            }
            y = np.r_[np.zeros(len(rtest)), np.ones(len(target))]
            for method, x in variants.items():
                p = clf.predict_proba(x)[:, 1]
                runs[method].setdefault(name, []).append(
                    float(roc_auc_score(y, p))
                )
    summary = {}
    print(f"{'method':10s} {'ADM':>8s} {'GLIDE':>8s}")
    for method, row in runs.items():
        summary[method] = {
            k: {"mean": float(np.mean(v)), "values": v}
            for k, v in row.items()
        }
        print(f"{method:10s} {summary[method]['adm']['mean']:8.4f} "
              f"{summary[method]['glide']['mean']:8.4f}")
    with open(args.out, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

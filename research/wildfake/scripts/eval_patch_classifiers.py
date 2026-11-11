"""Early diagnostic: compare heads on patch-token features.

This script used overlapping real rows; use eval_patch_proper_split.py for
the authoritative leak-free comparison.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAN = ("styleGAN", "starGAN", "DF-GAN")


def fit_predict(kind, x_tr, y_tr, x_te):
    if kind == "logistic":
        sc = StandardScaler().fit(x_tr)
        clf = LogisticRegression(
            C=0.1, max_iter=4000, class_weight="balanced", random_state=0
        ).fit(sc.transform(x_tr), y_tr)
        return clf.predict_proba(sc.transform(x_te))[:, 1]
    if kind == "rf":
        clf = RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, class_weight="balanced",
            random_state=0, n_jobs=-1,
        ).fit(x_tr, y_tr)
        return clf.predict_proba(x_te)[:, 1]
    if kind == "hgb":
        clf = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            random_state=0,
        ).fit(x_tr, y_tr)
        return clf.predict_proba(x_te)[:, 1]
    if kind == "mlp":
        sc = StandardScaler().fit(x_tr)
        clf = MLPClassifier(
            hidden_layer_sizes=(64,), alpha=1e-3, max_iter=2000,
            random_state=0,
        ).fit(sc.transform(x_tr), y_tr)
        return clf.predict_proba(sc.transform(x_te))[:, 1]
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_classifiers.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["row_idx"].astype(np.int64)
    groups = z["group"].astype(str)
    x = z["features"]
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]]
    out = {}
    for heldout in GAN:
        train_gans = [g for g in GAN if g != heldout]
        trm = (groups == "ffhq") | np.isin(groups, train_gans)
        ytr = np.isin(groups[trm], train_gans).astype(np.int64)
        tem = (groups == "ffhq") | (groups == heldout)
        yte = (groups[tem] == heldout).astype(np.int64)
        sc = StandardScaler().fit(x_clip[trm])
        clf = LogisticRegression(
            C=0.1, max_iter=4000, class_weight="balanced", random_state=0
        ).fit(sc.transform(x_clip[trm]), ytr)
        p_clip = clf.predict_proba(sc.transform(x_clip[tem]))[:, 1]
        out[heldout] = {"clip": float(roc_auc_score(yte, p_clip))}
        for kind in ("logistic", "rf", "hgb", "mlp"):
            p = fit_predict(kind, x[trm], ytr, x[tem])
            out[heldout][kind] = float(roc_auc_score(yte, p))
            out[heldout][kind + "_fuse"] = float(roc_auc_score(
                yte, 0.25 * p + 0.75 * p_clip
            ))
        print(heldout, out[heldout])
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

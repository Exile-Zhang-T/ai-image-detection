"""Train on one Kaggle container and test the other."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = ("BigGAN", "ADM", "GLIDE", "VQDM", "SD_v1.4", "SD_v1.5",
     "Wukong", "Midjourney")


def f(z, source, split):
    k = f"{source}_{split}"
    return np.c_[z[k + "_l10"], z[k + "_dino"]]


def fit(x, y, seed):
    sc = StandardScaler().fit(x)
    clf = LogisticRegression(C=.1, max_iter=5000,
                             class_weight="balanced",
                             random_state=seed).fit(sc.transform(x), y)
    return sc, clf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", default=os.path.join(HERE, "results", "kaggle_genimage_features_d1.npz"))
    ap.add_argument("--d2", default=os.path.join(HERE, "results", "kaggle_genimage_features.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "kaggle_cross_container.json"))
    args = ap.parse_args()
    d1, d2 = np.load(args.d1), np.load(args.d2)
    runs = {}
    for train_name, train, test_name, test in (
        ("d2_to_d1", d2, "d1", d1), ("d1_to_d2", d1, "d2", d2)
    ):
        runs[train_name] = {}
        for heldout in G:
            vals = []
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                real = f(train, "REAL", "train")
                ri = rng.permutation(len(real))[:240]
                xtr, ytr = [real[ri]], [np.zeros(240)]
                for source in G:
                    if source == heldout:
                        continue
                    x = f(train, source, "train")
                    idx = rng.permutation(len(x))[:240]
                    xtr.append(x[idx])
                    ytr.append(np.ones(240))
                sc, clf = fit(np.r_[*xtr], np.r_[*ytr], seed)
                real_te = f(test, "REAL", "test")
                fake_te = f(test, heldout, "test")
                x = np.r_[real_te, fake_te]
                y = np.r_[np.zeros(len(real_te)), np.ones(len(fake_te))]
                vals.append(float(roc_auc_score(
                    y, clf.predict_proba(sc.transform(x))[:, 1]
                )))
            runs[train_name][heldout] = vals
        print(train_name, {k: round(float(np.mean(v)), 3)
                           for k, v in runs[train_name].items()})
    summary = {
        direction: {
            heldout: {"mean": float(np.mean(v)), "values": v}
            for heldout, v in row.items()
        }
        for direction, row in runs.items()
    }
    with open(args.out, "w") as fh:
        json.dump({"runs": runs, "summary": summary}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

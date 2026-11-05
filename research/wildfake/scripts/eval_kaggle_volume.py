"""Matched-sample-size control for Kaggle GenImage Conference diversity."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATORS = ("BigGAN", "ADM", "GLIDE", "VQDM", "SD_v1.4", "SD_v1.5",
              "Wukong", "Midjourney")


def f(z, generator, split):
    key = f"{generator}_{split}"
    return np.c_[z[key + "_l10"], z[key + "_dino"]]


def fit(x, y, seed):
    sc = StandardScaler().fit(x)
    clf = LogisticRegression(C=0.1, max_iter=5000,
                             class_weight="balanced",
                             random_state=seed).fit(sc.transform(x), y)
    return sc, clf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(HERE, "results", "kaggle_train2000.npz"))
    ap.add_argument("--test", default=os.path.join(HERE, "results", "kaggle_genimage_features.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "kaggle_volume.json"))
    args = ap.parse_args()
    train = np.load(args.train)
    test = np.load(args.test)
    real_tr = f(train, "REAL", "train")
    real_te = f(test, "REAL", "test")
    runs = {}
    print(f"{'heldout':12s} {'b240':>8s} {'b1680':>8s} {'one1680':>8s} {'all1680':>8s}")
    for heldout in GENERATORS:
        others = [g for g in GENERATORS if g != heldout]
        runs[heldout] = {}
        for name in ("biggan240", "biggan1680", "single1680", "all1680"):
            vals = []
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                if name == "biggan240":
                    nreal, nper = 240, 240
                    sources = ["BigGAN"]
                else:
                    nreal, nper = 1680, 1680
                    sources = (["BigGAN"] if name == "biggan1680"
                               else (others if name == "all1680"
                                     else [str(rng.choice(others))]))
                ri = rng.permutation(len(real_tr))[:nreal]
                xtr, ytr = [real_tr[ri]], [np.zeros(nreal)]
                for source in sources:
                    x = f(train, source, "train")
                    take = nper if name != "all1680" else 240
                    idx = rng.permutation(len(x))[:take]
                    xtr.append(x[idx])
                    ytr.append(np.ones(len(idx)))
                sc, clf = fit(np.r_[*xtr], np.r_[*ytr], seed)
                fake = f(test, heldout, "test")
                xte = np.r_[real_te, fake]
                yte = np.r_[np.zeros(len(real_te)), np.ones(len(fake))]
                vals.append(float(roc_auc_score(
                    yte, clf.predict_proba(sc.transform(xte))[:, 1]
                )))
            runs[heldout][name] = vals
        print(f"{heldout:12s} {np.mean(runs[heldout]['biggan240']):8.4f} "
              f"{np.mean(runs[heldout]['biggan1680']):8.4f} "
              f"{np.mean(runs[heldout]['single1680']):8.4f} "
              f"{np.mean(runs[heldout]['all1680']):8.4f}")
    summary = {
        heldout: {
            name: {"mean": float(np.mean(v)), "values": v}
            for name, v in row.items()
        }
        for heldout, row in runs.items()
    }
    with open(args.out, "w") as fh:
        json.dump({"generators": GENERATORS, "runs": runs, "summary": summary},
                  fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

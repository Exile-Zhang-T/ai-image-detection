"""Small universal controls for the new feature families.

Real-vs-real checks that arbitrary splits of real images are not separable;
label-shuffle checks that a supervised probe cannot learn a signal from the
training labels alone.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fit_score(x_train, y_train, x_test, seed):
    sc = StandardScaler().fit(x_train)
    clf = LogisticRegression(
        C=0.1, max_iter=3000, class_weight="balanced", random_state=seed
    ).fit(sc.transform(x_train), y_train)
    return clf.predict_proba(sc.transform(x_test))[:, 1]


def controls_for(z, key, cols, seeds=5):
    r, g = z["real_" + key], z["biggan_" + key]
    a = z["adm_" + key]
    real_real, shuffle = [], []
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        ri = rng.permutation(len(r))
        cut = len(r) // 3
        fit_idx, test_idx = ri[:cut], ri[cut:2 * cut]
        # Arbitrary binary split of real images; no generator information.
        yfit = rng.randint(0, 2, size=len(fit_idx))
        ytest = rng.randint(0, 2, size=len(test_idx))
        p = fit_score(r[fit_idx][:, cols], yfit, r[test_idx][:, cols], seed)
        if len(np.unique(ytest)) == 2:
            real_real.append(roc_auc_score(ytest, p))

        gi = rng.permutation(len(g))
        gfit, gtest = gi[:cut], gi[cut:2 * cut]
        xtr = np.r_[r[fit_idx][:, cols], g[gfit][:, cols]]
        ytr = rng.randint(0, 2, size=len(xtr))
        xte = np.r_[r[test_idx][:, cols], a[test_idx][:, cols]]
        yte = np.r_[np.zeros(len(test_idx)), np.ones(len(test_idx))]
        p = fit_score(xtr, ytr, xte, seed)
        shuffle.append(roc_auc_score(yte, p))
    return {
        "real_vs_real_auroc": float(np.mean(real_real)),
        "real_vs_real_std": float(np.std(real_real)),
        "label_shuffle_auroc": float(np.mean(shuffle)),
        "label_shuffle_std": float(np.std(shuffle)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--response", required=True)
    ap.add_argument("--semantic", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "controls.json"))
    args = ap.parse_args()
    r = np.load(args.response)
    s = np.load(args.semantic)
    out = {
        "response_static": controls_for(r, "resp", list(range(9))),
        "response_all": controls_for(r, "resp", list(range(117))),
        "semantic_relational": controls_for(s, "sem", list(range(1, 15))),
    }
    print(json.dumps(out, indent=2))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

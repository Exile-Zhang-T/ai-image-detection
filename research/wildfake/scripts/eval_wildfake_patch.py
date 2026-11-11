"""Early diagnostic: local DINO patch statistics on matched GAN pairs.

This version overlapped real rows between train and test; use
eval_patch_proper_split.py for the authoritative leak-free numbers.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = {
    "styleGAN": "ffhq",
    "starGAN": "celebahq",
    "DF-GAN": "afhq",
}


def fit_predict(x_tr, y_tr, x_te, c=0.1):
    sc = StandardScaler().fit(x_tr)
    clf = LogisticRegression(
        C=c, max_iter=4000, class_weight="balanced", random_state=0
    ).fit(sc.transform(x_tr), y_tr)
    return clf.predict_proba(sc.transform(x_te))[:, 1]


def cv_auc(x, y, seed=0):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    vals = []
    for tr, te in cv.split(x, y):
        p = fit_predict(x[tr], y[tr], x[te])
        vals.append(float(roc_auc_score(y[te], p)))
    return float(np.mean(vals)), float(np.std(vals)), vals


def pair_data(x, groups, fake, real):
    mask = (groups == fake) | (groups == real)
    y = (groups[mask] == fake).astype(np.int64)
    return x[mask], y, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_eval.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["row_idx"].astype(np.int64)
    assert np.array_equal(c["group"][idx], z["group"])
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_patch = z["features"].astype(np.float32)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]]
    result = {"pairs": {}}

    for fake, real in PAIRS.items():
        row = {}
        for name, x in (("patch", x_patch), ("clip_dino", x_clip),
                        ("fusion", np.c_[x_clip, x_patch])):
            xp, yp, _ = pair_data(x, groups, fake, real)
            mean, std, vals = cv_auc(xp, yp)
            row[name] = {"cv_auroc_mean": mean, "cv_auroc_std": std, "folds": vals}
        result["pairs"][fake] = row
        print(fake, row)

    # Cross-GAN transfer, train on one matched pair, test another.
    result["transfer"] = {}
    for name, x in (("patch", x_patch), ("clip_dino", x_clip),
                    ("fusion", np.c_[x_clip, x_patch])):
        result["transfer"][name] = {}
        for train_fake, train_real in PAIRS.items():
            result["transfer"][name][train_fake] = {}
            xtr, ytr, _ = pair_data(x, groups, train_fake, train_real)
            for test_fake, test_real in PAIRS.items():
                xte, yte, _ = pair_data(x, groups, test_fake, test_real)
                p = fit_predict(xtr, ytr, xte)
                result["transfer"][name][train_fake][test_fake] = float(
                    roc_auc_score(yte, p)
                )
            print("transfer", name, train_fake,
                  result["transfer"][name][train_fake])

    # Real-source control: 4-way classifier on real groups.
    real_mask = z["y"] == 1
    def source_acc(x):
        yy = groups[real_mask]
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        vals = []
        for tr, te in cv.split(x[real_mask], yy):
            sc = StandardScaler().fit(x[real_mask][tr])
            clf = LogisticRegression(
                C=0.1, max_iter=3000, class_weight="balanced", random_state=0
            ).fit(sc.transform(x[real_mask][tr]), yy[tr])
            vals.append(float(np.mean(clf.predict(sc.transform(x[real_mask][te])) == yy[te])))
        return float(np.mean(vals))

    result["controls"] = {
        "real_source_accuracy_patch": source_acc(x_patch),
        "real_source_accuracy_clip": source_acc(x_clip),
    }

    # Standardized mean differences for styleGAN vs FFHQ.
    mask = (groups == "styleGAN") | (groups == "ffhq")
    a = x_patch[(groups == "styleGAN")]
    b = x_patch[(groups == "ffhq")]
    pooled = np.sqrt((a.var(0) + b.var(0)) / 2) + 1e-8
    diff = (a.mean(0) - b.mean(0)) / pooled
    names = z["feature_names"].tolist()
    order = np.argsort(-np.abs(diff))
    result["stylegan_ffhq_effects"] = [
        {"feature": names[i], "std_diff": float(diff[i])} for i in order[:10]
    ]
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print("top effects", result["stylegan_ffhq_effects"])
    print("controls", result["controls"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()

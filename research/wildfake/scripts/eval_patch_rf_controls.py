"""Controls for the RandomForest patch-token classifier."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rf():
    return RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight="balanced",
        random_state=0, n_jobs=-1,
    )


def fit_predict(x_tr, y_tr, x_te):
    return rf().fit(x_tr, y_tr).predict_proba(x_te)[:, 1]


def pair(x, groups, fake, real):
    m = (groups == fake) | (groups == real)
    return x[m], (groups[m] == fake).astype(np.int64)


def boot(y, p, n=1000):
    rng = np.random.RandomState(0)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(roc_auc_score(y[idx], p[idx]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_rf_controls.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x = z["features"]
    out = {}

    # Repeated split distribution for StyleGAN/FFHQ.
    xs, ys = pair(x, groups, "styleGAN", "ffhq")
    vals = []
    for seed in range(10):
        rng = np.random.RandomState(seed)
        tr, te = [], []
        for cls in (0, 1):
            idx = np.flatnonzero(ys == cls)
            rng.shuffle(idx)
            cut = int(0.7 * len(idx))
            tr.extend(idx[:cut])
            te.extend(idx[cut:])
        p = fit_predict(xs[tr], ys[tr], xs[te])
        vals.append(float(roc_auc_score(ys[te], p)))
    out["stylegan_repeated_split"] = {
        "mean": float(np.mean(vals)), "std": float(np.std(vals)),
        "min": float(np.min(vals)), "max": float(np.max(vals)), "values": vals,
    }

    # 5-fold CV.
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    cvv = []
    for tr, te in cv.split(xs, ys):
        p = fit_predict(xs[tr], ys[tr], xs[te])
        cvv.append(float(roc_auc_score(ys[te], p)))
    out["stylegan_5fold"] = {"mean": float(np.mean(cvv)), "values": cvv}

    # Cross-GAN transfer with fixed FFHQ.
    out["cross_gan"] = {}
    for train_fake in ("styleGAN", "starGAN", "DF-GAN"):
        xtr, ytr = pair(x, groups, train_fake, "ffhq")
        out["cross_gan"][train_fake] = {}
        for test_fake in ("styleGAN", "starGAN", "DF-GAN"):
            xte, yte = pair(x, groups, test_fake, "ffhq")
            p = fit_predict(xtr, ytr, xte)
            out["cross_gan"][train_fake][test_fake] = {
                "auroc": float(roc_auc_score(yte, p)),
                "ci95": boot(yte, p),
            }

    # Real-vs-real source controls evaluated on StyleGAN vs FFHQ.
    out["source_controls"] = {}
    xte, yte = pair(x, groups, "styleGAN", "ffhq")
    for real_other in ("celebahq", "afhq", "imagenet"):
        m = (groups == "ffhq") | (groups == real_other)
        ysrc = (groups[m] == real_other).astype(np.int64)
        p = fit_predict(x[m], ysrc, xte)
        out["source_controls"][real_other] = float(roc_auc_score(yte, p))

    # Same-GAN cross-real-source transfer.
    out["cross_real"] = {}
    for fake, real_a, real_b in (
        ("styleGAN", "ffhq", "celebahq"),
        ("starGAN", "celebahq", "ffhq"),
    ):
        xa, ya = pair(x, groups, fake, real_a)
        xb, yb = pair(x, groups, fake, real_b)
        p = fit_predict(xa, ya, xb)
        out["cross_real"][f"{real_a}->{real_b}"] = {
            "auroc": float(roc_auc_score(yb, p)),
            "ci95": boot(yb, p),
        }

    # Leave-one-condition-out.
    out["condition_holdout"] = {}
    for heldout in ("styleGAN", "starGAN"):
        real = "ffhq" if heldout == "styleGAN" else "celebahq"
        base = (groups == heldout) | (groups == real)
        vals = {}
        for c in sorted(set(conditions[base])):
            tr = base & (conditions != c)
            te = base & (conditions == c)
            ytr = (groups[tr] == heldout).astype(np.int64)
            yte = (groups[te] == heldout).astype(np.int64)
            p = fit_predict(x[tr], ytr, x[te])
            vals[c] = float(roc_auc_score(yte, p))
        out["condition_holdout"][heldout] = {
            "mean": float(np.mean(list(vals.values()))),
            "min": float(np.min(list(vals.values()))),
            "max": float(np.max(list(vals.values()))),
            "per_condition": vals,
        }
    print(json.dumps(out, indent=2))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

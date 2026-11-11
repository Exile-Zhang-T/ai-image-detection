"""Evaluate the public SD1.4 diffusion-prior residual pilot on WildFake."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval_wildfake import fit, predict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAN = {"BigGAN", "starGAN", "styleGAN", "DF-GAN", "GALIP", "GigaGAN"}
OTHER = {"VQGAN", "VQVAE", "MAGE", "MAE"}


def group_stratified_split(groups, conditions, seed, val_frac=0.15, test_frac=0.15):
    """Split each group while preserving its condition mix.

    The diffusion pilot has two samples per group x condition, which is too
    small for a three-way cell split. Splitting at the group level keeps every
    generator in train, validation and test while retaining conditions within
    each split.
    """
    rng = np.random.RandomState(seed)
    train, val, test = [], [], []
    for group in sorted(set(groups)):
        idx = np.flatnonzero(groups == group)
        rng.shuffle(idx)
        n = len(idx)
        n_test = max(1, int(round(test_frac * n)))
        n_val = max(1, int(round(val_frac * n)))
        while n_test + n_val >= n:
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break
        test.extend(idx[:n_test].tolist())
        val.extend(idx[n_test:n_test + n_val].tolist())
        train.extend(idx[n_test + n_val:].tolist())
    return np.asarray(train), np.asarray(val), np.asarray(test)


def macro(per):
    gan = [v for k, v in per.items() if k in GAN]
    other = [v for k, v in per.items() if k in OTHER]
    diff = [v for k, v in per.items() if k not in GAN and k not in OTHER]
    return {
        "macro": float(np.mean(list(per.values()))),
        "gan": float(np.mean(gan)),
        "diffusion": float(np.mean(diff)),
        "other": float(np.mean(other)),
        "min": min(per.items(), key=lambda kv: kv[1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual", default=os.path.join(HERE, "kaggle_outputs", "wildfake_diffusion_residual.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_diffusion_eval.json"))
    args = ap.parse_args()
    s = np.load(args.residual, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = s["index"].astype(np.int64)
    assert np.array_equal(c["group"][idx], s["group"])
    assert np.array_equal(c["y"][idx], s["y"])
    y = (s["y"] == 0).astype(np.int64)
    groups = s["group"].astype(str)
    conditions = s["condition"].astype(str)
    x_res = s["features"].astype(np.float32)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]]
    print("residual", x_res.shape, "clip", x_clip.shape)
    tr, va, te = group_stratified_split(groups, conditions, 0)
    result = {}
    feature_sets = {
        "mse": x_res[:, [0, 4, 8, 12]],
        "all": x_res,
        "profile": x_res[:, 18:22],
    }
    for name, x in (
        ("residual_all", feature_sets["all"]),
        ("residual_mse", feature_sets["mse"]),
        ("residual_profile", feature_sets["profile"]),
        ("clip_dino_patchstd", x_clip),
        ("fusion", np.c_[x_clip, feature_sets["all"]]),
    ):
        sc, clf = fit(x[tr], y[tr], x[va], y[va], 0)
        p = predict(sc, clf, x[te])
        real = y[te] == 0
        per = {}
        for g in sorted(set(groups[te][~real])):
            m = ((groups[te] == g) & ~real) | real
            per[g] = float(roc_auc_score(y[te][m], p[m]))
        result[name] = {
            "pooled": float(roc_auc_score(y[te], p)),
            "per_generator": per,
            **macro(per),
        }
        print(name, "pooled", result[name]["pooled"],
              "macro", result[name]["macro"],
              "gan", result[name]["gan"],
              "diffusion", result[name]["diffusion"])

    # LOGO on residual only, the existing core representation, and fusion.
    for name, x in (("residual", feature_sets["all"]),
                    ("clip_dino_patchstd", x_clip),
                    ("fusion", np.c_[x_clip, feature_sets["all"]])):
        heldout = {}
        for g in sorted(set(groups[y == 1])):
            trm = (y[tr] == 0) | (groups[tr] != g)
            vam = (y[va] == 0) | (groups[va] != g)
            tem = (y[te] == 0) | (groups[te] == g)
            sc, clf = fit(x[tr][trm], y[tr][trm], x[va][vam], y[va][vam], 0)
            p = predict(sc, clf, x[te][tem])
            heldout[g] = float(roc_auc_score(y[te][tem], p))
        result[name + "_logo"] = {"per_generator": heldout, **macro(heldout)}
        print(name, "logo", result[name + "_logo"])

    # Real-source classifier control.
    def source_acc(x):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"),
        )
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        return float(cross_val_score(
            clf, x[y == 0], groups[y == 0], cv=cv, scoring="accuracy"
        ).mean())

    result["controls"] = {
        "real_source_accuracy_residual": source_acc(feature_sets["all"]),
        "real_source_accuracy_clip": source_acc(x_clip),
    }
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

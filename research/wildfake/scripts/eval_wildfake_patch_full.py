"""Full 26-generator patch/CLIP evaluation once the 30k cache is available."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAN = {"BigGAN", "starGAN", "styleGAN", "DF-GAN", "GALIP", "GigaGAN"}
OTHER = {"VQGAN", "VQVAE", "MAGE", "MAE"}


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


def fit_rf(x, y, xt):
    clf = RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight="balanced",
        random_state=0, n_jobs=-1,
    ).fit(x, y)
    return clf.predict_proba(xt)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "kaggle_outputs", "wildfake_patch_features.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_full_eval.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["index"].astype(np.int64)
    assert idx.min() == 0 and idx.max() == len(c["y"]) - 1
    assert np.array_equal(c["group"][idx], z["group"])
    assert np.array_equal(c["condition"][idx], z["condition"])
    assert np.array_equal(c["y"][idx], z["y"])
    y = (z["y"] == 0).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_patch = z["features"].astype(np.float32)
    x_mean = z["mean_tokens"].astype(np.float32)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]]
    tr, va, te = stratified_split(groups, conditions, 0)
    result = {}
    base = {}
    for name, x in (("patch", x_patch), ("dino_mean", x_mean), ("clip", x_clip)):
        sc, clf = fit(x[tr], y[tr], x[va], y[va], 0)
        p = predict(sc, clf, x[te])
        base[name] = p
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
              "macro", result[name]["macro"], "gan", result[name]["gan"])
    p_rf = fit_rf(x_patch[tr], y[tr], x_patch[te])
    real = y[te] == 0
    per = {}
    for g in sorted(set(groups[te][~real])):
        m = ((groups[te] == g) & ~real) | real
        per[g] = float(roc_auc_score(y[te][m], p_rf[m]))
    result["patch_rf"] = {
        "pooled": float(roc_auc_score(y[te], p_rf)),
        "per_generator": per,
        **macro(per),
    }
    print("patch_rf", "pooled", result["patch_rf"]["pooled"],
          "macro", result["patch_rf"]["macro"], "gan", result["patch_rf"]["gan"])
    for w in (0.25, 0.5, 0.75):
        p = w * base["patch"] + (1 - w) * base["clip"]
        real = y[te] == 0
        per = {}
        for g in sorted(set(groups[te][~real])):
            m = ((groups[te] == g) & ~real) | real
            per[g] = float(roc_auc_score(y[te][m], p[m]))
        result[f"late_w{w}"] = {
            "pooled": float(roc_auc_score(y[te], p)),
            "per_generator": per,
            **macro(per),
        }
        print(f"late_w{w}", "pooled", result[f"late_w{w}"]["pooled"],
              "macro", result[f"late_w{w}"]["macro"],
              "gan", result[f"late_w{w}"]["gan"])

    # LOGO for patch, CLIP, and late fusion.
    for kind in ("patch", "patch_rf", "clip", "late_w0.25", "late_rf_w0.25"):
        heldout = {}
        for g in sorted(set(groups[y == 1])):
            trm = (y[tr] == 0) | (groups[tr] != g)
            vam = (y[va] == 0) | (groups[va] != g)
            tem = (y[te] == 0) | (groups[te] == g)
            if kind in ("late_w0.25", "late_rf_w0.25"):
                ps = []
                for x in (x_patch, x_clip):
                    sc, clf = fit(x[tr][trm], y[tr][trm], x[va][vam], y[va][vam], 0)
                    ps.append(predict(sc, clf, x[te][tem]))
                if kind == "late_rf_w0.25":
                    p_rf = fit_rf(x_patch[tr][trm], y[tr][trm], x_patch[te][tem])
                    p = 0.25 * p_rf + 0.75 * ps[1]
                else:
                    p = 0.25 * ps[0] + 0.75 * ps[1]
            elif kind == "patch_rf":
                p = fit_rf(x_patch[tr][trm], y[tr][trm], x_patch[te][tem])
            else:
                x = x_patch if kind == "patch" else x_clip
                sc, clf = fit(x[tr][trm], y[tr][trm], x[va][vam], y[va][vam], 0)
                p = predict(sc, clf, x[te][tem])
            heldout[g] = float(roc_auc_score(y[te][tem], p))
        result[kind + "_logo"] = {"per_generator": heldout, **macro(heldout)}
        print(kind, "logo", result[kind + "_logo"])
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

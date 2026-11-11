"""Early diagnostic: fixed-real-source cross-GAN controls.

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
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fit_predict(x_tr, y_tr, x_te):
    sc = StandardScaler().fit(x_tr)
    clf = LogisticRegression(
        C=0.1, max_iter=4000, class_weight="balanced", random_state=0
    ).fit(sc.transform(x_tr), y_tr)
    return clf.predict_proba(sc.transform(x_te))[:, 1]


def pair(x, groups, fake, real="ffhq"):
    m = (groups == fake) | (groups == real)
    y = (groups[m] == fake).astype(np.int64)
    return x[m], y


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
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_controls.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["row_idx"].astype(np.int64)
    assert np.array_equal(c["group"][idx], z["group"])
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    names = z["feature_names"].tolist()
    top = ["token_norm_mean", "eig_top1", "participation", "sim_std"]
    top_idx = [names.index(x) for x in top]
    spaces = {
        "patch_all": z["features"],
        "patch_top4": z["features"][:, top_idx],
        "dino_mean": z["mean_tokens"],
        "clip_dino": np.c_[c["l10"][idx], c["dino"][idx]],
    }
    spaces["patch+mean"] = np.c_[spaces["patch_all"], spaces["dino_mean"]]
    result = {"feature_sets": list(spaces), "fixed_real_source_transfer": {},
              "real_real_controls": {}, "three_gan_logo": {},
              "cross_real_source": {}, "condition_holdout": {},
              "mixed_6_logo": {}}
    for name, x in spaces.items():
        result["fixed_real_source_transfer"][name] = {}
        for train_fake in ("styleGAN", "starGAN", "DF-GAN"):
            xtr, ytr = pair(x, groups, train_fake)
            result["fixed_real_source_transfer"][name][train_fake] = {}
            for test_fake in ("styleGAN", "starGAN", "DF-GAN"):
                xte, yte = pair(x, groups, test_fake)
                p = fit_predict(xtr, ytr, xte)
                result["fixed_real_source_transfer"][name][train_fake][test_fake] = {
                    "auroc": float(roc_auc_score(yte, p)),
                    "ci95": boot(yte, p),
                }
            print(name, train_fake,
                  {k: round(v["auroc"], 3) for k, v in
                   result["fixed_real_source_transfer"][name][train_fake].items()})

    # Three-GAN leave-one-out with FFHQ fixed as the real source.
    all_gan = ("styleGAN", "starGAN", "DF-GAN")
    for name, x in spaces.items():
        result["three_gan_logo"][name] = {}
        for heldout in all_gan:
            train_gans = [g for g in all_gan if g != heldout]
            train_mask = (groups == "ffhq") | np.isin(groups, train_gans)
            y_tr = np.isin(groups[train_mask], train_gans).astype(np.int64)
            test_mask = (groups == "ffhq") | (groups == heldout)
            y_te = (groups[test_mask] == heldout).astype(np.int64)
            p = fit_predict(x[train_mask], y_tr, x[test_mask])
            result["three_gan_logo"][name][heldout] = {
                "auroc": float(roc_auc_score(y_te, p)),
                "ci95": boot(y_te, p),
            }
        print("3gan logo", name, result["three_gan_logo"][name])
    result["three_gan_logo"]["late_fusion_patch_clip"] = {}
    for heldout in all_gan:
        train_gans = [g for g in all_gan if g != heldout]
        trm = (groups == "ffhq") | np.isin(groups, train_gans)
        ytr = np.isin(groups[trm], train_gans).astype(np.int64)
        tem = (groups == "ffhq") | (groups == heldout)
        yte = (groups[tem] == heldout).astype(np.int64)
        p_patch = fit_predict(spaces["patch_all"][trm], ytr, spaces["patch_all"][tem])
        p_clip = fit_predict(spaces["clip_dino"][trm], ytr, spaces["clip_dino"][tem])
        for w in (0.25, 0.5, 0.75):
            p = w * p_patch + (1 - w) * p_clip
            result["three_gan_logo"]["late_fusion_patch_clip"].setdefault(
                f"w{w}", {}
            )[heldout] = {
                "auroc": float(roc_auc_score(yte, p)),
                "ci95": boot(yte, p),
            }
    print("3gan late fusion", result["three_gan_logo"]["late_fusion_patch_clip"])

    # ImageNet-domain generators: BigGAN, VQGAN, VQVAE, all against ImageNet.
    imagenet_gans = ("BigGAN", "VQGAN", "VQVAE")
    result["imagenet_group"] = {}
    for heldout in imagenet_gans:
        train_gans = [g for g in imagenet_gans if g != heldout]
        trm = (groups == "imagenet") | np.isin(groups, train_gans)
        ytr = np.isin(groups[trm], train_gans).astype(np.int64)
        tem = (groups == "imagenet") | (groups == heldout)
        yte = (groups[tem] == heldout).astype(np.int64)
        row = {}
        for name, x in (("patch_all", spaces["patch_all"]),
                        ("dino_mean", spaces["dino_mean"]),
                        ("clip_dino", spaces["clip_dino"])):
            p = fit_predict(x[trm], ytr, x[tem])
            row[name] = {
                "auroc": float(roc_auc_score(yte, p)),
                "ci95": boot(yte, p),
            }
        p_patch = fit_predict(spaces["patch_all"][trm], ytr, spaces["patch_all"][tem])
        p_clip = fit_predict(spaces["clip_dino"][trm], ytr, spaces["clip_dino"][tem])
        p_fuse = 0.25 * p_patch + 0.75 * p_clip
        row["late_fusion"] = {
            "auroc": float(roc_auc_score(yte, p_fuse)),
            "ci95": boot(yte, p_fuse),
        }
        result["imagenet_group"][heldout] = row
        print("imagenet group", heldout,
              {k: round(v["auroc"], 3) for k, v in row.items()})

    # Six-generator mixed LOGO with each generator matched to its real source.
    mixed = {
        "styleGAN": "ffhq", "starGAN": "celebahq", "DF-GAN": "afhq",
        "BigGAN": "imagenet", "VQGAN": "imagenet", "VQVAE": "imagenet",
    }
    for heldout, held_real in mixed.items():
        train_fakes = [g for g in mixed if g != heldout]
        train_reals = [mixed[g] for g in train_fakes]
        trm = np.isin(groups, train_fakes + train_reals)
        ytr = np.isin(groups[trm], train_fakes).astype(np.int64)
        tem = (groups == heldout) | (groups == held_real)
        yte = (groups[tem] == heldout).astype(np.int64)
        p_patch = fit_predict(spaces["patch_all"][trm], ytr, spaces["patch_all"][tem])
        p_clip = fit_predict(spaces["clip_dino"][trm], ytr, spaces["clip_dino"][tem])
        p_fuse = 0.25 * p_patch + 0.75 * p_clip
        result["mixed_6_logo"][heldout] = {
            "patch": {"auroc": float(roc_auc_score(yte, p_patch)),
                      "ci95": boot(yte, p_patch)},
            "clip": {"auroc": float(roc_auc_score(yte, p_clip)),
                     "ci95": boot(yte, p_clip)},
            "late_fusion": {"auroc": float(roc_auc_score(yte, p_fuse)),
                            "ci95": boot(yte, p_fuse)},
        }
        print("mixed6", heldout, {k: round(v["auroc"], 3)
                                  for k, v in result["mixed_6_logo"][heldout].items()})

    # Same GAN, different real source: is the cue fake-specific or FFHQ-specific?
    for name, x in (("patch_all", spaces["patch_all"]),
                    ("patch_top4", spaces["patch_top4"]),
                    ("dino_mean", spaces["dino_mean"]),
                    ("clip_dino", spaces["clip_dino"])):
        result["cross_real_source"][name] = {}
        for fake, real_a, real_b in (
            ("styleGAN", "ffhq", "celebahq"),
            ("starGAN", "celebahq", "ffhq"),
        ):
            xa, ya = pair(x, groups, fake, real_a)
            xb, yb = pair(x, groups, fake, real_b)
            p = fit_predict(xa, ya, xb)
            result["cross_real_source"][name][f"{real_a}->{real_b}"] = {
                "auroc": float(roc_auc_score(yb, p)),
                "ci95": boot(yb, p),
            }
        print("cross-real", name, result["cross_real_source"][name])

    # Leave-one-transform-condition-out: does the cue survive JPEG/blur/etc.?
    for pair_name, (fake, real) in (
        ("styleGAN/ffhq", ("styleGAN", "ffhq")),
        ("starGAN/celebahq", ("starGAN", "celebahq")),
    ):
        result["condition_holdout"][pair_name] = {}
        base = (groups == fake) | (groups == real)
        for name, x in (("patch_all", spaces["patch_all"]),
                        ("dino_mean", spaces["dino_mean"]),
                        ("clip_dino", spaces["clip_dino"])):
            vals = {}
            for c in sorted(set(conditions[base])):
                tr = base & (conditions != c)
                te = base & (conditions == c)
                y_tr = (groups[tr] == fake).astype(np.int64)
                y_te = (groups[te] == fake).astype(np.int64)
                p = fit_predict(x[tr], y_tr, x[te])
                vals[c] = float(roc_auc_score(y_te, p))
            result["condition_holdout"][pair_name][name] = {
                "mean": float(np.mean(list(vals.values()))),
                "min": float(np.min(list(vals.values()))),
                "max": float(np.max(list(vals.values()))),
                "per_condition": vals,
            }
        print("condition holdout", pair_name,
              {k: round(v["mean"], 3) for k, v in
               result["condition_holdout"][pair_name].items()})

    # Real-vs-real source controls, all evaluated on FFHQ vs a GAN fake.
    for name, x in (("patch_all", spaces["patch_all"]),
                    ("dino_mean", spaces["dino_mean"]),
                    ("clip_dino", spaces["clip_dino"])):
        result["real_real_controls"][name] = {}
        for real_other in ("celebahq", "afhq", "imagenet"):
            m = (groups == "ffhq") | (groups == real_other)
            y = (groups[m] == real_other).astype(np.int64)
            xtr = x[m]
            for fake in ("styleGAN", "starGAN", "DF-GAN"):
                xte, yte = pair(x, groups, fake)
                p = fit_predict(xtr, y, xte)
                result["real_real_controls"][name][f"{real_other}->{fake}"] = float(
                    roc_auc_score(yte, p)
                )
        print("real-real", name, result["real_real_controls"][name])
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

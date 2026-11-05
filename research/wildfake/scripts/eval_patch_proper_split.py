"""Leak-free patch/CLIP/gate evaluation with disjoint real train/test rows."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACE_GANS = ("styleGAN", "starGAN", "DF-GAN")
MIXED = {
    "styleGAN": "ffhq", "starGAN": "celebahq", "DF-GAN": "afhq",
    "BigGAN": "imagenet", "VQGAN": "imagenet", "VQVAE": "imagenet",
}


def fit_rf(x, y, xt):
    clf = RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight="balanced",
        random_state=0, n_jobs=-1,
    ).fit(x, y)
    return clf.predict_proba(xt)[:, 1]


def per_generator(y, p, groups, real):
    out = {}
    for g in sorted(set(groups[~real])):
        m = ((groups == g) & ~real) | real
        out[g] = float(roc_auc_score(y[m], p[m]))
    return out


def macro(per):
    gan = {"BigGAN", "starGAN", "styleGAN", "DF-GAN", "GALIP", "GigaGAN"}
    other = {"VQGAN", "VQVAE", "MAGE", "MAE"}
    return {
        "macro": float(np.mean(list(per.values()))),
        "gan": float(np.mean([v for k, v in per.items() if k in gan])),
        "diffusion": float(np.mean([
            v for k, v in per.items() if k not in gan and k not in other
        ])),
        "other": float(np.mean([v for k, v in per.items() if k in other])),
        "min": min(per.items(), key=lambda kv: kv[1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "results", "wildfake_patch_features.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--gate", default=os.path.join(HERE, "results", "wildfake_clip_gate.npz"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_patch_proper_split.json"))
    args = ap.parse_args()
    z = np.load(args.patch, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    idx = z["row_idx"].astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    x_patch = z["features"]
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]]
    cg = np.load(args.gate, allow_pickle=True)
    gmap = dict(zip(cg["row_idx"].astype(np.int64), cg["gate_face"]))
    gate_all = np.asarray([gmap[int(i)] for i in idx], dtype=np.float32)
    out = {"three_gan": {}, "mixed_six": {}, "controls": {}}

    # Three face GANs, fixed FFHQ, repeated proper splits.
    runs = {}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout in FACE_GANS:
            train_gans = [g for g in FACE_GANS if g != heldout]
            trm = np.isin(np.arange(len(groups)), tr) & (
                (groups == "ffhq") | np.isin(groups, train_gans)
            )
            vam = np.isin(np.arange(len(groups)), va) & (
                (groups == "ffhq") | np.isin(groups, train_gans)
            )
            tem = np.isin(np.arange(len(groups)), te) & (
                (groups == "ffhq") | (groups == heldout)
            )
            ytr = np.isin(groups[trm], train_gans).astype(np.int64)
            yva = np.isin(groups[vam], train_gans).astype(np.int64)
            yte = (groups[tem] == heldout).astype(np.int64)
            sc, clf = fit(x_clip[trm], ytr, x_clip[vam], yva, seed)
            p_clip = predict(sc, clf, x_clip[tem])
            sc, clf = fit(x_patch[trm], ytr, x_patch[vam], yva, seed)
            p_lin = predict(sc, clf, x_patch[tem])
            p_rf = fit_rf(x_patch[trm], ytr, x_patch[tem])
            for name, p in (
                ("clip", p_clip), ("patch_linear", p_lin), ("patch_rf", p_rf),
                ("fusion_linear", .25 * p_lin + .75 * p_clip),
                ("fusion_rf", .25 * p_rf + .75 * p_clip),
            ):
                runs.setdefault((heldout, name), []).append(
                    float(roc_auc_score(yte, p))
                )
    for heldout in FACE_GANS:
        out["three_gan"][heldout] = {
            name: {"mean": float(np.mean(v)), "std": float(np.std(v)), "values": v}
            for (h, name), v in runs.items() if h == heldout
        }

    # Mixed six with proper splits, repeated.
    mixed_runs = {}
    for seed in range(args.seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout, real in MIXED.items():
            train_gans = [g for g in MIXED if g != heldout]
            train_reals = [MIXED[g] for g in train_gans]
            trm = np.isin(np.arange(len(groups)), tr) & np.isin(groups, train_gans + train_reals)
            vam = np.isin(np.arange(len(groups)), va) & np.isin(groups, train_gans + train_reals)
            tem = np.isin(np.arange(len(groups)), te) & (
                (groups == heldout) | (groups == real)
            )
            ytr = np.isin(groups[trm], train_gans).astype(np.int64)
            yva = np.isin(groups[vam], train_gans).astype(np.int64)
            yte = (groups[tem] == heldout).astype(np.int64)
            sc, clf = fit(x_clip[trm], ytr, x_clip[vam], yva, seed)
            p_clip = predict(sc, clf, x_clip[tem])
            sc, clf = fit(x_patch[trm], ytr, x_patch[vam], yva, seed)
            p_lin = predict(sc, clf, x_patch[tem])
            p_rf = fit_rf(x_patch[trm], ytr, x_patch[tem])
            gp = gate_all[tem]
            for name, p in (
                ("clip", p_clip), ("patch_linear", p_lin), ("patch_rf", p_rf),
                ("gated_linear", gp * p_lin + (1 - gp) * p_clip),
                ("gated_rf", gp * p_rf + (1 - gp) * p_clip),
            ):
                mixed_runs.setdefault((heldout, name), []).append(
                    float(roc_auc_score(yte, p))
                )
    out["mixed_six"] = {
        heldout: {
            name: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for (h, name), v in mixed_runs.items() if h == heldout
        }
        for heldout in MIXED
    }
    out["mixed_six_macro"] = {
        name: float(np.mean([
            out["mixed_six"][g][name]["mean"] for g in MIXED
        ]))
        for name in ("clip", "patch_linear", "patch_rf", "gated_linear", "gated_rf")
    }

    # Real-real source control on the proper StyleGAN test rows.
    tr, va, te = stratified_split(groups, conditions, 0)
    te_mask = np.isin(np.arange(len(groups)), te)
    style_mask = te_mask & ((groups == "styleGAN") | (groups == "ffhq"))
    ystyle = (groups[style_mask] == "styleGAN").astype(np.int64)
    for other in ("celebahq", "afhq", "imagenet"):
        trm = np.isin(np.arange(len(groups)), tr) & (
            (groups == "ffhq") | (groups == other)
        )
        ysrc = (groups[trm] == other).astype(np.int64)
        p = fit_rf(x_patch[trm], ysrc, x_patch[style_mask])
        out["controls"][f"{other}->styleGAN_rf"] = float(
            roc_auc_score(ystyle, p)
        )
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

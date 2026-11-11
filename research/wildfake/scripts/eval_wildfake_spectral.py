"""Evaluate WildFake spectral features alone and fused with CLIP+DINO."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_wildfake import fit, predict, stratified_split
from eval_wildfake_gan_transfer import PAIRS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAN = {"BigGAN", "starGAN", "styleGAN", "DF-GAN", "GALIP", "GigaGAN"}
OTHER = {"VQGAN", "VQVAE", "MAGE", "MAE"}


def macro_by_family(heldout):
    gan = [v for k, v in heldout.items() if k in GAN]
    other = [v for k, v in heldout.items() if k in OTHER]
    diff = [v for k, v in heldout.items() if k not in GAN and k not in OTHER]
    return {
        "macro": float(np.mean(list(heldout.values()))),
        "gan": float(np.mean(gan)),
        "diffusion": float(np.mean(diff)),
        "other": float(np.mean(other)),
        "min": min(heldout.items(), key=lambda kv: kv[1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectral", default=os.path.join(HERE, "kaggle_outputs", "wildfake_spectral.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_spectral_eval.json"))
    args = ap.parse_args()
    s = np.load(args.spectral, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    if "index" in s.files:
        idx = s["index"].astype(np.int64)
    else:
        # The first spectral kernel processed the same files/batches without
        # writing an index. Exact metadata equality confirms positional
        # alignment with the CLIP+DINO cache.
        assert np.array_equal(c["group"], s["group"])
        assert np.array_equal(c["y"], s["y"])
        idx = np.arange(len(s["y"]), dtype=np.int64)
    assert len(idx) == len(s["y"]) == len(s["group"])
    assert np.array_equal(c["group"][idx], s["group"])
    assert np.array_equal(c["y"][idx], s["y"])
    y = (s["y"] == 0).astype(np.int64)
    groups = s["group"].astype(str)
    conditions = s["condition"].astype(str)
    x_spec = s["features"].astype(np.float32)
    x_clip = np.c_[c["l10"][idx], c["dino"][idx]]
    print("spectral", x_spec.shape, "clip", x_clip.shape)

    tr, va, te = stratified_split(groups, conditions, 0)
    real_te = y[te] == 0
    result = {}
    for name, x in (
        ("spectral", x_spec),
        ("clip_dino", x_clip),
        ("fusion", np.c_[x_clip, x_spec]),
    ):
        sc, clf = fit(x[tr], y[tr], x[va], y[va], 0)
        p = predict(sc, clf, x[te])
        per = {}
        for g in sorted(set(groups[te][~real_te])):
            mask = ((groups[te] == g) & ~real_te) | real_te
            per[g] = float(roc_auc_score(y[te][mask], p[mask]))
        result[name] = {
            "pooled": float(roc_auc_score(y[te], p)),
            "per_generator": per,
            **macro_by_family(per),
        }
        print(name, "pooled", result[name]["pooled"],
              "macro", result[name]["macro"],
              "gan", result[name]["gan"],
              "diffusion", result[name]["diffusion"])

    # Spectral-only and fusion LOGO.
    for name, x in (("spectral", x_spec), ("fusion", np.c_[x_clip, x_spec])):
        heldout = {}
        for g in sorted(set(groups[y == 1])):
            trm = (y[tr] == 0) | (groups[tr] != g)
            vam = (y[va] == 0) | (groups[va] != g)
            tem = (y[te] == 0) | (groups[te] == g)
            sc, clf = fit(x[tr][trm], y[tr][trm], x[va][vam], y[va][vam], 0)
            p = predict(sc, clf, x[te][tem])
            heldout[g] = float(roc_auc_score(y[te][tem], p))
        result[name + "_logo"] = {
            "per_generator": heldout,
            **macro_by_family(heldout),
        }
        print(name, "logo", result[name + "_logo"])

    # Content-matched GAN transfer with spectral features.
    transfer = {}
    for train_name, (real_train, fake_train) in PAIRS.items():
        rtr = np.flatnonzero((groups == real_train) & (y == 0))
        ftr = np.flatnonzero((groups == fake_train) & (y == 1))
        if not len(rtr) or not len(ftr):
            continue
        transfer[train_name] = {}
        for test_name, (real_test, fake_test) in PAIRS.items():
            rte = np.flatnonzero((groups == real_test) & (y == 0))
            fte = np.flatnonzero((groups == fake_test) & (y == 1))
            rng = np.random.RandomState(0)
            n = min(len(rtr), len(ftr), 500)
            rr = rng.choice(rtr, n, replace=False)
            ff = rng.choice(ftr, n, replace=False)
            ids = np.r_[rr, ff]
            yy = np.r_[np.zeros(n), np.ones(n)]
            perm = rng.permutation(len(ids))
            cut = int(0.8 * len(perm))
            sc, clf = fit(x_spec[ids[perm[:cut]]], yy[perm[:cut]],
                          x_spec[ids[perm[cut:]]], yy[perm[cut:]], 0)
            xt = np.r_[rte, fte]
            yt = np.r_[np.zeros(len(rte)), np.ones(len(fte))]
            transfer[train_name][test_name] = float(roc_auc_score(
                yt, predict(sc, clf, x_spec[xt])
            ))
    result["gan_transfer"] = transfer

    # Real-source control: spectral vs CLIP+DINO.
    def source_auc(x):
        xr = x[y == 0]
        # Six-way real-source classifier with cross-validation.
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        yy = groups[y == 0]
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"),
        )
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        return float(cross_val_score(clf, xr, yy, cv=cv, scoring="accuracy").mean())

    result["controls"] = {
        "real_source_accuracy_spectral": source_auc(x_spec),
        "real_source_accuracy_clip": source_auc(x_clip),
    }
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

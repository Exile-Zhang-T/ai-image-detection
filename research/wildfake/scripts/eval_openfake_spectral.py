"""Evaluate spectral/noise-residual features on OpenFakeTiny.

The spectral cache covers the 1,250-row core-train split, which is the first
half of the merged CLIP cache. Rows were checked to match exactly by label and
model order. We compare spectral-only, CLIP-only, and their concatenation, and
run two controls: real-source classification and generator-family prediction.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILY_PATTERNS = (
    ("illustrious", "illustrious"), ("z-image", "z-image"), ("flux", "flux"),
    ("gpt-image", "gpt-image"), ("midjourney", "midjourney"),
    ("stable-diffusion", "sd"), ("sdxl", "sdxl"), ("sd-", "sd"),
    ("veo", "veo"), ("wan", "wan"), ("recraft", "recraft"),
    ("imagen", "imagen"), ("dalle", "dalle"), ("qwen", "qwen"),
    ("hidream", "hidream"), ("ideogram", "ideogram"), ("lumina", "lumina"),
    ("aurora", "aurora"), ("seedream", "seedream"),
    ("nano-banana", "nano-banana"), ("frames", "frames"),
    ("halfmoon", "halfmoon"),
)


def family(model):
    name = model.lower()
    for needle, label in FAMILY_PATTERNS:
        if needle in name:
            return label
    return name.split("-")[0]


def fit_probe(x, y, xv, yv, xt, seed):
    sc = StandardScaler().fit(x)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=5000, class_weight="balanced", random_state=seed
        ).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return best[1].predict_proba(sc.transform(xt))[:, 1]


def groups_for(y, models, seen):
    out = {}
    for name, mask in (
        ("pooled", np.ones(len(y), bool)),
        ("seen_family", np.isin(models, seen) | (y == 0)),
        ("unseen_family", ~np.isin(models, seen) | (y == 0)),
    ):
        out[name] = (y[mask], mask)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectral", default=os.path.join(HERE, "results", "openfake_spectral.npz"))
    ap.add_argument("--clip", default=os.path.join(HERE, "results", "openfake_features_kaggle.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "openfake_spectral_eval.json"))
    args = ap.parse_args()

    s = np.load(args.spectral, allow_pickle=True)
    c = np.load(args.clip, allow_pickle=True)
    y = s["train_y"].astype(np.int64)
    yt = s["test_y"].astype(np.int64)
    models = s["test_model"].astype(str)
    train_models = s["train_model"].astype(str)
    seen_families = {family(m) for m in train_models}
    fake_test_models = sorted(set(models[yt == 1]))
    seen_models = [m for m in fake_test_models if family(m) in seen_families]
    unseen_models = [m for m in fake_test_models if family(m) not in seen_families]

    n_train = len(y)
    clip_x = np.c_[c["train_l10"][:n_train], c["train_dino"][:n_train]]
    clip_xt = np.c_[c["test_l10"], c["test_dino"]]
    assert np.array_equal(c["train_y"][:n_train], y)
    assert np.array_equal(c["test_y"], yt)

    blocks = {
        "spectral_png": s["train_png"],
        "spectral_jpeg": s["train_jpeg"],
        "clip": clip_x,
        "clip+spectral_png": np.c_[clip_x, s["train_png"]],
        "clip+spectral_jpeg": np.c_[clip_x, s["train_jpeg"]],
    }
    test_blocks = {
        "spectral_png": s["test_png"],
        "spectral_jpeg": s["test_jpeg"],
        "clip": clip_xt,
        "clip+spectral_png": np.c_[clip_xt, s["test_png"]],
        "clip+spectral_jpeg": np.c_[clip_xt, s["test_jpeg"]],
    }

    results = {}
    for name, x in blocks.items():
        rows = []
        xt = test_blocks[name]
        for seed in range(args.seeds):
            rng = np.random.RandomState(seed)
            idx = rng.permutation(len(y))
            tr, va = idx[: int(0.8 * len(idx))], idx[int(0.8 * len(idx)):]
            p = fit_probe(x[tr], y[tr], x[va], y[va], xt, seed)
            row = {}
            for group, (yg, mask) in groups_for(yt, models, seen_models).items():
                row[group] = float(roc_auc_score(yg, p[mask]))
            rows.append(row)
        results[name] = {
            group: {
                "auroc_mean": float(np.mean([r[group] for r in rows])),
                "auroc_std": float(np.std([r[group] for r in rows])),
            }
            for group in ("pooled", "seen_family", "unseen_family")
        }
        print(name, results[name])

    # Nonlinear check on the 28 spectral features.
    rf_rows = []
    for seed in range(min(args.seeds, 3)):
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(y))
        tr, va = idx[: int(0.8 * len(idx))], idx[int(0.8 * len(idx)):]
        rf = RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, class_weight="balanced",
            random_state=seed, n_jobs=-1,
        ).fit(s["train_png"][tr], y[tr])
        p = rf.predict_proba(s["test_png"])[:, 1]
        rf_rows.append(float(roc_auc_score(yt, p)))
    results["random_forest_spectral_png"] = {
        "pooled": {
            "auroc_mean": float(np.mean(rf_rows)),
            "auroc_std": float(np.std(rf_rows)),
        }
    }

    # Control 1: real-source classification (LAION/Pexels -> ImageNet/DOCCI).
    def source_control(x_train, x_test):
        xr = x_train[y == 0]
        xtr = x_test[yt == 0]
        yy = np.r_[np.zeros(len(xr)), np.ones(len(xtr))]
        xx = np.r_[xr, xtr]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"),
        )
        return float(cross_val_score(clf, xx, yy, cv=cv, scoring="roc_auc").mean())

    # Control 2: coarse generator-family prediction on fake rows, train->test.
    def family_control(x_train, x_test, models_train, models_test):
        tr = y == 1
        te = yt == 1
        ftr = np.asarray([family(m) for m in models_train[tr]])
        fte = np.asarray([family(m) for m in models_test[te]])
        keep = np.isin(fte, sorted(set(ftr)))
        clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")
        sc = StandardScaler().fit(x_train[tr])
        clf.fit(sc.transform(x_train[tr]), ftr)
        pred = clf.predict(sc.transform(x_test[te][keep]))
        vals, counts = np.unique(fte[keep], return_counts=True)
        majority = float(counts.max() / len(fte[keep]))
        return {
            "accuracy": float(accuracy_score(fte[keep], pred)),
            "macro_f1": float(f1_score(fte[keep], pred, average="macro")),
            "majority": majority,
            "n": int(keep.sum()),
        }

    results["controls"] = {
        "real_source_spectral_png": source_control(s["train_png"], s["test_png"]),
        "real_source_clip": source_control(clip_x, clip_xt),
        "generator_family_spectral_png": family_control(
            s["train_png"], s["test_png"], train_models, models
        ),
        "generator_family_clip": family_control(
            clip_x, clip_xt, train_models, models
        ),
    }

    # Feature-group ablation, spectral PNG only.
    groups = {
        "residual": list(range(0, 4)),
        "radial": list(range(4, 12)),
        "autocorr": list(range(12, 18)),
        "spatial_peak": list(range(18, 22)),
        "chroma_grid": list(range(22, 28)),
    }
    results["feature_groups"] = {}
    for name, cols in groups.items():
        vals = []
        for seed in range(args.seeds):
            rng = np.random.RandomState(seed)
            idx = rng.permutation(len(y))
            tr, va = idx[: int(0.8 * len(idx))], idx[int(0.8 * len(idx)):]
            x = s["train_png"][:, cols]
            p = fit_probe(x[tr], y[tr], x[va], y[va], s["test_png"][:, cols], seed)
            vals.append(float(roc_auc_score(yt, p)))
        results["feature_groups"][name] = {
            "auroc_mean": float(np.mean(vals)),
            "auroc_std": float(np.std(vals)),
        }

    out = {
        "protocol": {
            "n_train": int(n_train),
            "n_test": int(len(yt)),
            "seen_models": seen_models,
            "unseen_models": unseen_models,
            "feature_names": s["feature_names"].tolist(),
            "seeds": args.seeds,
        },
        "results": results,
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

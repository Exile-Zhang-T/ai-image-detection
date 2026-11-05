"""Evaluate frozen CLIP+DINO on OpenFakeTiny's disjoint-model test split.

The test split contains real images from ImageNet/DOCCI and fake images from
generators that do not occur in the training split. For each generator we
compare its fakes against *all* test reals, which is the relevant question for
an unseen-generator detector. Per-generator AUROC is reported alongside the
pooled number because pooling can hide a generator that fails badly.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_REAL_SOURCES = {"laion", "pexels"}
FAMILY_PATTERNS = (
    ("illustrious", "illustrious"),
    ("z-image", "z-image"),
    ("flux", "flux"),
    ("gpt-image", "gpt-image"),
    ("midjourney", "midjourney"),
    ("stable-diffusion", "sd"),
    ("sdxl", "sdxl"),
    ("sd-", "sd"),
    ("veo", "veo"),
    ("wan", "wan"),
    ("recraft", "recraft"),
    ("imagen", "imagen"),
    ("dalle", "dalle"),
    ("qwen", "qwen"),
    ("hidream", "hidream"),
    ("ideogram", "ideogram"),
    ("lumina", "lumina"),
    ("aurora", "aurora"),
    ("seedream", "seedream"),
    ("nano-banana", "nano-banana"),
    ("frames", "frames"),
    ("halfmoon", "halfmoon"),
)


def family(model):
    name = model.lower()
    for needle, label in FAMILY_PATTERNS:
        if needle in name:
            return label
    return name.split("-")[0]


def features(z, split):
    return np.c_[z[split + "_l10"], z[split + "_dino"]]


def normalized_labels(z):
    """Return y with the repository convention y=1=fake.

    The first OpenFake cache accidentally encoded real as 1. Detect that
    cache from its real-source rows and flip both splits together.
    """
    y_train = z["train_y"].astype(np.int64).copy()
    y_test = z["test_y"].astype(np.int64).copy()
    real_rows = np.isin(z["train_model"], sorted(TRAIN_REAL_SOURCES))
    flipped = bool(real_rows.any() and y_train[real_rows].mean() > 0.5)
    if flipped:
        y_train = 1 - y_train
        y_test = 1 - y_test
    return y_train, y_test, flipped


def tpr_at_fpr(y, p, target=0.01):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(target, fpr, tpr))


def stratified_bootstrap_auc(y, p, n_boot=500, seed=0):
    """CI that resamples fakes and reals separately, preserving class sizes."""
    rng = np.random.RandomState(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    vals = []
    for _ in range(n_boot):
        idx = np.r_[
            rng.choice(pos, len(pos), replace=True),
            rng.choice(neg, len(neg), replace=True),
        ]
        vals.append(roc_auc_score(y[idx], p[idx]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "openfake_features.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--min-model-n", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--no-refit-full", dest="refit_full", action="store_false")
    ap.set_defaults(refit_full=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "openfake_eval.json"))
    args = ap.parse_args()

    z = np.load(args.cache, allow_pickle=True)
    y_train, y_test, label_flipped = normalized_labels(z)
    x, y = features(z, "train"), y_train
    xt, yt = features(z, "test"), y_test
    test_models = z["test_model"].astype(str)
    train_models = z["train_model"].astype(str)
    real_test = yt == 0
    has_reddit = "reddit_l10" in z.files
    if has_reddit:
        xr, yr = features(z, "reddit"), z["reddit_y"].astype(np.int64)

    runs = []
    reddit_runs = []
    group_runs = {"seen_family": [], "unseen_family": []}
    per_model_runs = {}
    seen_families = {family(m) for m in train_models}
    fake_test_models = sorted(set(test_models[~real_test]))
    model_is_seen = {m: family(m) in seen_families for m in fake_test_models}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(x))
        n_val = max(50, int(round(args.val_frac * len(x))))
        tr, va = idx[:-n_val], idx[-n_val:]
        sc = StandardScaler().fit(x[tr])
        best = None
        for C in (0.001, 0.01, 0.1, 1.0):
            clf = LogisticRegression(
                C=C,
                max_iter=5000,
                class_weight="balanced",
                random_state=seed,
            ).fit(sc.transform(x[tr]), y[tr])
            auc = roc_auc_score(y[va], clf.predict_proba(sc.transform(x[va]))[:, 1])
            if best is None or auc > best[0]:
                best = (auc, clf, C)
        if args.refit_full:
            sc_eval = StandardScaler().fit(x)
            clf_eval = LogisticRegression(
                C=best[2],
                max_iter=5000,
                class_weight="balanced",
                random_state=seed,
            ).fit(sc_eval.transform(x), y)
        else:
            sc_eval, clf_eval = sc, best[1]
        p = clf_eval.predict_proba(sc_eval.transform(xt))[:, 1]
        runs.append(
            {
                "seed": seed,
                "C": best[2],
                "val_auroc": float(best[0]),
                "test_auroc": float(roc_auc_score(yt, p)),
                "test_ci95": stratified_bootstrap_auc(yt, p, args.bootstrap, seed),
                "test_tpr_at_fpr1": tpr_at_fpr(yt, p),
            }
        )
        for group in group_runs:
            wanted = group == "seen_family"
            models = [m for m in fake_test_models if model_is_seen[m] == wanted]
            fm = np.isin(test_models, models) & ~real_test
            if fm.sum() >= 20:
                mask = fm | real_test
                group_runs[group].append(
                    {
                        "n_fake": int(fm.sum()),
                        "auroc": float(roc_auc_score(yt[mask], p[mask])),
                    }
                )
        if has_reddit:
            pr = clf_eval.predict_proba(sc_eval.transform(xr))[:, 1]
            threshold_1 = float(np.quantile(p[real_test], 0.99))
            threshold_5 = float(np.quantile(p[real_test], 0.95))
            reddit_runs.append(
                {
                    "seed": seed,
                    "auc": float(roc_auc_score(yr, pr)),
                    "real_fpr_at_core_real_fpr1": float(
                        np.mean(pr[yr == 0] > threshold_1)
                    ),
                    "fake_tpr_at_core_real_fpr1": float(
                        np.mean(pr[yr == 1] > threshold_1)
                    ),
                    "real_fpr_at_core_real_fpr5": float(
                        np.mean(pr[yr == 0] > threshold_5)
                    ),
                    "fake_tpr_at_core_real_fpr5": float(
                        np.mean(pr[yr == 1] > threshold_5)
                    ),
                }
            )

        for model in sorted(set(test_models[~real_test])):
            fm = (test_models == model) & ~real_test
            if fm.sum() < args.min_model_n:
                continue
            mask = fm | real_test
            per_model_runs.setdefault(model, []).append(
                {
                    "n_fake": int(fm.sum()),
                    "auroc": float(roc_auc_score(yt[mask], p[mask])),
                    "ci95": stratified_bootstrap_auc(yt[mask], p[mask], args.bootstrap, seed),
                    "tpr_at_fpr1": tpr_at_fpr(yt[mask], p[mask]),
                }
            )

    per_model = {}
    for model, rows in per_model_runs.items():
        per_model[model] = {
            "n_fake": rows[0]["n_fake"],
            "family": family(model),
            "seen_family_in_train": model_is_seen[model],
            "auroc_mean": float(np.mean([r["auroc"] for r in rows])),
            "auroc_std": float(np.std([r["auroc"] for r in rows])),
            "ci95_low_mean": float(np.mean([r["ci95"][0] for r in rows])),
            "ci95_high_mean": float(np.mean([r["ci95"][1] for r in rows])),
            "tpr_at_fpr1_mean": float(np.mean([r["tpr_at_fpr1"] for r in rows])),
        }

    reliable = [v["auroc_mean"] for v in per_model.values() if v["n_fake"] >= 20]
    out = {
        "protocol": {
            "label_convention": "y=1 is fake",
            "old_cache_labels_flipped": label_flipped,
            "n_train": int(len(x)),
            "n_train_fake": int(y.sum()),
            "n_test": int(len(xt)),
            "n_test_fake": int(yt.sum()),
            "n_reddit": int(len(xr)) if has_reddit else 0,
            "n_reddit_fake": int(yr.sum()) if has_reddit else 0,
            "train_real_sources": sorted(set(train_models[y == 0].tolist()))[:20],
            "test_real_sources": sorted(set(test_models[real_test].tolist())),
            "val_frac": args.val_frac,
            "seeds": args.seeds,
        },
        "runs": runs,
        "summary": {
            "auroc_mean": float(np.mean([r["test_auroc"] for r in runs])),
            "auroc_std": float(np.std([r["test_auroc"] for r in runs])),
            "tpr_at_fpr1_mean": float(np.mean([r["test_tpr_at_fpr1"] for r in runs])),
            "macro_auroc_mean_n20": float(np.mean(reliable)) if reliable else None,
            "family_groups": {
                group: {
                    "n_fake": int(rows[0]["n_fake"]) if rows else 0,
                    "auroc_mean": float(np.mean([r["auroc"] for r in rows])) if rows else None,
                    "auroc_std": float(np.std([r["auroc"] for r in rows])) if rows else None,
                }
                for group, rows in group_runs.items()
            },
            "reddit": {
                "auroc_mean": float(np.mean([r["auc"] for r in reddit_runs])) if reddit_runs else None,
                "real_fpr_at_core_real_fpr1_mean": float(
                    np.mean([r["real_fpr_at_core_real_fpr1"] for r in reddit_runs])
                ) if reddit_runs else None,
                "fake_tpr_at_core_real_fpr1_mean": float(
                    np.mean([r["fake_tpr_at_core_real_fpr1"] for r in reddit_runs])
                ) if reddit_runs else None,
                "real_fpr_at_core_real_fpr5_mean": float(
                    np.mean([r["real_fpr_at_core_real_fpr5"] for r in reddit_runs])
                ) if reddit_runs else None,
                "fake_tpr_at_core_real_fpr5_mean": float(
                    np.mean([r["fake_tpr_at_core_real_fpr5"] for r in reddit_runs])
                ) if reddit_runs else None,
            },
            "per_model": per_model,
        },
        "reddit_runs": reddit_runs,
    }
    print(json.dumps(out["summary"], indent=2))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

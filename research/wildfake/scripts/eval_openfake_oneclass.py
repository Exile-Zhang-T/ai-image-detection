"""No-fake-data baselines on OpenFakeTiny.

Question: can a detector fitted on real images alone transfer to generators
that were never seen? We compare three one-class scores with a supervised
CLIP+DINO probe under the same test split. This is a mechanism control, not a
new classifier: if one-class methods already work, synthetic-data diversity is
not the only route to unseen-generator detection.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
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


def features(z, split):
    return np.c_[z[split + "_l10"], z[split + "_dino"]]


def metrics(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "auroc": float(roc_auc_score(y, score)),
        "tpr_at_fpr1": float(np.interp(0.01, fpr, tpr)),
    }


def oneclass_scores(x_fit, x_eval, seed):
    sc = StandardScaler().fit(x_fit)
    fit = sc.transform(x_fit)
    ev = sc.transform(x_eval)

    cov = LedoitWolf().fit(fit)
    delta = fit - cov.location_
    # A held-out real set is not needed for the quadratic form.
    mahal = np.einsum("ij,jk,ik->i", ev - cov.location_, cov.precision_, ev - cov.location_)

    nn = NearestNeighbors(n_neighbors=10, n_jobs=-1).fit(fit)
    dist, _ = nn.kneighbors(ev, n_neighbors=10)
    knn = dist[:, -1]

    iso = IsolationForest(
        n_estimators=300, contamination="auto", random_state=seed, n_jobs=-1
    ).fit(fit)
    iso_score = -iso.score_samples(ev)
    return {"mahalanobis": mahal, "knn10": knn, "isolation_forest": iso_score}


def supervised_scores(x_fit, y_fit, x_val, y_val, x_eval, seed):
    sc = StandardScaler().fit(x_fit)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=5000, class_weight="balanced", random_state=seed
        ).fit(sc.transform(x_fit), y_fit)
        auc = roc_auc_score(y_val, clf.predict_proba(sc.transform(x_val))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return best[1].predict_proba(sc.transform(x_eval))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "openfake_features_kaggle.npz"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "openfake_oneclass.json"))
    args = ap.parse_args()

    z = np.load(args.cache, allow_pickle=True)
    x, y = features(z, "train"), z["train_y"].astype(np.int64)
    xt, yt = features(z, "test"), z["test_y"].astype(np.int64)
    xr, yr = features(z, "reddit"), z["reddit_y"].astype(np.int64)
    test_models = z["test_model"].astype(str)
    train_models = z["train_model"].astype(str)
    seen_families = {family(m) for m in train_models}
    fake_models = sorted(set(test_models[yt == 1]))
    seen_models = [m for m in fake_models if family(m) in seen_families]
    unseen_models = [m for m in fake_models if family(m) not in seen_families]
    real_test = yt == 0

    runs = {}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        real_idx = np.flatnonzero(y == 0)
        fake_idx = np.flatnonzero(y == 1)
        rng.shuffle(real_idx)
        rng.shuffle(fake_idx)
        real_fit = real_idx[: int(0.70 * len(real_idx))]
        real_val = real_idx[int(0.70 * len(real_idx)): int(0.85 * len(real_idx))]
        fake_fit = fake_idx[: int(0.8 * len(fake_idx))]
        fake_val = fake_idx[int(0.8 * len(fake_idx)):]
        # Supervised probe uses disjoint real and fake validation slices;
        # one-class methods use exactly the real-fit rows.
        x_sup = np.r_[x[real_fit], x[fake_fit]]
        y_sup = np.r_[np.zeros(len(real_fit)), np.ones(len(fake_fit))]
        x_val = np.r_[x[real_val], x[fake_val]]
        y_val = np.r_[np.zeros(len(real_val)), np.ones(len(fake_val))]
        scores = oneclass_scores(x[real_fit], xt, seed)
        scores["supervised"] = supervised_scores(
            x_sup, y_sup, x_val, y_val, xt, seed
        )
        reddit = oneclass_scores(x[real_fit], xr, seed)
        reddit["supervised"] = supervised_scores(
            x_sup, y_sup, x_val, y_val, xr, seed
        )
        for name in scores:
            p = scores[name]
            pr = reddit[name]
            threshold = float(np.quantile(p[real_test], 0.99))
            row = {
                "pooled": metrics(yt, p),
                "seen_family": metrics(
                    yt[np.isin(test_models, seen_models) | real_test],
                    p[np.isin(test_models, seen_models) | real_test],
                ),
                "unseen_family": metrics(
                    yt[np.isin(test_models, unseen_models) | real_test],
                    p[np.isin(test_models, unseen_models) | real_test],
                ),
                "reddit": {
                    "auroc": float(roc_auc_score(yr, pr)),
                    "real_fpr_at_core_real_fpr1": float(np.mean(pr[yr == 0] > threshold)),
                    "fake_tpr_at_core_real_fpr1": float(np.mean(pr[yr == 1] > threshold)),
                },
            }
            runs.setdefault(name, []).append(row)

    summary = {}
    for name, rows in runs.items():
        summary[name] = {}
        for group in ("pooled", "seen_family", "unseen_family"):
            summary[name][group] = {
                "auroc_mean": float(np.mean([r[group]["auroc"] for r in rows])),
                "auroc_std": float(np.std([r[group]["auroc"] for r in rows])),
                "tpr_at_fpr1_mean": float(np.mean([r[group]["tpr_at_fpr1"] for r in rows])),
            }
        summary[name]["reddit"] = {
            key: float(np.mean([r["reddit"][key] for r in rows]))
            for key in rows[0]["reddit"]
        }
    out = {
        "protocol": {
            "n_train_real_fit": int(len(np.flatnonzero(y == 0)) * 0.70),
            "n_train_fake_fit": int(len(np.flatnonzero(y == 1)) * 0.8),
            "seen_models": seen_models,
            "unseen_models": unseen_models,
            "seeds": args.seeds,
        },
        "summary": summary,
        "runs": runs,
    }
    print(json.dumps(summary, indent=2))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

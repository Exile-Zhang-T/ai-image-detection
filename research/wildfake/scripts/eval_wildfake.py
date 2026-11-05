"""Evaluate CLIP+DINO on WildFake-Sample.

Protocols:
  seen      stratified 70/15/15 split by group x condition; all generators
            occur in training (an upper bound, not a generalization claim).
  logo      leave-one-generator-out over the 26 fake groups.
  lorso     leave-one-real-source-out over the 6 real groups.

WildFake's `group` is the generator or real source. Its `family` column is a
transform family (JPEG/Blur/Noise/...), not a model family.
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


def load(path):
    z = np.load(path, allow_pickle=True)
    x = np.c_[z["l10"], z["dino"]]
    # The cache stores 0=fake, 1=real; this evaluator uses 1=fake.
    y_fake = (z["y"] == 0).astype(np.int64)
    return x, y_fake, z["group"].astype(str), z["condition"].astype(str)


def stratified_split(groups, conditions, seed, val_frac=0.15, test_frac=0.15):
    rng = np.random.RandomState(seed)
    tr, va, te = [], [], []
    for group in sorted(set(groups)):
        for condition in sorted(set(conditions)):
            idx = np.flatnonzero((groups == group) & (conditions == condition))
            rng.shuffle(idx)
            n = len(idx)
            n_test = max(1, int(round(test_frac * n)))
            n_val = max(1, int(round(val_frac * n)))
            te.extend(idx[:n_test])
            va.extend(idx[n_test:n_test + n_val])
            tr.extend(idx[n_test + n_val:])
    return np.asarray(tr), np.asarray(va), np.asarray(te)


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=4000, class_weight="balanced", random_state=seed
        ).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def predict(sc, clf, x):
    return clf.predict_proba(sc.transform(x))[:, 1]


def real_source_masks(y, groups, train_index, val_index, test_index, heldout):
    """Return strict leave-one-real-source-out masks.

    All fake rows are available for fitting and validation unless their
    generator is held out. Real rows from ``heldout`` appear only in test.
    """
    # This script uses 1=fake and 0=real.
    is_fake = y == 1
    matched_real = (y == 0) & (groups == heldout)
    other_real = (y == 0) & (groups != heldout)
    train = is_fake[train_index] | other_real[train_index]
    val = is_fake[val_index] | other_real[val_index]
    test = is_fake[test_index] | matched_real[test_index]
    return train, val, test


def evaluate_lorso(x, y, groups, conditions, seeds):
    """Evaluate strict leave-one-real-source-out over multiple seeds."""
    metric_names = (
        "auroc",
        "tpr_at_fpr1",
        "threshold_tpr_at_real_fpr1",
        "threshold_fpr",
    )
    runs = {
        str(source): {name: [] for name in metric_names}
        for source in sorted(set(groups[y == 0]))
    }
    for seed in range(seeds):
        tr, va, te = stratified_split(groups, conditions, seed)
        for heldout in sorted(runs):
            train_mask, val_mask, test_mask = real_source_masks(
                y, groups, tr, va, te, heldout
            )
            sc, clf = fit(
                x[tr][train_mask],
                y[tr][train_mask],
                x[va][val_mask],
                y[va][val_mask],
                seed,
            )
            p = predict(sc, clf, x[te][test_mask])
            yt = y[te][test_mask]
            threshold = float(
                np.quantile(
                    predict(sc, clf, x[va][val_mask & (y[va] == 0)]),
                    0.99,
                )
            )
            values = metrics(yt, p, yt == 0, threshold)
            for name in metric_names:
                runs[heldout][name].append(float(values[name]))
            print("lorso", seed, heldout, values, flush=True)
    return {
        source: {
            name: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "values": values,
            }
            for name, values in per_metric.items()
        }
        for source, per_metric in runs.items()
    }


def metrics(y, p, real_mask, threshold=None):
    fpr, tpr, _ = roc_curve(y, p)
    if threshold is None:
        threshold = float(np.quantile(p[real_mask], 0.99))
    return {
        "auroc": float(roc_auc_score(y, p)),
        "tpr_at_fpr1": float(np.interp(0.01, fpr, tpr)),
        "threshold_tpr_at_real_fpr1": float(np.mean(p[(y == 1) & ~real_mask] > threshold)),
        "threshold_fpr": float(np.mean(p[real_mask] > threshold)),
    }


def detail(y, p, groups, conditions, real_mask, threshold):
    out = {}
    fake_groups = sorted(set(groups[~real_mask]))
    for group in fake_groups:
        mask = ((groups == group) & ~real_mask) | real_mask
        out.setdefault("per_generator", {})[group] = metrics(
            y[mask], p[mask], real_mask[mask], threshold
        )
    for condition in sorted(set(conditions)):
        mask = conditions == condition
        if len(set(y[mask])) == 2:
            out.setdefault("per_condition", {})[condition] = metrics(
                y[mask], p[mask], real_mask[mask], threshold
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--protocol", choices=("seen", "logo", "lorso", "both"), default="both")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_eval.json"))
    args = ap.parse_args()
    x, y, groups, conditions = load(args.cache)
    real = y == 0
    fake_groups = sorted(set(groups[~real]))
    real_groups = sorted(set(groups[real]))
    print("n", len(y), "fake", int((~real).sum()), "real", int(real.sum()))
    print("generators", len(fake_groups), "real sources", len(real_groups))

    result = {
        "protocol": {
            "n": int(len(y)),
            "n_fake": int((~real).sum()),
            "n_real": int(real.sum()),
            "generators": fake_groups,
            "real_sources": real_groups,
            "conditions": sorted(set(conditions)),
            "seeds": args.seeds,
        },
        "protocols": {},
    }

    if args.protocol in ("seen", "both"):
        seen_runs = []
        for seed in range(args.seeds):
            tr, va, te = stratified_split(groups, conditions, seed)
            sc, clf = fit(x[tr], y[tr], x[va], y[va], seed)
            p = predict(sc, clf, x[te])
            real_te = y[te] == 0
            threshold = float(np.quantile(
                predict(sc, clf, x[va][y[va] == 0]), 0.99
            ))
            row = {
                "seed": seed,
                "pooled": metrics(y[te], p, real_te, threshold),
                **detail(y[te], p, groups[te], conditions[te], real_te, threshold),
            }
            seen_runs.append(row)
            print("seen", seed, row["pooled"])
        result["protocols"]["seen"] = seen_runs

    if args.protocol in ("logo", "both"):
        tr, va, te = stratified_split(groups, conditions, 0)
        logo = {}
        for heldout in fake_groups:
            train_mask = (y[tr] == 0) | (groups[tr] != heldout)
            val_mask = (y[va] == 0) | (groups[va] != heldout)
            test_mask = (y[te] == 0) | (groups[te] == heldout)
            sc, clf = fit(x[tr][train_mask], y[tr][train_mask],
                          x[va][val_mask], y[va][val_mask], 0)
            p = predict(sc, clf, x[te][test_mask])
            yt = y[te][test_mask]
            rt = yt == 0
            threshold = float(np.quantile(
                predict(sc, clf, x[va][val_mask & (y[va] == 0)]), 0.99
            ))
            logo[heldout] = {
                "n_fake": int((~rt).sum()),
                **metrics(yt, p, rt, threshold),
            }
            print("logo", heldout, logo[heldout]["auroc"], logo[heldout]["n_fake"])
        vals = [v["auroc"] for v in logo.values()]
        result["protocols"]["logo"] = {
            "heldout": logo,
            "summary": {
                "macro_auroc": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            },
        }

    if args.protocol in ("lorso", "both"):
        result["protocols"]["lorso"] = evaluate_lorso(
            x, y, groups, conditions, args.seeds
        )

    print(json.dumps(result["protocols"].get("logo", {}).get("summary", {}), indent=2))
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

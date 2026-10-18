"""Can a small calibration set from the target generator fix confidence?

Train the fused detector on real + BigGAN. For each unseen generator, reserve
30% of its data for calibration and evaluate on the remaining 70%.

Methods: raw threshold, temperature scaling, isotonic regression, and a threshold
chosen for a 1% false-positive rate on calibration reals.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p <= edges[i + 1] if i + 1 == bins else p < edges[i + 1])
        if m.sum() == 0:
            continue
        total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def fit_temperature(p, y):
    z = logit(p)

    def loss(logt):
        t = np.exp(logt)
        q = sigmoid(z / t)
        q = np.clip(q, 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    res = minimize_scalar(loss, bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def metrics(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {
        "ece": ece(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "acc": float((pred == y).mean()),
        "auroc": float(roc_auc_score(y, p)),
        "mean_conf": float(p.mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_3shard.npz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "recalibration.json"))
    args = ap.parse_args()

    z = np.load(args.cache)
    n = {s: len(z[s + "_y"]) for s in ["real", "biggan", "adm", "glide"]}
    rng = np.random.RandomState(0)
    ri, gi = rng.permutation(n["real"]), rng.permutation(n["biggan"])
    rtr, rte = ri[: n["real"] // 2], ri[int(n["real"] * 0.65):]
    gtr, gte = gi[: n["biggan"] // 2], gi[int(n["biggan"] * 0.65):]

    def X(name, idx):
        return np.c_[z[name + "_l10"][idx], z[name + "_dino_patch_std"][idx]]

    Xtr = np.r_[X("real", rtr), X("biggan", gtr)]
    ytr = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(
        sc.transform(Xtr), ytr)

    def scores(name, idx):
        return clf.predict_proba(sc.transform(X(name, idx)))[:, 1]

    results = {}
    print(f"{'target':8s} {'method':18s} {'ECE':>7s} {'ACC':>7s} {'Brier':>7s} {'AUROC':>7s}")
    for target in ["adm", "glide"]:
        idx = rng.permutation(n[target])
        cal, test = idx[: int(0.3 * len(idx))], idx[int(0.3 * len(idx)):]
        p_cal = scores(target, cal)
        # calibration labels: first half of the shuffled target index is treated as
        # real and the second half as fake (the cache stores separate groups, so
        # rebuild the label vector explicitly)
        n_fake = len(z[target + "_y"])
        # all target samples are fake by construction; add real calibration samples
        real_cal = rte[: len(rte) // 3]
        p_cal = np.r_[scores("real", real_cal), p_cal]
        y_cal = np.r_[np.zeros(len(real_cal)), np.ones(len(cal))]
        real_test = rte[len(rte) // 3:]
        p_test_real = scores("real", real_test)
        p_test_fake = scores(target, test)
        p_test = np.r_[p_test_real, p_test_fake]
        y_test = np.r_[np.zeros(len(real_test)), np.ones(len(test))]

        rows = {}
        rows["raw"] = metrics(y_test, p_test, 0.5)

        T = fit_temperature(p_cal, y_cal)
        p_temp_cal = sigmoid(logit(p_cal) / T)
        p_temp = sigmoid(logit(p_test) / T)
        rows["temperature"] = metrics(y_test, p_temp, 0.5)
        rows["temperature"]["T"] = T

        iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal, y_cal)
        rows["isotonic"] = metrics(y_test, iso.predict(p_test), 0.5)

        tau = np.quantile(p_cal[y_cal == 0], 0.99)
        rows["fpr1_threshold"] = metrics(y_test, p_test, tau)
        rows["fpr1_threshold"]["threshold"] = float(tau)

        results[target] = rows
        for name, m in rows.items():
            print(f"{target:8s} {name:18s} {m['ece']:7.3f} {m['acc']:7.3f} "
                  f"{m['brier']:7.3f} {m['auroc']:7.3f}")

    json.dump(results, open(args.out, "w"), indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Calibration of a source-trained detector on a held-out target shard."""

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

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))


def block(c, source, shard, n=300):
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + n)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


def extra(z, source):
    return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p <= edges[i + 1] if i == bins - 1 else p < edges[i + 1])
        if m.sum():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def metrics(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "ece": ece(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "acc": float(np.mean(pred == y)),
        "mean_conf": float(p.mean()),
    }


def fit_temperature(p, y):
    z = logit(p)
    def loss(logt):
        q = sigmoid(z / np.exp(logt))
        q = np.clip(q, 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    r = minimize_scalar(loss, bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "calibration_shift.json"))
    args = ap.parse_args()
    c = np.load(os.path.join(ROOT, "ai-image-detection", "experiments",
                             "features_3shard.npz"))
    s0 = np.load(os.path.join(HERE, "results", "multigen_features.npz"))
    s1 = np.load(os.path.join(HERE, "results", "multigen_shard1.npz"))
    real = np.r_[block(c, "real", 0), block(c, "real", 1)]
    big = np.r_[block(c, "biggan", 0), block(c, "biggan", 1)]
    vq = np.r_[extra(s0, "vqdm"), extra(s1, "vqdm")]
    xs = np.r_[real, big, vq]
    ys = np.r_[np.zeros(len(real)), np.ones(len(big) + len(vq))]
    target = {"adm": block(c, "adm", 2), "glide": block(c, "glide", 2)}
    rtest = block(c, "real", 2)
    out = {}
    for target_name, xfake in target.items():
        out[target_name] = {}
        for seed in range(args.seeds):
            rng = np.random.RandomState(seed)
            ri = rng.permutation(len(xs))
            tr, va = ri[:int(len(xs) * .7)], ri[int(len(xs) * .7):]
            sc = StandardScaler().fit(xs[tr])
            best = None
            for C in (0.001, 0.01, 0.1, 1.0):
                clf = LogisticRegression(C=C, max_iter=5000,
                                         class_weight="balanced",
                                         random_state=seed).fit(
                    sc.transform(xs[tr]), ys[tr]
                )
                auc = roc_auc_score(ys[va], clf.predict_proba(sc.transform(xs[va]))[:, 1])
                if best is None or auc > best[0]:
                    best = (auc, clf)
            clf = best[1]
            # Target calibration/test split.
            ni = rng.permutation(len(rtest))
            nj = rng.permutation(len(xfake))
            ncal = int(.3 * len(rtest))
            rcal, rtest_idx = ni[:ncal], ni[ncal:]
            fcal, ftest_idx = nj[:ncal], nj[ncal:]
            p_cal = np.r_[
                clf.predict_proba(sc.transform(rtest[rcal]))[:, 1],
                clf.predict_proba(sc.transform(xfake[fcal]))[:, 1],
            ]
            y_cal = np.r_[np.zeros(len(rcal)), np.ones(len(fcal))]
            p_test = np.r_[
                clf.predict_proba(sc.transform(rtest[rtest_idx]))[:, 1],
                clf.predict_proba(sc.transform(xfake[ftest_idx]))[:, 1],
            ]
            y_test = np.r_[np.zeros(len(rtest_idx)), np.ones(len(ftest_idx))]
            rows = {"raw": metrics(y_test, p_test, 0.5)}
            # Source-validation temperature.
            p_src_val = clf.predict_proba(sc.transform(xs[va]))[:, 1]
            T = fit_temperature(p_src_val, ys[va])
            rows["temperature"] = metrics(y_test, sigmoid(logit(p_test) / T), 0.5)
            rows["temperature"]["T"] = T
            iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal, y_cal)
            rows["isotonic"] = metrics(y_test, iso.predict(p_test), 0.5)
            tau = np.quantile(p_cal[y_cal == 0], .99)
            rows["fpr1_threshold"] = metrics(y_test, p_test, tau)
            rows["fpr1_threshold"]["threshold"] = float(tau)
            out[target_name][seed] = rows
    summary = {}
    print(f"{'target':8s} {'method':18s} {'AUROC':>7s} {'ECE':>7s} {'ACC':>7s} {'Brier':>7s}")
    for target_name, seeds in out.items():
        summary[target_name] = {}
        for method in ("raw", "temperature", "isotonic", "fpr1_threshold"):
            mean = {
                k: float(np.mean([seeds[s][method][k] for s in seeds]))
                for k in ("auroc", "ece", "acc", "brier")
            }
            summary[target_name][method] = mean
            print(f"{target_name:8s} {method:18s} {mean['auroc']:7.3f} "
                  f"{mean['ece']:7.3f} {mean['acc']:7.3f} {mean['brier']:7.3f}")
    with open(args.out, "w") as f:
        json.dump({"runs": out, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

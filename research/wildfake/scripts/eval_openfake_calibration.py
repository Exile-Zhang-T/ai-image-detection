"""Target-domain calibration on OpenFake Reddit."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def temperature(logits, y):
    def nll(t):
        z = logits / max(t, 1e-3)
        p = 1 / (1 + np.exp(-z))
        p = np.clip(p, 1e-8, 1 - 1e-8)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    res = minimize_scalar(nll, bounds=(0.05, 10), method="bounded")
    return float(res.x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "openfake_features_kaggle.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "openfake_calibration.json"))
    args = ap.parse_args()
    z = np.load(args.cache, allow_pickle=True)
    x = np.c_[z["train_l10"], z["train_dino"]]
    y = z["train_y"]
    xr = np.c_[z["reddit_l10"], z["reddit_dino"]]
    yr = z["reddit_y"]
    sc = StandardScaler().fit(x)
    clf = LogisticRegression(
        C=0.01, max_iter=5000, class_weight="balanced", random_state=0
    ).fit(sc.transform(x), y)
    logits_all = clf.decision_function(sc.transform(xr))
    runs = []
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        idx = np.arange(len(yr))
        pos, neg = idx[yr == 1], idx[yr == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        cal = np.r_[pos[: len(pos) // 2], neg[: len(neg) // 2]]
        test = np.r_[pos[len(pos) // 2:], neg[len(neg) // 2:]]
        row = {}
        for frac in (0.1, 0.3, 0.5):
            # Nested subset of the calibration half.
            c = []
            for cls in (0, 1):
                ids = cal[yr[cal] == cls]
                c.extend(ids[: max(2, int(frac * len(ids)))])
            c = np.asarray(c)
            lg = logits_all[c]
            yy = yr[c]
            t = temperature(lg, yy)
            p_temp = 1 / (1 + np.exp(-logits_all[test] / t))
            iso = IsotonicRegression(out_of_bounds="clip").fit(
                1 / (1 + np.exp(-lg)), yy
            )
            p_iso = iso.predict(1 / (1 + np.exp(-logits_all[test])))
            p_raw = 1 / (1 + np.exp(-logits_all[test]))
            # Threshold set to 1% FPR on calibration reals.
            for name, p in (("raw", p_raw), ("temp", p_temp), ("iso", p_iso)):
                pcal = {
                    "raw": 1 / (1 + np.exp(-lg)),
                    "temp": 1 / (1 + np.exp(-lg / t)),
                    "iso": iso.predict(1 / (1 + np.exp(-lg))),
                }[name]
                thr = float(np.quantile(pcal[yr[c] == 0], 0.99))
                row.setdefault(name, []).append({
                    "auroc": float(roc_auc_score(yr[test], p)),
                    "ece": ece(yr[test], p),
                    "brier": float(brier_score_loss(yr[test], p)),
                    "fpr": float(np.mean(p[yr[test] == 0] > thr)),
                    "tpr": float(np.mean(p[yr[test] == 1] > thr)),
                    "temperature": t,
                })
        runs.append(row)
    out = {}
    for name in ("raw", "temp", "iso"):
        out[name] = {
            key: float(np.mean([r[name][i][key] for r in runs for i in range(3)]))
            for key in ("auroc", "ece", "brier", "fpr", "tpr", "temperature")
        }
    print(json.dumps(out, indent=2))
    with open(args.out, "w") as fh:
        json.dump({"runs": runs, "summary": out}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

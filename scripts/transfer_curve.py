"""Does the orthogonal fraction predict transfer across generators?

Train on real + BigGAN, evaluate on five unseen generators. For each target:
  - cosine with the BigGAN direction
  - fraction of shift energy orthogonal to BigGAN
  - AUROC of the shared direction, the orthogonal residual, the oracle direction
  - AUROC of the trained probe
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = ["adm", "glide", "vqdm", "midjourney", "wukong"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def auc_dir(real, fake, d):
    d = unit(d)
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    return roc_auc_score(y, np.r_[real @ d, fake @ d])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_l10_all.npz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "transfer_curve.json"))
    args = ap.parse_args()

    z = np.load(args.cache)
    rng = np.random.RandomState(0)
    n = {s: len(z[s + "_y"]) for s in ["real", "biggan"] + TARGETS}
    fit = {s: rng.permutation(n[s])[: n[s] // 2] for s in n}
    test = {s: np.setdiff1d(np.arange(n[s]), fit[s]) for s in n}

    mean_real = z["real_l10"][fit["real"]].mean(0)
    d_bg = z["biggan_l10"][fit["biggan"]].mean(0) - mean_real
    u_bg = unit(d_bg)

    sc = StandardScaler().fit(np.r_[z["real_l10"][fit["real"]], z["biggan_l10"][fit["biggan"]]])
    ytr = np.r_[np.zeros(len(fit["real"])), np.ones(len(fit["biggan"]))]
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(
        sc.transform(np.r_[z["real_l10"][fit["real"]], z["biggan_l10"][fit["biggan"]]]), ytr)

    real_test = z["real_l10"][test["real"]]
    rows = []
    print(f"{'target':11s} {'n':>5s} {'cos':>6s} {'orth':>6s} "
          f"{'shared':>7s} {'resid':>7s} {'oracle':>7s} {'probe':>7s}")
    for g in TARGETS:
        d = z[g + "_l10"][fit[g]].mean(0) - mean_real
        a = float(d @ u_bg)
        r = d - a * u_bg
        orth = float(np.linalg.norm(r) ** 2 / (np.linalg.norm(d) ** 2 + 1e-12))
        fake_test = z[g + "_l10"][test[g]]
        shared = auc_dir(real_test, fake_test, u_bg)
        resid = auc_dir(real_test, fake_test, r)
        oracle = auc_dir(real_test, fake_test, d)
        Xte = np.r_[real_test, fake_test]
        yte = np.r_[np.zeros(len(real_test)), np.ones(len(fake_test))]
        probe = roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])
        print(f"{g:11s} {n[g]:5d} {float(unit(d) @ u_bg):6.3f} {orth:6.3f} "
              f"{shared:7.3f} {resid:7.3f} {oracle:7.3f} {probe:7.3f}")
        rows.append({"target": g, "n": n[g], "cos": float(unit(d) @ u_bg),
                     "orthogonal_fraction": orth, "auc_shared": float(shared),
                     "auc_residual": float(resid), "auc_oracle": float(oracle),
                     "auc_probe": float(probe)})

    x = np.array([r["orthogonal_fraction"] for r in rows])
    summary = {}
    print("\ncorrelation of orthogonal fraction with:")
    for key in ["auc_shared", "auc_residual", "auc_oracle", "auc_probe"]:
        y = np.array([r[key] for r in rows])
        pr, sr = pearsonr(x, y), spearmanr(x, y)
        summary[key] = {"pearson": [float(pr.statistic), float(pr.pvalue)],
                        "spearman": [float(sr.statistic), float(sr.pvalue)]}
        print(f"  {key:12s} Pearson r={pr.statistic:6.3f} (p={pr.pvalue:.3f})  "
              f"Spearman r={sr.statistic:6.3f} (p={sr.pvalue:.3f})")
    json.dump({"rows": rows, "correlations": summary}, open(args.out, "w"), indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

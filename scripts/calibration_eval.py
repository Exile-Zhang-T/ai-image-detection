"""Calibration of the final fused detector under generator shift.

Reports Brier score, expected calibration error (ECE) and mean confidence for
seen and unseen generators. A detector can rank well (high AUROC) and still be
badly calibrated.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i + 1 < bins else p <= edges[i + 1])
        if m.sum() == 0:
            continue
        total += (m.mean()) * abs(y[m].mean() - p[m].mean())
    return float(total)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_3shard.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "calibration.json"))
    args = ap.parse_args()

    z = np.load(args.cache)
    n = {s: len(z[s + "_y"]) for s in ["real", "biggan", "adm", "glide"]}
    rows = {"seen": [], "adm": [], "glide": []}

    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(n["real"]), rng.permutation(n["biggan"])
        rtr, rte = ri[: n["real"] // 2], ri[int(n["real"] * 0.65):]
        gtr = gi[: n["biggan"] // 2]
        gte = gi[int(n["biggan"] * 0.65):]

        def X(name, idx):
            return np.c_[z[name + "_l10"][idx], z[name + "_dino_patch_std"][idx]]

        Xtr = np.r_[X("real", rtr), X("biggan", gtr)]
        ytr = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(
            sc.transform(Xtr), ytr)

        for target in ["biggan", "adm", "glide"]:
            idx = gte if target == "biggan" else np.arange(n[target])
            Xte = np.r_[X("real", rte), X(target, idx)]
            y = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
            p = clf.predict_proba(sc.transform(Xte))[:, 1]
            key = "seen" if target == "biggan" else target
            rows[key].append({
                "brier": float(np.mean((p - y) ** 2)),
                "ece": ece(y, p),
                "mean_conf": float(p.mean()),
                "acc": float(((p >= 0.5) == y).mean()),
            })

    print(f"{'target':8s} {'Brier':>8s} {'ECE':>8s} {'mean conf':>10s} {'acc':>8s}")
    summary = {}
    for k, v in rows.items():
        b = np.mean([x["brier"] for x in v])
        e = np.mean([x["ece"] for x in v])
        c = np.mean([x["mean_conf"] for x in v])
        a = np.mean([x["acc"] for x in v])
        summary[k] = {"brier": float(b), "ece": float(e),
                      "mean_conf": float(c), "acc": float(a)}
        print(f"{k:8s} {b:8.3f} {e:8.3f} {c:10.3f} {a:8.3f}")
    json.dump(summary, open(args.out, "w"), indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

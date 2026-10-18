"""Multi-seed evaluation of the pilot pipelines.

Reuses cached features; no image decoding or CLIP inference.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["global", "patch_mean", "patch_std", "spectral"]


def fit(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for C in [0.001, 0.01, 0.1, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, ytr)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(yva, clf.predict_proba(B)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, sc, clf)
    return best[2], best[3]


def auc(sc, clf, X, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, sc.transform(X) @ clf.coef_[0] + clf.intercept_[0]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "experiments", "features_canon128_v2.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--keys", default="global,patch_mean,patch_std,spectral")
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "multiseed.json"))
    args = ap.parse_args()

    z = np.load(args.cache)
    global KEYS
    KEYS = [k.strip() for k in args.keys.split(",") if k.strip()]
    results = {k: {"seen": [], "adm": [], "glide": []} for k in KEYS}

    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        real = z["real_y"]
        gan = z["biggan_y"]
        ri = rng.permutation(len(real))
        gi = rng.permutation(len(gan))
        nr, ng = len(real), len(gan)
        rtr, rva, rte = ri[: nr // 2], ri[nr // 2: int(nr * 0.65)], ri[int(nr * 0.65):]
        gtr, gva, gte = gi[: ng // 2], gi[ng // 2: int(ng * 0.65)], gi[int(ng * 0.65):]

        for key in KEYS:
            Xr, Xg = z["real_" + key], z["biggan_" + key]
            Xtr = np.concatenate([Xr[rtr], Xg[gtr]])
            ytr = np.concatenate([real[rtr], gan[gtr]])
            Xva = np.concatenate([Xr[rva], Xg[gva]])
            yva = np.concatenate([real[rva], gan[gva]])
            sc, clf = fit(Xtr, ytr, Xva, yva)

            seen_X = np.concatenate([Xr[rte], Xg[gte]])
            seen_y = np.concatenate([real[rte], gan[gte]])
            results[key]["seen"].append(auc(sc, clf, seen_X, seen_y))

            for src in ["adm", "glide"]:
                X = z[src + "_" + key]
                y = np.concatenate([real[rte], z[src + "_y"]])
                results[key][src].append(auc(sc, clf,
                                             np.concatenate([Xr[rte], X]), y))
        print(f"seed {seed} done", flush=True)

    print("\n=== mean +- std AUROC over %d seeds ===" % args.seeds)
    print(f"{'features':12s} {'seen-BigGAN':>16s} {'unseen-ADM':>16s} {'unseen-GLIDE':>16s}")
    for k in KEYS:
        r = results[k]
        cells = []
        for split in ["seen", "adm", "glide"]:
            v = np.array(r[split])
            cells.append(f"{v.mean():.4f}+-{v.std():.4f}")
        print(f"{k:12s} " + " ".join(f"{c:>16s}" for c in cells))

    with open(args.out, "w") as f:
        json.dump({k: {s: v for s, v in d.items()} for k, d in results.items()}, f, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

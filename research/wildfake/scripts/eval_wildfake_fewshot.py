"""Few-shot adaptation curve for a genuinely new GAN.

Base detector is trained on all real sources and 25 of 26 generators. For a
held-out generator we then collect k labeled fakes and k matched real images,
fit a small specialized probe, and average it with the base detector. This
measures the label cost of covering a new generator, not zero-shot transfer.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from eval_wildfake import fit, predict, stratified_split

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = {
    "styleGAN": "ffhq",
    "starGAN": "celebahq",
    "DF-GAN": "afhq",
    "GALIP": "imagenet",
    "GigaGAN": "imagenet",
    "BigGAN": "imagenet",
}
KS = (1, 2, 5, 10, 20, 50, 100, 200, 400)


def fewshot_probe(x_fake, x_real, x_test):
    x = np.r_[x_fake, x_real]
    y = np.r_[np.ones(len(x_fake)), np.zeros(len(x_real))]
    sc = StandardScaler().fit(x)
    best_c = 0.1
    if len(x) >= 20:
        cv = StratifiedKFold(n_splits=min(5, len(x) // 2), shuffle=True, random_state=0)
        best = None
        for c in (0.001, 0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(
                C=c, max_iter=3000, class_weight="balanced", random_state=0
            )
            auc = cross_val_score(clf, sc.transform(x), y, cv=cv, scoring="roc_auc").mean()
            if best is None or auc > best[0]:
                best = (auc, c)
        best_c = best[1]
    clf = LogisticRegression(
        C=best_c, max_iter=3000, class_weight="balanced", random_state=0
    ).fit(sc.transform(x), y)
    return clf.predict_proba(sc.transform(x_test))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "kaggle_outputs", "wildfake_features.npz"))
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wildfake_fewshot.json"))
    args = ap.parse_args()
    z = np.load(args.cache, allow_pickle=True)
    x = np.c_[z["l10"], z["dino"]]
    y = (z["y"] == 0).astype(np.int64)
    groups = z["group"].astype(str)
    conditions = z["condition"].astype(str)
    tr, va, te = stratified_split(groups, conditions, 0)
    out = {}
    for fake_group, real_group in PAIRS.items():
        trm = (y[tr] == 0) | (groups[tr] != fake_group)
        vam = (y[va] == 0) | (groups[va] != fake_group)
        tem = (y[te] == 0) | (groups[te] == fake_group)
        sc, clf = fit(x[tr][trm], y[tr][trm], x[va][vam], y[va][vam], 0)
        p_base = predict(sc, clf, x[te][tem])
        yt = y[te][tem]
        base_auc = float(roc_auc_score(yt, p_base))
        fake_pool = np.flatnonzero(
            (groups == fake_group) & (y == 1) & np.isin(np.arange(len(y)), tr)
        )
        real_pool = np.flatnonzero(
            (groups == real_group) & (y == 0) & np.isin(np.arange(len(y)), tr)
        )
        rows = {"0": {"base": base_auc, "few": None, "ensemble": base_auc}}
        for k in KS:
            few_vals, ens_vals = [], []
            for draw in range(args.draws):
                rng = np.random.RandomState(draw)
                fi = rng.choice(fake_pool, k, replace=False)
                ri = rng.choice(real_pool, k, replace=False)
                p_few = fewshot_probe(x[fi], x[ri], x[te][tem])
                few_vals.append(float(roc_auc_score(yt, p_few)))
                ens_vals.append(float(roc_auc_score(yt, 0.5 * (p_base + p_few))))
            rows[str(k)] = {
                "base": base_auc,
                "few_mean": float(np.mean(few_vals)),
                "few_std": float(np.std(few_vals)),
                "ensemble_mean": float(np.mean(ens_vals)),
                "ensemble_std": float(np.std(ens_vals)),
            }
            print(fake_group, k, rows[str(k)])
        out[fake_group] = {"real_source": real_group, "curve": rows}
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

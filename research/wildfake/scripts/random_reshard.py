"""Pooled/randomized shard control."""

from __future__ import annotations

import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(ROOT, "ai-image-detection", "experiments", "features_3shard.npz")
OUT = os.path.join(HERE, "results", "random_reshard.json")


def main():
    c = np.load(CACHE)
    def f(source):
        return np.c_[c[source + "_l10"], c[source + "_dino_patch_std"]]
    r, g, a, l = f("real"), f("biggan"), f("adm"), f("glide")
    vals = {"adm": [], "glide": []}
    for seed in range(5):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(len(r)), rng.permutation(len(g))
        rtr, rva, rte = ri[:len(r) // 2], ri[len(r) // 2:int(len(r) * .65)], ri[int(len(r) * .65):]
        gtr, gva, gte = gi[:len(g) // 2], gi[len(g) // 2:int(len(g) * .65)], gi[int(len(g) * .65):]
        x = np.r_[r[rtr], g[gtr]]
        y = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
        xv = np.r_[r[rva], g[gva]]
        yv = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
        sc = StandardScaler().fit(x)
        best = None
        for C in (0.001, 0.01, 0.1, 1.0):
            clf = LogisticRegression(C=C, max_iter=4000,
                                     class_weight="balanced",
                                     random_state=seed).fit(sc.transform(x), y)
            auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
            if best is None or auc > best[0]:
                best = (auc, clf)
        clf = best[1]
        for target, fake in (("adm", a), ("glide", l)):
            xt = np.r_[r[rte], fake]
            yt = np.r_[np.zeros(len(rte)), np.ones(len(fake))]
            vals[target].append(
                float(roc_auc_score(yt, clf.predict_proba(sc.transform(xt))[:, 1]))
            )
    out = {
        target: {
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
            "values": v,
        }
        for target, v in vals.items()
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

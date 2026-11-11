"""Train on shards 0+1 (with VQDM) and test ADM/GLIDE shard 2."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
GROUPS = {
    "biggan": ("biggan",),
    "biggan_vqdm": ("biggan", "vqdm"),
    "all_available": ("biggan", "vqdm", "midjourney", "wukong"),
}


def cblock(c, source, shard):
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + 300)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


def f(z, source):
    return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    best = None
    for C in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced",
                                 random_state=seed).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "multigen_shard2.json"))
    args = ap.parse_args()
    c = np.load(os.path.join(ROOT, "ai-image-detection", "experiments",
                             "features_3shard.npz"))
    s0 = np.load(os.path.join(HERE, "results", "multigen_features.npz"))
    s1 = np.load(os.path.join(HERE, "results", "multigen_shard1.npz"))
    # Main shards 0+1, first 300 each. Extra cache shard 0/1 is already
    # aligned by source ordering.
    pools = {
        "real": np.r_[cblock(c, "real", 0), cblock(c, "real", 1)],
        "biggan": np.r_[cblock(c, "biggan", 0), cblock(c, "biggan", 1)],
        "vqdm": np.r_[f(s0, "vqdm"), f(s1, "vqdm")],
        "midjourney": f(s0, "midjourney"),
        "wukong": f(s0, "wukong"),
    }
    target_real = cblock(c, "real", 2)
    targets = {"adm": cblock(c, "adm", 2), "glide": cblock(c, "glide", 2)}
    runs = {g: {"adm": [], "glide": []} for g in GROUPS}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        real = pools["real"]
        ri = rng.permutation(len(real))
        rtr, rva, rte = ri[:300], ri[300:390], ri[390:690]
        xtr, xva = [real[rtr]], [real[rva]]
        ytr, yva = [np.zeros(len(rtr))], [np.zeros(len(rva))]
        # All target test reals come from shard 2; train reals are shards 0/1.
        xrte = cblock(c, "real", 2)
        for group, sources in GROUPS.items():
            group_xtr, group_xva = list(xtr), list(xva)
            group_ytr, group_yva = list(ytr), list(yva)
            for source in sources:
                x = pools[source]
                n = min(len(x), 300)
                idx = rng.permutation(len(x))
                group_xtr.append(x[idx[:n // 2]])
                group_xva.append(x[idx[n // 2:n // 2 + 45]])
                group_ytr.append(np.ones(n // 2))
                group_yva.append(np.ones(45))
            sc, clf = fit(np.r_[*group_xtr], np.r_[*group_ytr],
                          np.r_[*group_xva], np.r_[*group_yva], seed)
            for target, x in targets.items():
                # The target real test rows are fixed shard-2 rows, disjoint
                # from all training shards.
                y = np.r_[np.zeros(len(xrte)), np.ones(len(x))]
                test = np.r_[xrte, x]
                runs[group][target].append(
                    float(roc_auc_score(y, clf.predict_proba(sc.transform(test))[:, 1]))
                )
    summary = {}
    print(f"{'group':18s} {'ADM':>8s} {'GLIDE':>8s}")
    for group, row in runs.items():
        summary[group] = {
            target: {"mean": float(np.mean(v)), "values": v}
            for target, v in row.items()
        }
        print(f"{group:18s} {summary[group]['adm']['mean']:8.4f} "
              f"{summary[group]['glide']['mean']:8.4f}")
    with open(args.out, "w") as fh:
        json.dump({"groups": GROUPS, "runs": runs, "summary": summary}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

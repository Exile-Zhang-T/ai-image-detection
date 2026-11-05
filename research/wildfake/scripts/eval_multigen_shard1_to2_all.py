"""Train on all matched shard-1 families and test ADM/GLIDE shard 2."""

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
    "all": ("biggan", "vqdm", "midjourney", "wukong"),
}


def f(z, source):
    return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]


def cblock(c, source, shard):
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + 300)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    best = None
    for C in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=C, max_iter=5000,
                                 class_weight="balanced",
                                 random_state=seed).fit(sc.transform(x), y)
        auc = roc_auc_score(yv, clf.predict_proba(sc.transform(xv))[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "multigen_shard1_to2_all.json"))
    args = ap.parse_args()
    z = np.load(os.path.join(HERE, "results", "multigen_shard1.npz"))
    mj = np.load(os.path.join(HERE, "results", "multigen_mj_shard1.npz"))
    wk = np.load(os.path.join(HERE, "results", "multigen_wukong_shard1.npz"))
    c = np.load(os.path.join(ROOT, "ai-image-detection", "experiments",
                             "features_3shard.npz"))
    real = f(z, "real")
    target = {"adm": cblock(c, "adm", 2), "glide": cblock(c, "glide", 2)}
    rtest = cblock(c, "real", 2)
    runs = {g: {"adm": [], "glide": []} for g in GROUPS}
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        # Train source rows from shard 1; test targets from shard 2.
        xtr, xva = [real[:150]], [real[150:195]]
        ytr, yva = [np.zeros(150)], [np.zeros(45)]
        for source in GROUPS["all"]:
            cache = {"midjourney": mj, "wukong": wk}.get(source, z)
            x = f(cache, source)
            xtr.append(x[:150])
            xva.append(x[150:195])
            ytr.append(np.ones(150))
            yva.append(np.ones(45))
        # Build each group with the same source splits.
        source_arrays = {"real": real}
        for source in GROUPS["all"]:
            source_arrays[source] = f(
                {"midjourney": mj, "wukong": wk}.get(source, z), source
            )
        perms = {
            source: rng.permutation(len(x))
            for source, x in source_arrays.items()
        }
        for group, sources in GROUPS.items():
            real_idx = perms["real"]
            gx, gv = [real[real_idx[:150]]], [real[real_idx[150:195]]]
            gy, gyv = [np.zeros(150)], [np.zeros(45)]
            for source in sources:
                idx = perms[source]
                gx.append(source_arrays[source][idx[:150]])
                gv.append(source_arrays[source][idx[150:195]])
                gy.append(np.ones(150))
                gyv.append(np.ones(45))
            sc, clf = fit(np.r_[*gx], np.r_[*gy],
                          np.r_[*gv], np.r_[*gyv], seed)
            for name, fake in target.items():
                x = np.r_[rtest, fake]
                y = np.r_[np.zeros(len(rtest)), np.ones(len(fake))]
                runs[group][name].append(
                    float(roc_auc_score(y, clf.predict_proba(sc.transform(x))[:, 1]))
                )
    summary = {}
    print(f"{'group':14s} {'ADM':>8s} {'GLIDE':>8s}")
    for group, row in runs.items():
        summary[group] = {
            k: {"mean": float(np.mean(v)), "values": v}
            for k, v in row.items()
        }
        print(f"{group:14s} {summary[group]['adm']['mean']:8.4f} "
              f"{summary[group]['glide']['mean']:8.4f}")
    with open(args.out, "w") as fh:
        json.dump({"groups": GROUPS, "runs": runs, "summary": summary}, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

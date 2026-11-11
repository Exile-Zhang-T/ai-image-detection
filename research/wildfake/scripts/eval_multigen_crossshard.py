"""Cross-shard validation for multi-generator training."""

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
    "all_generators": ("biggan", "vqdm", "midjourney", "wukong"),
}


def block(z, source, shard, limit=300):
    if source in ("vqdm", "midjourney", "wukong"):
        return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + limit)
    return np.c_[z[source + "_l10"][sl], z[source + "_dino_patch_std"][sl]]


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    a, b = sc.transform(x), sc.transform(xv)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced",
                                 random_state=seed).fit(a, y)
        auc = roc_auc_score(yv, clf.predict_proba(b)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "multigen_crossshard.json"))
    args = ap.parse_args()
    extra = np.load(os.path.join(HERE, "results", "multigen_features.npz"))
    z = np.load(os.path.join(ROOT, "ai-image-detection", "experiments", "features_3shard.npz"))
    # Extra families only have shard 0. Train on shard-0 real+extras and test
    # real/ADM/GLIDE from all three shards.
    r0 = block(extra, "real", 0)
    runs = {}
    for shard in range(3):
        runs[shard] = {}
        for name, sources in GROUPS.items():
            vals = {"adm": [], "glide": []}
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                ri = rng.permutation(len(r0))
                rtr, rva, rte = ri[:150], ri[150:195], ri[195:]
                xtr, xva = [r0[rtr]], [r0[rva]]
                ytr, yva = [np.zeros(len(rtr))], [np.zeros(len(rva))]
                for source in sources:
                    x = block(extra, source, 0)
                    idx = rng.permutation(len(x))
                    xtr.append(x[idx[:150]])
                    xva.append(x[idx[150:195]])
                    ytr.append(np.ones(150))
                    yva.append(np.ones(45))
                sc, clf = fit(np.r_[*xtr], np.r_[*ytr],
                              np.r_[*xva], np.r_[*yva], seed)
                for target in ("adm", "glide"):
                    xt = block(z, target, shard)
                    xrte = block(z, "real", shard)[rte]
                    x = np.r_[xrte, xt]
                    y = np.r_[np.zeros(len(rte)), np.ones(len(xt))]
                    vals[target].append(
                        float(roc_auc_score(
                            y, clf.predict_proba(sc.transform(x))[:, 1]
                        ))
                    )
            runs[shard][name] = vals
    summary = {}
    print(f"{'group':18s} {'target':8s} {'mean':>8s} {'range':>8s}  shards")
    for name in GROUPS:
        summary[name] = {}
        for target in ("adm", "glide"):
            means = [float(np.mean(runs[s][name][target])) for s in range(3)]
            summary[name][target] = {
                "mean": float(np.mean(means)),
                "range": float(np.max(means) - np.min(means)),
                "values": means,
            }
            print(f"{name:18s} {target:8s} {summary[name][target]['mean']:8.4f} "
                  f"{summary[name][target]['range']:8.4f}  "
                  f"[{', '.join(f'{x:.3f}' for x in means)}]")
    with open(args.out, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

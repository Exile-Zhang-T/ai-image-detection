"""Full three-shard leave-one-generator-out with all available families."""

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
FAMILIES = ("biggan", "vqdm", "midjourney", "wukong")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "full_leaveout.json"))
    args = ap.parse_args()
    c = np.load(os.path.join(ROOT, "ai-image-detection", "experiments",
                             "features_3shard.npz"))
    # Extra-family caches, one per shard.
    caches = {
        0: {
            "vqdm": np.load(os.path.join(HERE, "results", "multigen_features.npz")),
            "midjourney": np.load(os.path.join(HERE, "results", "multigen_features.npz")),
            "wukong": np.load(os.path.join(HERE, "results", "multigen_features.npz")),
        },
        1: {
            "vqdm": np.load(os.path.join(HERE, "results", "multigen_shard1.npz")),
            "midjourney": np.load(os.path.join(HERE, "results", "multigen_mj_shard1.npz")),
            "wukong": np.load(os.path.join(HERE, "results", "multigen_wukong_shard1.npz")),
        },
        2: {
            "vqdm": np.load(os.path.join(HERE, "results", "multigen_shard2_features.npz")),
            "midjourney": np.load(os.path.join(HERE, "results", "multigen_mj_shard2.npz")),
            "wukong": np.load(os.path.join(HERE, "results", "multigen_wukong_shard2.npz")),
        },
    }

    def feature(source, shard):
        if source in ("real", "biggan", "adm", "glide"):
            start = shard * (4000 if source == "biggan" else 3000)
            sl = slice(start, start + 300)
            return np.c_[c[source + "_l10"][sl],
                         c[source + "_dino_patch_std"][sl]]
        z = caches[shard][source]
        return np.c_[z[source + "_l10"], z[source + "_dino_patch_std"]]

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

    runs = {}
    print(f"{'shard':5s} {'heldout':12s} {'biggan':>8s} {'others':>8s}")
    for shard in range(3):
        runs[shard] = {}
        real = feature("real", shard)
        for heldout in ("vqdm", "midjourney", "wukong"):
            groups = {
                "biggan": ("biggan",),
                "all_others": tuple(x for x in FAMILIES if x != heldout),
            }
            runs[shard][heldout] = {}
            for name, sources in groups.items():
                vals = []
                for seed in range(args.seeds):
                    rng = np.random.RandomState(seed)
                    ri = rng.permutation(300)
                    rtr, rva = ri[:150], ri[150:195]
                    xtr, xva = [real[rtr]], [real[rva]]
                    ytr, yva = [np.zeros(150)], [np.zeros(45)]
                    for source in sources:
                        x = feature(source, shard)
                        idx = rng.permutation(300)
                        xtr.append(x[idx[:150]])
                        xva.append(x[idx[150:195]])
                        ytr.append(np.ones(150))
                        yva.append(np.ones(45))
                    sc, clf = fit(np.r_[*xtr], np.r_[*ytr],
                                  np.r_[*xva], np.r_[*yva], seed)
                    x = np.r_[real[195:], feature(heldout, shard)]
                    y = np.r_[np.zeros(105), np.ones(300)]
                    vals.append(float(roc_auc_score(
                        y, clf.predict_proba(sc.transform(x))[:, 1]
                    )))
                runs[shard][heldout][name] = vals
            a = np.mean(runs[shard][heldout]["biggan"])
            b = np.mean(runs[shard][heldout]["all_others"])
            print(f"{shard:5d} {heldout:12s} {a:8.4f} {b:8.4f}")
    summary = {}
    for heldout in ("vqdm", "midjourney", "wukong"):
        summary[heldout] = {}
        for name in ("biggan", "all_others"):
            vals = [float(np.mean(runs[s][heldout][name])) for s in range(3)]
            summary[heldout][name] = {
                "mean": float(np.mean(vals)),
                "range": float(np.max(vals) - np.min(vals)),
                "shards": vals,
            }
    with open(args.out, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

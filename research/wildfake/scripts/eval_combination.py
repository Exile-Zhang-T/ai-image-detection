"""Evaluate CLIP+DINO plus the low-level process families on identical rows."""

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
LIMIT = 300


def clip_block(c, source: str, shard: int):
    start = shard * (4000 if source == "biggan" else 3000)
    sl = slice(start, start + LIMIT)
    return np.c_[c[source + "_l10"][sl], c[source + "_dino_patch_std"][sl]]


def low_block(blocks, source: str, shard: int):
    sl = slice(shard * LIMIT, (shard + 1) * LIMIT)
    pg, dep, ph, rs, co, sem = blocks
    return np.c_[
        pg[source + "_pg"][sl][:, 6:],
        dep[source + "_depth"][sl],
        ph[source + "_phase"][sl],
        rs[source + "_resp"][sl],
        co[source + "_color"][sl],
        sem[source + "_sem"][sl],
    ]


def fit(x, y, xv, yv, seed):
    sc = StandardScaler().fit(x)
    a, b = sc.transform(x), sc.transform(xv)
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=5000, class_weight="balanced", random_state=seed
        ).fit(a, y)
        auc = roc_auc_score(yv, clf.predict_proba(b)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=LIMIT)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "combination_eval.json"))
    args = ap.parse_args()
    results_dir = os.path.join(HERE, "results")
    pg = np.load(os.path.join(results_dir, "pg_3shard_800.npz"))
    dep = np.load(os.path.join(results_dir, "depth_canon_3shard_300.npz"))
    ph = np.load(os.path.join(results_dir, "phase_3shard_300.npz"))
    rs = np.load(os.path.join(results_dir, "response_canon_3shard_300.npz"))
    co = np.load(os.path.join(results_dir, "color_3shard_300.npz"))
    sem = np.load(os.path.join(results_dir, "semantic_3shard_300.npz"))
    c = np.load(os.path.join(ROOT, "ai-image-detection", "experiments",
                             "features_3shard.npz"))
    blocks = (pg, dep, ph, rs, co, sem)
    runs = {}
    for shard in range(3):
        data = {}
        for source in ("real", "biggan", "adm", "glide"):
            data[source] = (
                clip_block(c, source, shard),
                low_block(blocks, source, shard),
            )
        runs[shard] = {name: {} for name in ("clip", "low", "both")}
        for name in ("clip", "low", "both"):
            if name == "clip":
                get = lambda s: data[s][0]
            elif name == "low":
                get = lambda s: data[s][1]
            else:
                get = lambda s: np.c_[data[s][0], data[s][1]]
            r, g = get("real"), get("biggan")
            a, gl = get("adm"), get("glide")
            for seed in range(args.seeds):
                rng = np.random.RandomState(seed)
                ri, gi = rng.permutation(len(r)), rng.permutation(len(g))
                rtr, rva, rte = (
                    ri[:len(r) // 2],
                    ri[len(r) // 2:int(len(r) * 0.65)],
                    ri[int(len(r) * 0.65):],
                )
                gtr, gva, gte = (
                    gi[:len(g) // 2],
                    gi[len(g) // 2:int(len(g) * 0.65)],
                    gi[int(len(g) * 0.65):],
                )
                sc, clf = fit(
                    np.r_[r[rtr], g[gtr]],
                    np.r_[np.zeros(len(rtr)), np.ones(len(gtr))],
                    np.r_[r[rva], g[gva]],
                    np.r_[np.zeros(len(rva)), np.ones(len(gva))],
                    seed,
                )
                for target, fake in (("biggan", g), ("adm", a), ("glide", gl)):
                    idx = gte if target == "biggan" else np.arange(len(fake))
                    x = np.r_[r[rte], fake[idx]]
                    y = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
                    runs[shard][name].setdefault(target, []).append(
                        float(roc_auc_score(y, clf.predict_proba(sc.transform(x))[:, 1]))
                    )
    summary = {}
    print(f"{'target':8s} {'combination':10s} {'AUROC':>8s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        summary[target] = {}
        for name in ("clip", "low", "both"):
            vals = [float(np.mean(runs[s][name][target])) for s in runs]
            summary[target][name] = {
                "mean": float(np.mean(vals)),
                "range": float(np.max(vals) - np.min(vals)),
                "shards": [
                    {"mean": vals[s], "values": runs[s][name][target]}
                    for s in runs
                ],
            }
            print(f"{target:8s} {name:10s} {summary[target][name]['mean']:8.4f} "
                  f"{summary[target][name]['range']:8.4f}  "
                  f"[{', '.join(f'{x:.3f}' for x in vals)}]")
    with open(args.out, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

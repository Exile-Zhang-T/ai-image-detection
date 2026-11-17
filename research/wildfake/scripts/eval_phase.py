"""Evaluate phase-congruency features against a spectral baseline."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {
    "phase": list(range(17)),
    "spectral": list(range(17, 26)),
    "combined": list(range(26)),
}


def fit_probe(x_train, y_train, x_val, y_val, seed):
    sc = StandardScaler().fit(x_train)
    a, b = sc.transform(x_train), sc.transform(x_val)
    best = None
    for c in (0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=4000, class_weight="balanced", random_state=seed
        ).fit(a, y_train)
        auc = roc_auc_score(y_val, clf.predict_proba(b)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return sc, best[1]


def run_shard(phase, response, shard, limit, seeds):
    sl = slice(shard * limit, (shard + 1) * limit)
    def stack(key):
        return np.c_[phase[key + "_phase"][sl], response[key + "_resp"][sl, :9]]
    r, g = stack("real"), stack("biggan")
    targets = {"biggan": g, "adm": stack("adm"), "glide": stack("glide")}
    out = {t: {name: [] for name in SETS} for t in targets}
    for seed in range(seeds):
        rng = np.random.RandomState(seed)
        ri, gi = rng.permutation(len(r)), rng.permutation(len(g))
        rtr, rva, rte = (
            ri[: len(r) // 2],
            ri[len(r) // 2: int(len(r) * 0.65)],
            ri[int(len(r) * 0.65):],
        )
        gtr, gva, gte = (
            gi[: len(g) // 2],
            gi[len(g) // 2: int(len(g) * 0.65)],
            gi[int(len(g) * 0.65):],
        )
        for name, cols in SETS.items():
            x_train = np.r_[r[rtr][:, cols], g[gtr][:, cols]]
            y_train = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
            x_val = np.r_[r[rva][:, cols], g[gva][:, cols]]
            y_val = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
            sc, clf = fit_probe(x_train, y_train, x_val, y_val, seed)
            for target, fake in targets.items():
                idx = gte if target == "biggan" else np.arange(len(fake))
                x_test = np.r_[r[rte][:, cols], fake[idx][:, cols]]
                y_test = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
                out[target][name].append(
                    float(roc_auc_score(
                        y_test, clf.predict_proba(sc.transform(x_test))[:, 1]
                    ))
                )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "phase_eval.json"))
    args = ap.parse_args()
    p, r = np.load(args.phase), np.load(args.response)
    runs = {}
    for s in range(3):
        print("evaluating shard", s, flush=True)
        runs[s] = run_shard(p, r, s, args.limit, args.seeds)
    summary = {}
    print(f"{'target':8s} {'features':12s} {'AUROC':>8s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        summary[target] = {}
        for name in SETS:
            means = [float(np.mean(runs[s][target][name])) for s in runs]
            summary[target][name] = {
                "mean": float(np.mean(means)),
                "range": float(np.max(means) - np.min(means)),
                "shards": [
                    {
                        "mean": means[s],
                        "std": float(np.std(runs[s][target][name])),
                        "values": runs[s][target][name],
                    }
                    for s in runs
                ],
            }
            print(
                f"{target:8s} {name:12s} {summary[target][name]['mean']:8.4f} "
                f"{summary[target][name]['range']:8.4f}  "
                f"[{', '.join(f'{x:.3f}' for x in means)}]"
            )
    with open(args.out, "w") as f:
        json.dump({"sets": SETS, "shards": runs, "summary": summary}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

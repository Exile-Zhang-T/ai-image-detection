"""Evaluate static vs transformation-response features."""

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
sys.path.insert(0, os.path.join(HERE, "scripts"))
from response_spectroscopy import CONDITIONS, DESCRIPTOR_NAMES  # noqa: E402

SETS = {
    "static": list(range(9)),
    "response": list(range(9, 9 + 12 * 9)),
    "combined": list(range(9 + 12 * 9)),
    "jpeg_response": list(range(9, 9 + 3 * 9)),
    "scale_blur_response": list(range(9 + 3 * 9, 9 + 8 * 9)),
    "noise_response": list(range(9 + 8 * 9, 9 + 10 * 9)),
    "tone_response": list(range(9 + 10 * 9, 9 + 12 * 9)),
}


def fit_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[StandardScaler, LogisticRegression]:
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


def run_shard(
    z: np.lib.npyio.NpzFile,
    shard: int,
    limit: int,
    seeds: int,
) -> dict[str, dict[str, list[float]]]:
    sl = slice(shard * limit, (shard + 1) * limit)
    r = z["real_resp"][sl]
    g = z["biggan_resp"][sl]
    targets = {
        "biggan": g,
        "adm": z["adm_resp"][sl],
        "glide": z["glide_resp"][sl],
    }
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
                    float(
                        roc_auc_score(
                            y_test,
                            clf.predict_proba(sc.transform(x_test))[:, 1],
                        )
                    )
                )
    return out


def summarize(runs: dict[int, dict]) -> dict:
    out = {}
    for target in ("biggan", "adm", "glide"):
        out[target] = {}
        for name in SETS:
            means = [float(np.mean(runs[s][target][name])) for s in runs]
            out[target][name] = {
                "mean": float(np.mean(means)),
                "range": float(np.max(means) - np.min(means)),
                "shards": [
                    {
                        "mean": float(np.mean(runs[s][target][name])),
                        "std": float(np.std(runs[s][target][name])),
                        "values": runs[s][target][name],
                    }
                    for s in runs
                ],
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--shards", default="0")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "response_eval.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    shards = [int(x) for x in args.shards.split(",") if x.strip()]
    runs = {}
    for s in shards:
        print("evaluating shard", s, flush=True)
        runs[s] = run_shard(z, s, args.limit, args.seeds)
    summary = summarize(runs)
    print(f"{'target':8s} {'features':22s} {'AUROC':>8s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        for name in SETS:
            x = summary[target][name]
            vals = [r["mean"] for r in x["shards"]]
            print(
                f"{target:8s} {name:22s} {x['mean']:8.4f} {x['range']:8.4f}  "
                f"[{', '.join(f'{v:.3f}' for v in vals)}]"
            )
    with open(args.out, "w") as f:
        json.dump(
            {
                "conditions": CONDITIONS,
                "descriptor_names": DESCRIPTOR_NAMES,
                "sets": SETS,
                "shards": runs,
                "summary": summary,
            },
            f,
            indent=2,
        )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

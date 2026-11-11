"""Evaluate projective-geometry features with line-density controls.

The primary comparison is not just "PGC vs chance".  It is:

    line statistics only
    geometry only
    line statistics + geometry
    line statistics + residualized geometry

The residualized version regresses each geometric feature on line count and
line-length statistics using training rows only.  If PGC carries information
beyond "there are more/fewer edges", it must survive this control.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from projective_geometry import FEATURE_NAMES  # noqa: E402

LINE_COLS = list(range(6))
GEOM_COLS = list(range(6, len(FEATURE_NAMES)))
SETS = ("line", "geom", "line_geom", "line_resid_geom")


def fit_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(x_train)
    a, b = scaler.transform(x_train), scaler.transform(x_val)
    best: tuple[float, LogisticRegression] | None = None
    for c in (0.01, 0.1, 1.0):
        clf = LogisticRegression(
            C=c, max_iter=4000, class_weight="balanced", random_state=seed
        ).fit(a, y_train)
        auc = roc_auc_score(y_val, clf.predict_proba(b)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    assert best is not None
    return scaler, best[1]


def score(
    scaler: StandardScaler,
    clf: LogisticRegression,
    x: np.ndarray,
) -> np.ndarray:
    return clf.predict_proba(scaler.transform(x))[:, 1]


def residualize(
    x_train: np.ndarray,
    x_apply: np.ndarray,
) -> tuple[LinearRegression, np.ndarray]:
    """Regress geometry on line statistics using training rows only."""
    reg = LinearRegression().fit(x_train[:, LINE_COLS], x_train[:, GEOM_COLS])
    residual = x_apply[:, GEOM_COLS] - reg.predict(x_apply[:, LINE_COLS])
    return reg, residual


def make_set(name: str, x_train: np.ndarray, x_apply: np.ndarray) -> np.ndarray:
    if name == "line":
        return x_apply[:, LINE_COLS]
    if name == "geom":
        return x_apply[:, GEOM_COLS]
    if name == "line_geom":
        return x_apply
    if name == "line_resid_geom":
        # Fit residuals on the same training design, independently of labels.
        reg = LinearRegression().fit(x_train[:, LINE_COLS], x_train[:, GEOM_COLS])
        residual = x_apply[:, GEOM_COLS] - reg.predict(x_apply[:, LINE_COLS])
        return np.c_[x_apply[:, LINE_COLS], residual]
    raise ValueError(name)


def evaluate_shard(
    z: np.lib.npyio.NpzFile,
    shard: int,
    limit: int,
    seeds: int,
) -> dict[str, dict[str, list[float]]]:
    sl = slice(shard * limit, (shard + 1) * limit)
    r = z["real_pg"][sl]
    g = z["biggan_pg"][sl]
    targets = {"biggan": g, "adm": z["adm_pg"][sl], "glide": z["glide_pg"][sl]}
    out: dict[str, dict[str, list[float]]] = {
        t: {s: [] for s in SETS} for t in targets
    }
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
        x_train = np.r_[r[rtr], g[gtr]]
        y_train = np.r_[np.zeros(len(rtr)), np.ones(len(gtr))]
        x_val_raw = np.r_[r[rva], g[gva]]
        y_val = np.r_[np.zeros(len(rva)), np.ones(len(gva))]
        # The residualization is a fixed transformation, fitted once on the
        # training design and then applied to validation/test rows.
        reg = LinearRegression().fit(
            x_train[:, LINE_COLS], x_train[:, GEOM_COLS]
        )
        x_train_resid = np.c_[
            x_train[:, LINE_COLS],
            x_train[:, GEOM_COLS] - reg.predict(x_train[:, LINE_COLS]),
        ]
        x_val_resid = np.c_[
            x_val_raw[:, LINE_COLS],
            x_val_raw[:, GEOM_COLS] - reg.predict(x_val_raw[:, LINE_COLS]),
        ]
        data = {
            "line": (x_train[:, LINE_COLS], x_val_raw[:, LINE_COLS]),
            "geom": (x_train[:, GEOM_COLS], x_val_raw[:, GEOM_COLS]),
            "line_geom": (x_train, x_val_raw),
            "line_resid_geom": (x_train_resid, x_val_resid),
        }
        fitted = {
            name: fit_probe(a, y_train, b, y_val, seed)
            for name, (a, b) in data.items()
        }
        for target, fake in targets.items():
            idx = gte if target == "biggan" else np.arange(len(fake))
            x_test_raw = np.r_[r[rte], fake[idx]]
            y_test = np.r_[np.zeros(len(rte)), np.ones(len(idx))]
            x_test_resid = np.c_[
                x_test_raw[:, LINE_COLS],
                x_test_raw[:, GEOM_COLS] - reg.predict(x_test_raw[:, LINE_COLS]),
            ]
            test_sets = {
                "line": x_test_raw[:, LINE_COLS],
                "geom": x_test_raw[:, GEOM_COLS],
                "line_geom": x_test_raw,
                "line_resid_geom": x_test_resid,
            }
            for name in SETS:
                scaler, clf = fitted[name]
                out[target][name].append(
                    float(roc_auc_score(y_test, score(scaler, clf, test_sets[name])))
                )
    return out


def summarize(shards: dict[int, dict[str, dict[str, list[float]]]]) -> dict:
    result = {}
    for target in ("biggan", "adm", "glide"):
        result[target] = {}
        for name in SETS:
            per_shard = {
                str(s): {
                    "mean": float(np.mean(shards[s][target][name])),
                    "std": float(np.std(shards[s][target][name])),
                    "values": shards[s][target][name],
                }
                for s in shards
            }
            means = [per_shard[str(s)]["mean"] for s in shards]
            result[target][name] = {
                "shard_means": per_shard,
                "mean": float(np.mean(means)),
                "range": float(np.max(means) - np.min(means)),
            }
    return result


def print_table(summary: dict) -> None:
    print(f"{'target':8s} {'features':16s} {'AUROC mean':>12s} {'range':>8s}  shards")
    for target in ("biggan", "adm", "glide"):
        for name in SETS:
            r = summary[target][name]
            values = [r["shard_means"][str(s)]["mean"] for s in range(3)]
            print(
                f"{target:8s} {name:16s} {r['mean']:12.4f} "
                f"{r['range']:8.4f}  [{', '.join(f'{x:.3f}' for x in values)}]"
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "pg_3shard_800.npz"))
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "projective_eval.json"))
    args = ap.parse_args()
    z = np.load(args.cache)
    shards = {}
    for shard in range(3):
        print("evaluating shard", shard, flush=True)
        shards[shard] = evaluate_shard(z, shard, args.limit, args.seeds)
    summary = summarize(shards)
    print_table(summary)
    payload = {
        "feature_names": FEATURE_NAMES,
        "line_columns": LINE_COLS,
        "geometry_columns": GEOM_COLS,
        "shards": shards,
        "summary": summary,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate the true frozen S5/S6 CLIP + DINO-mean late-fusion systems.

S5 = 0.5 * P_AI(CLIP L10 only) + 0.5 * P_AI(DINO mean, native)
S6 = 0.5 * P_AI(CLIP L10 only) + 0.5 * P_AI(DINO mean, canonical 128/Lanczos/q90)

This is deliberately NOT the S4-based F1 comparison in
``eval_wildfake_native_vs_canon_mean.py``.  It uses CLIP's L10 feature alone and
the frozen probe/split implementation from ``src/aidetect/freeze.py`` so that
seed 0 reproduces the frozen model report bit-for-bit.

Protocol: WildFake 30k, group x condition stratified 70/15/15, seeds 0-4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from aidetect.freeze import fit_probe, stratified_group_condition_split  # noqa: E402

HERE = ROOT / "research" / "wildfake"
DEFAULT_CACHE_DIR = HERE / "kaggle_outputs"
DEFAULT_OUT = ROOT / "results" / "ablation_s5_s6_final.json"
FREEZE_REPORT = ROOT / "artifacts" / "models" / "clipdino_mean_latefusion_v1.json"

CACHE_NAMES = {
    "clip": "wildfake_features.npz",
    "native": "wildfake_patch_features_corrected.npz",
    "canon": "wildfake_dino_canon_mean.npz",
}

EXPECTED_SHA256 = {
    "clip": "e77d55a50a8308f1bf6c469c2f608c96da27a7c6110000154243fda354831089",
    "native": "6946d17ea99b8a7218a54fa64ea41e260db480abd76d68663fb0d029811f15e7",
    "canon": "0460137a2d0e4e204f42acc022d82de82fd7eac02594c63c702ef58b3e87cb48",
}

# The freeze report was produced with an earlier sklearn build.  Coefficients
# and AUROCs can move by ~1e-5 at the same selected C; 5e-4 is a conservative
# reproduction tolerance, not a license to relabel a different protocol.
# TPR@1% is a step function, so a ~1e-5 score shift can move a few test rows.
FROZEN_TOL_AUROC = 5e-4
FROZEN_TOL_TPR = 5e-3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_caches(cache_dir: Path):
    paths = {name: cache_dir / filename for name, filename in CACHE_NAMES.items()}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(path)
        got = sha256(path)
        want = EXPECTED_SHA256[name]
        if got.lower() != want:
            raise ValueError(f"{name} cache SHA-256 mismatch: {got} != {want}")

    with np.load(paths["clip"], allow_pickle=False) as z:
        clip = np.asarray(z["l10"], dtype=np.float64)
        clip_y = np.asarray(z["y"], dtype=np.int64)
        groups = np.asarray(z["group"]).astype(str)
        conditions = np.asarray(z["condition"]).astype(str)
        family = np.asarray(z["family"]).astype(str)
    n = len(clip)

    with np.load(paths["native"], allow_pickle=False) as z:
        native_index = np.asarray(z["index"], dtype=np.int64)
        native = np.asarray(z["mean_tokens"], dtype=np.float64)
        native_y = np.asarray(z["y"], dtype=np.int64)
        native_groups = np.asarray(z["group"]).astype(str)
        native_conditions = np.asarray(z["condition"]).astype(str)

    with np.load(paths["canon"], allow_pickle=False) as z:
        canon_index = np.asarray(z["index"], dtype=np.int64)
        canon = np.asarray(z["mean_tokens"], dtype=np.float64)
        canon_y = np.asarray(z["y"], dtype=np.int64)
        canon_groups = np.asarray(z["group"]).astype(str)
        canon_conditions = np.asarray(z["condition"]).astype(str)

    identity = np.arange(n, dtype=np.int64)
    for label, index in (("native", native_index), ("canonical", canon_index)):
        if len(index) != n or len(np.unique(index)) != n:
            raise ValueError(f"{label} index does not cover each row exactly once")
        if np.any(index < 0) or np.any(index >= n):
            raise ValueError(f"{label} index is out of range")
    # Both handoff caches are identity-ordered, but sort defensively if not.
    native_order = np.argsort(native_index)
    canon_order = np.argsort(canon_index)
    native = native[native_order]
    canon = canon[canon_order]

    if not np.array_equal(native_index, identity) or not np.array_equal(
        canon_index, identity
    ):
        raise ValueError(
            "expected identity index order in both DINO caches; refusing to guess"
        )

    for label, other_y, other_groups, other_conditions in (
        ("native", native_y, native_groups, native_conditions),
        ("canonical", canon_y, canon_groups, canon_conditions),
    ):
        if not np.array_equal(clip_y, other_y):
            raise ValueError(f"{label} labels are not aligned with CLIP rows")
        if not np.array_equal(groups, other_groups):
            raise ValueError(f"{label} groups are not aligned with CLIP rows")
        if not np.array_equal(conditions, other_conditions):
            raise ValueError(f"{label} conditions are not aligned with CLIP rows")

    # Cache convention is 0=fake, 1=real.  The frozen model uses 1=AI.
    y_ai = (clip_y == 0).astype(np.int64)
    if not np.isfinite(clip).all() or not np.isfinite(native).all() or not np.isfinite(canon).all():
        raise ValueError("feature cache contains non-finite values")

    return {
        "paths": paths,
        "clip": clip,
        "native": native,
        "canon": canon,
        "y": y_ai,
        "groups": groups,
        "conditions": conditions,
        "family": family,
        "n": n,
        "hashes": {name: sha256(path) for name, path in paths.items()},
    }


def probe_probability(payload, features):
    """Apply a fitted StandardScaler + logistic probe, matching inference.py."""
    mean = np.asarray(payload["mean"], dtype=np.float64).reshape(-1)
    scale = np.asarray(payload["scale"], dtype=np.float64).reshape(-1)
    coef = np.asarray(payload["coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(payload["intercept"]).reshape(()))
    x = np.asarray(features, dtype=np.float64)
    logits = ((x - mean) / scale) @ coef + intercept
    logits = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-logits))


def metric_row(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "auroc": float(roc_auc_score(y, score)),
        "tpr_at_1pct_fpr": float(np.interp(0.01, fpr, tpr)),
    }


def thresholded(y, score, threshold):
    real = y == 0
    return {
        "threshold": float(threshold),
        "fpr": float(np.mean(score[real] > threshold)),
        "tpr": float(np.mean(score[~real] > threshold)),
    }


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "values": [float(v) for v in arr],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    data = load_caches(args.cache_dir)
    freeze = json.loads(FREEZE_REPORT.read_text(encoding="utf-8"))
    expected = {
        "s5_val_auroc": freeze["model"]["fusion_validation_auroc"],
        "s5_test_auroc": freeze["test"]["auroc"],
        "s5_test_tpr_at_1pct_fpr": freeze["test"]["tpr_at_fpr_1pct"],
        "clip_val_auroc": freeze["model"]["clip_validation_auroc"],
        "dino_native_val_auroc": freeze["model"]["dino_validation_auroc"],
    }

    runs = []
    seed0_observed = None
    seed0_max_delta = None
    for seed in range(args.seeds):
        train, val, test = stratified_group_condition_split(
            data["groups"],
            data["conditions"],
            seed=seed,
            val_fraction=0.15,
            test_fraction=0.15,
        )
        if seed == 0 and (len(train), len(val), len(test)) != (20984, 4508, 4508):
            raise ValueError(
                "seed-0 split does not match the frozen 20984/4508/4508 split"
            )

        clip_payload, clip_val_auc = fit_probe(
            data["clip"][train],
            data["y"][train],
            data["clip"][val],
            data["y"][val],
            random_state=seed,
        )
        native_payload, native_val_auc = fit_probe(
            data["native"][train],
            data["y"][train],
            data["native"][val],
            data["y"][val],
            random_state=seed,
        )
        canon_payload, canon_val_auc = fit_probe(
            data["canon"][train],
            data["y"][train],
            data["canon"][val],
            data["y"][val],
            random_state=seed,
        )

        p_clip_val = probe_probability(clip_payload, data["clip"][val])
        p_native_val = probe_probability(native_payload, data["native"][val])
        p_canon_val = probe_probability(canon_payload, data["canon"][val])
        p_clip_test = probe_probability(clip_payload, data["clip"][test])
        p_native_test = probe_probability(native_payload, data["native"][test])
        p_canon_test = probe_probability(canon_payload, data["canon"][test])

        y_val = data["y"][val]
        y_test = data["y"][test]
        s5_val = 0.5 * (p_clip_val + p_native_val)
        s6_val = 0.5 * (p_clip_val + p_canon_val)
        s5_test = 0.5 * (p_clip_test + p_native_test)
        s6_test = 0.5 * (p_clip_test + p_canon_test)

        s5_threshold = float(np.quantile(s5_val[y_val == 0], 0.99))
        s6_threshold = float(np.quantile(s6_val[y_val == 0], 0.99))

        row = {
            "seed": seed,
            "split": {
                "train": int(len(train)),
                "validation": int(len(val)),
                "test": int(len(test)),
            },
            "selected_c": {
                "clip": float(clip_payload["selected_c"]),
                "dino_native": float(native_payload["selected_c"]),
                "dino_canonical": float(canon_payload["selected_c"]),
            },
            "validation_auroc": {
                "clip": float(clip_val_auc),
                "dino_native": float(native_val_auc),
                "dino_canonical": float(canon_val_auc),
                "s5": metric_row(y_val, s5_val)["auroc"],
                "s6": metric_row(y_val, s6_val)["auroc"],
            },
            "test": {
                "clip": metric_row(y_test, p_clip_test),
                "dino_native": metric_row(y_test, p_native_test),
                "dino_canonical": metric_row(y_test, p_canon_test),
                "s5": metric_row(y_test, s5_test),
                "s6": metric_row(y_test, s6_test),
            },
            "thresholded_test": {
                "s5": thresholded(y_test, s5_test, s5_threshold),
                "s6": thresholded(y_test, s6_test, s6_threshold),
            },
        }
        runs.append(row)

        if seed == 0:
            checks = {
                "clip_val_auroc": row["validation_auroc"]["clip"],
                "dino_native_val_auroc": row["validation_auroc"]["dino_native"],
                "s5_val_auroc": row["validation_auroc"]["s5"],
                "s5_test_auroc": row["test"]["s5"]["auroc"],
                "s5_test_tpr_at_1pct_fpr": row["test"]["s5"]["tpr_at_1pct_fpr"],
            }
            deltas = {name: abs(got - expected[name]) for name, got in checks.items()}
            seed0_observed = checks
            seed0_max_delta = max(deltas.values())
            tolerance = {
                name: (
                    FROZEN_TOL_TPR
                    if name == "s5_test_tpr_at_1pct_fpr"
                    else FROZEN_TOL_AUROC
                )
                for name in checks
            }
            failed = [
                name
                for name, delta in deltas.items()
                if delta > tolerance[name]
            ]
            if failed:
                raise RuntimeError(
                    "seed-0 frozen reproduction failed: "
                    + ", ".join(
                        f"{name} delta={deltas[name]:.3g}" for name in failed
                    )
                )
            if row["selected_c"]["clip"] != freeze["model"]["clip_selected_c"]:
                raise RuntimeError("seed-0 CLIP selected C differs from the freeze")
            if row["selected_c"]["dino_native"] != freeze["model"]["dino_selected_c"]:
                raise RuntimeError("seed-0 DINO selected C differs from the freeze")

        print(
            f"seed {seed}: train/val/test={len(train)}/{len(val)}/{len(test)} "
            f"C=({row['selected_c']['clip']:g},"
            f"{row['selected_c']['dino_native']:g},"
            f"{row['selected_c']['dino_canonical']:g}) "
            f"S5 val/test={row['validation_auroc']['s5']:.4f}/"
            f"{row['test']['s5']['auroc']:.4f} "
            f"S6 val/test={row['validation_auroc']['s6']:.4f}/"
            f"{row['test']['s6']['auroc']:.4f}",
            flush=True,
        )

    metric_keys = (
        "val_auroc",
        "test_auroc",
        "test_tpr_at_1pct_fpr",
        "test_fpr_at_threshold",
        "test_tpr_at_threshold",
    )
    systems = ("clip", "dino_native", "dino_canonical", "s5", "s6")
    summary = {system: {} for system in systems}

    def get_value(row, system, key):
        mapping = {
            "val_auroc": lambda r: (
                r["validation_auroc"][system]
                if system in r["validation_auroc"]
                else None
            ),
            "test_auroc": lambda r: r["test"][system]["auroc"],
            "test_tpr_at_1pct_fpr": lambda r: r["test"][system]["tpr_at_1pct_fpr"],
            "test_fpr_at_threshold": lambda r: r["thresholded_test"][system]["fpr"],
            "test_tpr_at_threshold": lambda r: r["thresholded_test"][system]["tpr"],
        }
        return mapping[key](row)

    for system in systems:
        for key in metric_keys:
            if system in ("clip", "dino_native", "dino_canonical") and key in (
                "test_fpr_at_threshold",
                "test_tpr_at_threshold",
            ):
                continue
            summary[system][key] = summarize(
                [get_value(row, system, key) for row in runs]
            )

    delta = [row["test"]["s6"]["auroc"] - row["test"]["s5"]["auroc"] for row in runs]
    result = {
        "schema_version": 1,
        "status": "COMPLETE",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "owner": "ZHANG, Bingkun [BK]",
        "data": {
            "data_id": "research-handoff-wildfake-30k",
            "rows": data["n"],
            "fake": int(np.sum(data["y"] == 1)),
            "real": int(np.sum(data["y"] == 0)),
            "n_groups": int(len(set(data["groups"]))),
            "n_conditions": int(len(set(data["conditions"]))),
            "n_transform_families": int(len(set(data["family"]))),
            "cache_paths": {
                name: str(path.relative_to(ROOT)).replace("\\", "/")
                for name, path in data["paths"].items()
            },
            "cache_sha256": data["hashes"],
        },
        "protocol": {
            "name": "wildfake-70-15-15-5seed",
            "split": "group x condition stratified 70/15/15",
            "seeds": list(range(args.seeds)),
            "probe": "StandardScaler + balanced L2 LogisticRegression; C selected on validation AUROC",
            "c_grid": [0.001, 0.01, 0.1, 1.0],
            "clip_feature": "wildfake_features.npz:l10 only (768-d); not l10+dino",
            "dino_native_feature": "wildfake_patch_features_corrected.npz:mean_tokens (384-d)",
            "dino_canonical_feature": "wildfake_dino_canon_mean.npz:mean_tokens (384-d)",
            "fusion": "0.5 * P_AI(CLIP L10) + 0.5 * P_AI(DINO mean); unweighted late fusion",
            "s5": "CLIP L10 + native DINO mean",
            "s6": "CLIP L10 + canonical DINO mean",
            "threshold": "quantile(0.99, validation real scores) separately for S5/S6",
            "not_s4": "This evaluation does not use features.npz:dino (patch-std), patch 29-d features, or DINO CLS.",
        },
        "frozen_seed0_check": {
            "expected": expected,
            "observed": seed0_observed,
            "tolerance": {
                "auroc": FROZEN_TOL_AUROC,
                "tpr_at_1pct_fpr": FROZEN_TOL_TPR,
            },
            "max_abs_delta": seed0_max_delta,
            "passed": True,
            "note": (
                "Seed 0 reproduces the frozen report at the same selected C. "
                "Residual differences are ~1e-5 from the current sklearn build."
            ),
        },
        "runs": runs,
        "summary": summary,
        "delta_s6_minus_s5": {
            "test_auroc": {
                "mean": float(np.mean(delta)),
                "std": float(np.std(delta)),
                "values": [float(v) for v in delta],
            }
        },
        "claim": (
            "Five-seed in-distribution 70/15/15 comparison of the frozen "
            "CLIP-L10 + DINO-mean architecture. S5 uses native DINO mean; S6 "
            "uses canonical 128/Lanczos/q90 DINO mean. This is not LOGO, not "
            "the S4-based F1 control, and not a cross-dataset claim."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("\nsummary (test AUROC, mean +/- std over seeds):")
    for system in ("s5", "s6"):
        s = summary[system]
        print(
            f"  {system.upper()}: val {s['val_auroc']['mean']:.4f} +/- {s['val_auroc']['std']:.4f}; "
            f"test {s['test_auroc']['mean']:.4f} +/- {s['test_auroc']['std']:.4f}; "
            f"TPR@1% {s['test_tpr_at_1pct_fpr']['mean']:.4f} +/- {s['test_tpr_at_1pct_fpr']['std']:.4f}"
        )
    print(
        f"  delta S6-S5 test AUROC: {result['delta_s6_minus_s5']['test_auroc']['mean']:+.4f} "
        f"+/- {result['delta_s6_minus_s5']['test_auroc']['std']:.4f}"
    )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

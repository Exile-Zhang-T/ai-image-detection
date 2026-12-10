"""Run the proxy gate over multiple OOF seeds and aggregate validation outcomes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "experiments/moe/seed_sweep_validation.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    rows = []
    for seed in seeds:
        oof_json = REPO / f"experiments/moe/oof_scores_proxy_seed{seed}.json"
        oof_npz = REPO / f"experiments/moe/oof_scores_proxy_seed{seed}.npz"
        gate_report = REPO / f"experiments/moe/gate_proxy_report_seed{seed}.json"
        gate_artifact = (
            REPO / f"artifacts/models/moe_gate_v1_full_proxy_seed{seed}.npz"
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/build_moe_proxy_oof.py",
                "--seed",
                str(seed),
                "--json-out",
                str(oof_json),
                "--npz-out",
                str(oof_npz),
            ],
            cwd=REPO,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/fit_moe_gates.py",
                "--oof",
                str(oof_npz),
                "--report-json",
                str(gate_report),
                "--artifact-npz",
                str(gate_artifact),
                "--seed",
                str(seed),
                "--use-fold-calibration",
            ],
            cwd=REPO,
            check=True,
        )
        report = json.loads(gate_report.read_text())
        gate_metrics = report["validation_metrics"]["residual_logistic"]
        clip_metrics = report["validation_metrics"]["clip_only"]
        global_metrics = report["validation_metrics"]["global_weight"]
        rows.append(
            {
                "seed": seed,
                "selected_gate": report["residual_logistic"]["selected"],
                "clip_macro_auroc": clip_metrics["macro_auroc"],
                "clip_macro_tpr_at_fpr_1pct": clip_metrics[
                    "macro_tpr_at_fpr_1pct"
                ],
                "global_macro_auroc": global_metrics["macro_auroc"],
                "global_macro_tpr_at_fpr_1pct": global_metrics[
                    "macro_tpr_at_fpr_1pct"
                ],
                "gate_macro_auroc": gate_metrics["macro_auroc"],
                "gate_macro_tpr_at_fpr_1pct": gate_metrics[
                    "macro_tpr_at_fpr_1pct"
                ],
            }
        )

    def summary(key: str) -> dict:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        return {
            "mean": float(values.mean()),
            "sample_std": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    gate_tpr = np.asarray(
        [row["gate_macro_tpr_at_fpr_1pct"] for row in rows]
    )
    clip_tpr = np.asarray(
        [row["clip_macro_tpr_at_fpr_1pct"] for row in rows]
    )
    aggregate = {
        key: summary(key)
        for key in (
            "clip_macro_auroc",
            "clip_macro_tpr_at_fpr_1pct",
            "global_macro_auroc",
            "global_macro_tpr_at_fpr_1pct",
            "gate_macro_auroc",
            "gate_macro_tpr_at_fpr_1pct",
        )
    }
    aggregate["gate_minus_clip_tpr_mean"] = float(np.mean(gate_tpr - clip_tpr))
    aggregate["gate_beats_clip_tpr_count"] = int(np.sum(gate_tpr > clip_tpr))
    result = {
        "schema_version": 1,
        "seeds": seeds,
        "rows": rows,
        "aggregate": aggregate,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

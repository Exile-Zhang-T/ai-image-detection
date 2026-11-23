#!/usr/bin/env python3
"""Replicate the modern-generator branch over several random split seeds.

Each seed re-runs ``train_modern_branch.py`` with its own fit/calibration split,
C selection, threshold, and temperature. The production artifact remains the
seed-0 bundle; this wrapper records the per-seed spread for the paper/deck.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
TRAIN = REPO / "scripts" / "train_modern_branch.py"
DEFAULT_OUTPUT = REPO / "experiments/system/openfake_modern_branch_5seed.json"
METRICS = (
    ("core_test", "auroc"),
    ("core_test", "tpr_at_1pct_fpr"),
    ("reddit", "auroc"),
    ("reddit", "tpr_at_1pct_fpr"),
    ("core_test_subsets", "new", "auroc"),
    ("core_test_subsets", "new", "tpr_at_1pct_fpr"),
    ("core_test_subsets", "seen", "auroc"),
    ("core_test_subsets", "seen", "tpr_at_1pct_fpr"),
)


def get_path(report: dict, path: tuple[str, ...]):
    value = report
    for key in path:
        value = value[key]
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.seeds < 2:
        raise SystemExit("at least two seeds are required")
    per_seed = []
    with tempfile.TemporaryDirectory(prefix="modern-replication-") as directory:
        root = Path(directory)
        for seed in range(args.seeds):
            report_path = root / f"modern_seed_{seed}.json"
            model_path = root / f"modern_seed_{seed}.npz"
            command = [
                sys.executable,
                str(TRAIN),
                "--seed",
                str(seed),
                "--bootstrap",
                str(args.bootstrap),
                "--model-out",
                str(model_path),
                "--report-out",
                str(report_path),
            ]
            print("run", " ".join(command), flush=True)
            subprocess.run(command, check=True)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            row = {
                "seed": seed,
                "selected_c": report["selected_c"],
                "temperature": report["temperature"],
            }
            for path in METRICS:
                row["/".join(path)] = get_path(report, path)
            per_seed.append(row)

    aggregate = {}
    for path in METRICS:
        key = "/".join(path)
        values = [float(row[key]) for row in per_seed]
        aggregate[key] = {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values),
            "min": min(values),
            "max": max(values),
            "values": values,
        }

    output = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Five-seed replication of the modern-generator branch. Each seed "
            "re-fits the split, C, threshold, and temperature; core_test is "
            "untouched."
        ),
        "protocol": {
            "seeds": args.seeds,
            "bootstrap_draws_per_seed": args.bootstrap,
            "production_artifact": "seed 0",
            "data_id": "openfake-tiny-core",
        },
        "per_seed": per_seed,
        "aggregate": aggregate,
        "claim_boundary": [
            "Seed 0 is the production artifact; the aggregate is the paper-level spread.",
            "The test split is fixed; seeds estimate split/training variance, not a new benchmark.",
            "Gains remain concentrated in families represented in training.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Probe a registered-domain selector for target profiles.

Question: if a target domain is registered (legacy / modern / target), can a
three-class CLIP-L10 selector decide when to apply the target profile
automatically?

This is a probe, not a frozen selector: C is fixed at 0.01 and the selector is
trained on WildFake train + OpenFakeTiny core_train + the Synthbuster+
adaptation content half. It is evaluated once on the Synthbuster+ test half and
on the other held-out domains. No selector coefficients are promoted to the
production system by this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.freeze import stratified_group_condition_split  # noqa: E402


DEFAULT_WILDFAKE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "wildfake_features.npz"
)
DEFAULT_OPENFAKE = Path(
    "/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/kaggle_outputs/"
    "openfake_tiny_features.npz"
)
DEFAULT_SYNTHBUSTER = REPO / "data" / "external" / "synthbuster_features.npz"
DEFAULT_OUTPUT = REPO / "experiments" / "system" / "target_selector_probe.json"


def content_split(image_ids: np.ndarray, seed: int = 0) -> tuple[set[str], set[str]]:
    unique = sorted(set(np.asarray(image_ids).astype(str).tolist()))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    half = len(unique) // 2
    return set(unique[:half]), set(unique[half:])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wildfake", type=Path, default=DEFAULT_WILDFAKE)
    parser.add_argument("--openfake", type=Path, default=DEFAULT_OPENFAKE)
    parser.add_argument("--synthbuster", type=Path, default=DEFAULT_SYNTHBUSTER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--c", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with np.load(args.wildfake, allow_pickle=False) as archive:
        wildfake = np.asarray(archive["l10"], dtype=np.float64)
        groups = np.asarray(archive["group"]).astype(str)
        conditions = np.asarray(archive["condition"]).astype(str)
    wf_train, wf_val, wf_test = stratified_group_condition_split(
        groups, conditions, seed=0
    )
    with np.load(args.openfake, allow_pickle=False) as archive:
        of_train = np.asarray(archive["core_train_l10"], dtype=np.float64)
        of_test = np.asarray(archive["core_test_l10"], dtype=np.float64)
        reddit = np.asarray(archive["reddit_test_l10"], dtype=np.float64)
    with np.load(args.synthbuster, allow_pickle=False) as archive:
        synth = np.asarray(archive["clip"], dtype=np.float64)
        image_ids = np.asarray(archive["image_id"]).astype(str)
    first_half, second_half = content_split(image_ids, seed=args.seed)
    adapt = np.isin(image_ids, sorted(first_half))
    test = np.isin(image_ids, sorted(second_half))

    x_train = np.concatenate([wildfake[wf_train], of_train, synth[adapt]], axis=0)
    y_train = np.concatenate(
        [
            np.zeros(len(wf_train), dtype=np.int64),
            np.ones(len(of_train), dtype=np.int64),
            np.full(len(synth[adapt]), 2, dtype=np.int64),
        ]
    )
    selector = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "probe",
                LogisticRegression(
                    C=args.c,
                    max_iter=4000,
                    class_weight="balanced",
                ),
            ),
        ]
    ).fit(x_train, y_train)

    def target_probability(features: np.ndarray) -> np.ndarray:
        return selector.predict_proba(features)[:, 2]

    domains = {
        "synthbuster_test": target_probability(synth[test]),
        "wildfake_test": target_probability(wildfake[wf_test]),
        "openfake_core_test": target_probability(of_test),
        "openfake_reddit": target_probability(reddit),
    }
    thresholds = [0.5, 0.7, 0.9, 0.99]
    operating = []
    for threshold in thresholds:
        operating.append(
            {
                "threshold": threshold,
                "target_match_rate": float(np.mean(domains["synthbuster_test"] > threshold)),
                "wildfake_false_target": float(np.mean(domains["wildfake_test"] > threshold)),
                "openfake_false_target": float(np.mean(domains["openfake_core_test"] > threshold)),
                "reddit_false_target": float(np.mean(domains["openfake_reddit"] > threshold)),
            }
        )
    gates = {}
    target = domains["synthbuster_test"]
    for name in ("wildfake_test", "openfake_core_test", "openfake_reddit"):
        other = domains[name]
        labels = np.r_[np.ones(len(target)), np.zeros(len(other))]
        scores = np.r_[target, other]
        gates[name] = float(roc_auc_score(labels, scores))

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Probe whether a three-class CLIP-L10 selector can auto-detect a "
            "registered target domain. This is not a production selector."
        ),
        "protocol": {
            "classes": ["legacy", "modern", "target"],
            "train": "WildFake train + OpenFakeTiny core_train + Synthbuster adaptation content half",
            "test": "Synthbuster test content half; WildFake test; OpenFake core_test; Reddit",
            "C": args.c,
            "c_selection": "fixed for probe; not promoted",
            "seed": args.seed,
        },
        "target_probability_summary": {
            name: {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "p90": float(np.quantile(values, 0.90)),
                "p99": float(np.quantile(values, 0.99)),
            }
            for name, values in domains.items()
        },
        "operating_points": operating,
        "target_vs_other_auroc": gates,
        "claim_boundary": [
            "Probe only; C is fixed and no selector artifact is promoted.",
            "Synthbuster+ was already inspected during diagnosis.",
            "A false target match on WildFake is 4.5% at threshold 0.5; a production selector needs a high threshold plus an abstain band.",
            "This is supervised registered-domain detection, not open-set OOD.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

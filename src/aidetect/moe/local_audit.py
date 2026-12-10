"""Repeated CLIP versus DINOv2 local-patch feature-space comparison."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from aidetect.eval.metrics import tpr_at_fpr
from aidetect.freeze import fit_probe, stratified_group_condition_split


METHOD_NAMES = (
    "clip",
    "dino_mean",
    "dino_patch_stats",
    "fixed_mean",
    "clip_plus_dino_mean",
    "clip_plus_patch_stats",
)


def _feature_matrix(values, labels, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"{name} features must be two-dimensional")
    if values.shape[0] != labels.shape[0]:
        raise ValueError(f"{name} feature and label row counts differ")
    if values.shape[1] == 0:
        raise ValueError(f"{name} features must contain at least one column")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} features contain non-finite values")
    return values


def _column(values, labels, name: str) -> np.ndarray:
    values = np.asarray(values).astype(str, copy=False)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if values.shape[0] != labels.shape[0]:
        raise ValueError(f"{name} row counts differ")
    if np.any(values == ""):
        raise ValueError(f"{name} must not contain empty values")
    return values


def _predict(payload, features: np.ndarray) -> np.ndarray:
    mean = np.asarray(payload["mean"], dtype=np.float64).reshape(-1)
    scale = np.asarray(payload["scale"], dtype=np.float64).reshape(-1)
    coef = np.asarray(payload["coef"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(payload["intercept"]).reshape(()))
    logits = ((features - mean) / scale) @ coef + intercept
    logits = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _metric_pair(labels: np.ndarray, scores: np.ndarray) -> dict:
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("each diagnostic subset must contain both classes")
    return {
        "rows": int(labels.size),
        "positive": int(np.sum(labels == 1)),
        "negative": int(np.sum(labels == 0)),
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_fpr_1pct": tpr_at_fpr(labels, scores, 0.01),
    }


def _nearest_real_source(clip_features, labels, groups) -> dict[str, str]:
    train_real = labels == 0
    train_fake = labels == 1
    real_groups = sorted(set(groups[train_real]))
    fake_groups = sorted(set(groups[train_fake]))
    if not real_groups or not fake_groups:
        raise ValueError("training data must contain Real sources and AI generators")

    scaler = StandardScaler().fit(clip_features)
    scaled = scaler.transform(clip_features)
    real_centroids = {
        group: scaled[train_real & (groups == group)].mean(axis=0)
        for group in real_groups
    }
    mapping = {}
    for group in fake_groups:
        fake_centroid = scaled[train_fake & (groups == group)].mean(axis=0)
        mapping[group] = min(
            real_groups,
            key=lambda source: float(
                np.linalg.norm(fake_centroid - real_centroids[source])
            ),
        )
    return mapping


def _per_generator_metrics(
    labels,
    scores,
    groups,
    source_map,
) -> dict[str, dict]:
    test_groups = groups
    test_labels = labels
    test_scores = scores
    fake_groups = sorted(set(test_groups[test_labels == 1]))
    real_groups = set(test_groups[test_labels == 0])
    all_real = {}
    matched_real = {}
    for fake_group in fake_groups:
        fake_mask = test_groups == fake_group
        all_mask = fake_mask | (test_labels == 0)
        all_real[fake_group] = _metric_pair(
            test_labels[all_mask],
            test_scores[all_mask],
        )

        source = source_map[fake_group]
        if source not in real_groups:
            raise ValueError(
                f"matched Real source {source!r} is absent from the test split"
            )
        matched_mask = fake_mask | (
            (test_labels == 0) & (test_groups == source)
        )
        matched_real[fake_group] = _metric_pair(
            test_labels[matched_mask],
            test_scores[matched_mask],
        )
    return {
        "all_real": all_real,
        "matched_real": matched_real,
    }


def _macro(per_generator: dict[str, dict], metric: str) -> float:
    return float(
        np.mean([row[metric] for row in per_generator.values()])
    )


def _aggregate_seed_metrics(per_seed: dict[str, dict], protocol: str) -> dict:
    result = {}
    for metric in ("auroc", "tpr_at_fpr_1pct"):
        values = [
            seed_result[protocol + "_macro"][metric]
            for seed_result in per_seed.values()
        ]
        result[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values": [float(value) for value in values],
        }
    return result


def _paired_bootstrap(
    baseline: dict[str, dict],
    candidate: dict[str, dict],
    *,
    protocol: str,
    draws: int,
    seed: int,
) -> dict:
    seed_keys = list(baseline["per_seed"])
    if not seed_keys:
        raise ValueError("paired bootstrap requires at least one seed")
    generators = sorted(
        set(baseline["per_seed"][seed_keys[0]][protocol])
    )
    deltas_by_generator = {
        generator: []
        for generator in generators
    }
    for seed_key in seed_keys:
        for generator in generators:
            deltas_by_generator[generator].append(
                candidate["per_seed"][seed_key][protocol][generator]["auroc"]
                - baseline["per_seed"][seed_key][protocol][generator]["auroc"]
            )

    point = float(
        np.mean(
            [
                np.mean(values)
                for values in deltas_by_generator.values()
            ]
        )
    )
    rng = np.random.RandomState(seed)
    bootstrap = []
    generator_names = np.asarray(generators)
    for _ in range(int(draws)):
        sampled = rng.choice(
            generator_names,
            size=len(generator_names),
            replace=True,
        )
        bootstrap.append(
            float(
                np.mean(
                    [
                        np.mean(deltas_by_generator[str(generator)])
                        for generator in sampled
                    ]
                )
            )
        )
    return {
        "auroc_delta": point,
        "ci95_low": float(np.quantile(bootstrap, 0.025)),
        "ci95_high": float(np.quantile(bootstrap, 0.975)),
        "draws": int(draws),
    }


def evaluate_feature_spaces(
    clip_features,
    dino_mean_features,
    patch_statistics,
    labels,
    generators,
    conditions,
    *,
    seeds=(0, 1, 2, 3, 4),
    c_grid=(0.001, 0.01, 0.1, 1.0),
    bootstrap_draws=1000,
) -> dict:
    """Run identical splits across CLIP, DINO, fixed, and concatenated probes."""

    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be binary with 0=Real and 1=AI")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must contain both classes")
    generators = _column(generators, labels, "generators")
    conditions = _column(conditions, labels, "conditions")
    clip_features = _feature_matrix(clip_features, labels, "clip")
    dino_mean_features = _feature_matrix(
        dino_mean_features,
        labels,
        "dino mean-token",
    )
    patch_statistics = _feature_matrix(
        patch_statistics,
        labels,
        "dino patch-statistics",
    )
    seeds = tuple(int(seed) for seed in seeds)
    c_grid = tuple(float(value) for value in c_grid)
    if not seeds:
        raise ValueError("at least one seed is required")
    if not c_grid:
        raise ValueError("at least one regularization value is required")
    if bootstrap_draws <= 0:
        raise ValueError("bootstrap_draws must be positive")

    feature_spaces = {
        "clip": clip_features,
        "dino_mean": dino_mean_features,
        "dino_patch_stats": patch_statistics,
        "clip_plus_dino_mean": np.concatenate(
            [clip_features, dino_mean_features],
            axis=1,
        ),
        "clip_plus_patch_stats": np.concatenate(
            [clip_features, patch_statistics],
            axis=1,
        ),
    }
    methods = {
        method: {"per_seed": {}}
        for method in METHOD_NAMES
    }
    source_maps = {}
    for seed in seeds:
        train, validation, test = stratified_group_condition_split(
            generators,
            conditions,
            seed=seed,
        )
        for split_name, split in (
            ("training", train),
            ("validation", validation),
            ("test", test),
        ):
            if set(np.unique(labels[split])) != {0, 1}:
                raise ValueError(
                    f"seed {seed} {split_name} split must contain both classes"
                )

        probe_scores = {}
        selected_c = {}
        for method, features in feature_spaces.items():
            payload, validation_auc = fit_probe(
                features[train],
                labels[train],
                features[validation],
                labels[validation],
                random_state=seed,
                c_grid=c_grid,
            )
            probe_scores[method] = {
                "validation": _predict(payload, features[validation]),
                "test": _predict(payload, features[test]),
            }
            selected_c[method] = float(payload["selected_c"])
            del validation_auc
        probe_scores["fixed_mean"] = {
            "validation": 0.5
            * (
                probe_scores["clip"]["validation"]
                + probe_scores["dino_mean"]["validation"]
            ),
            "test": 0.5
            * (
                probe_scores["clip"]["test"]
                + probe_scores["dino_mean"]["test"]
            ),
        }
        selected_c["fixed_mean"] = None

        source_map = _nearest_real_source(
            clip_features[train],
            labels[train],
            generators[train],
        )
        source_maps[str(seed)] = source_map
        for method in METHOD_NAMES:
            metrics = _per_generator_metrics(
                labels[test],
                probe_scores[method]["test"],
                generators[test],
                source_map,
            )
            seed_report = {
                **metrics,
                "all_real_macro": {
                    "auroc": _macro(metrics["all_real"], "auroc"),
                    "tpr_at_fpr_1pct": _macro(
                        metrics["all_real"],
                        "tpr_at_fpr_1pct",
                    ),
                },
                "matched_real_macro": {
                    "auroc": _macro(metrics["matched_real"], "auroc"),
                    "tpr_at_fpr_1pct": _macro(
                        metrics["matched_real"],
                        "tpr_at_fpr_1pct",
                    ),
                },
                "selected_c": selected_c[method],
            }
            methods[method]["per_seed"][str(seed)] = seed_report

    for method in METHOD_NAMES:
        methods[method]["all_real_macro"] = _aggregate_seed_metrics(
            methods[method]["per_seed"],
            "all_real",
        )
        methods[method]["matched_real_macro"] = _aggregate_seed_metrics(
            methods[method]["per_seed"],
            "matched_real",
        )

    paired_deltas = {}
    for method in METHOD_NAMES:
        if method == "clip":
            continue
        paired_deltas[method] = {
            protocol: _paired_bootstrap(
                methods["clip"],
                methods[method],
                protocol=protocol,
                draws=bootstrap_draws,
                seed=20261203,
            )
            for protocol in ("all_real", "matched_real")
        }

    return {
        "protocol": {
            "uses_test_for_selection": False,
            "split": "stratified_group_condition",
            "seeds": list(seeds),
            "c_grid": list(c_grid),
            "bootstrap_draws": int(bootstrap_draws),
            "label_semantics": {"0": "real", "1": "ai"},
            "feature_spaces": list(feature_spaces),
        },
        "row_counts": {
            "rows": int(labels.size),
            "real": int(np.sum(labels == 0)),
            "ai": int(np.sum(labels == 1)),
            "generators": {
                str(group): int(np.sum(generators == group))
                for group in sorted(set(generators))
            },
        },
        "source_maps": source_maps,
        "methods": methods,
        "paired_deltas_vs_clip": paired_deltas,
    }

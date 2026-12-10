"""Leakage-safe building blocks for classifier-level mixture of experts."""

from .contracts import ExpertScoreTable, validate_no_test_leakage
from .evaluation import (
    coverage_risk_curve,
    family_bootstrap_delta,
    selective_metrics,
)
from .gate import (
    GATE_FEATURE_NAMES,
    GATE_SCORE_FEATURE_NAMES,
    FixedMeanFusion,
    GateFeatureSet,
    GlobalWeightFusion,
    MLPResidualGate,
    ResidualLogisticGate,
    ScoreStackerFusion,
    balanced_sample_weights,
    build_gate_features,
    clip_residual_lambda,
    fit_global_weight,
    fit_residual_logistic_gate,
    fit_score_stacker,
    residual_combine,
)
from .oof import (
    OOFScoreTable,
    assert_one_prediction_per_row,
    build_oof_score_table,
    generate_oof_predictions,
    make_group_folds,
    make_stratified_folds,
    write_oof_outputs,
)
from .quality import compute_quality_features, jpeg_blockiness
from .selective import (
    coverage_at_threshold,
    coverage_by_class,
    select_abstain_threshold,
)

__all__ = [
    "ExpertScoreTable",
    "FixedMeanFusion",
    "GATE_FEATURE_NAMES",
    "GATE_SCORE_FEATURE_NAMES",
    "GateFeatureSet",
    "GlobalWeightFusion",
    "MLPResidualGate",
    "OOFScoreTable",
    "ResidualLogisticGate",
    "ScoreStackerFusion",
    "assert_one_prediction_per_row",
    "balanced_sample_weights",
    "build_oof_score_table",
    "build_gate_features",
    "clip_residual_lambda",
    "compute_quality_features",
    "coverage_at_threshold",
    "coverage_by_class",
    "coverage_risk_curve",
    "fit_global_weight",
    "fit_residual_logistic_gate",
    "fit_score_stacker",
    "family_bootstrap_delta",
    "generate_oof_predictions",
    "make_group_folds",
    "make_stratified_folds",
    "jpeg_blockiness",
    "residual_combine",
    "select_abstain_threshold",
    "selective_metrics",
    "validate_no_test_leakage",
    "write_oof_outputs",
]

import sys
from pathlib import Path

import numpy as np
import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aidetect.moe.contracts import ExpertScoreTable, validate_no_test_leakage


def score_table(
    *,
    domain=("openfake",),
    generator=("flux",),
    split=("train",),
    label_ai=(1,),
    p_clip=(0.9,),
    p_dino=(0.8,),
):
    return ExpertScoreTable(
        domain=np.asarray(domain),
        generator=np.asarray(generator),
        split=np.asarray(split),
        label_ai=np.asarray(label_ai, dtype=np.int64),
        p_clip=np.asarray(p_clip, dtype=np.float64),
        p_dino=np.asarray(p_dino, dtype=np.float64),
    )


def test_gate_fit_mask_rejects_test_rows():
    table = score_table(split=("test",))
    with pytest.raises(ValueError, match="test rows"):
        validate_no_test_leakage(table, fit_mask=np.array([True]))


def test_gate_fit_mask_accepts_only_non_test_rows():
    table = score_table(
        domain=("openfake", "openfake"),
        generator=("flux", "flux"),
        split=("train", "test"),
        label_ai=(1, 1),
        p_clip=(0.9, 0.8),
        p_dino=(0.8, 0.7),
    )
    validate_no_test_leakage(table, fit_mask=np.array([True, False]))


def test_integer_fit_mask_rejects_out_of_bounds_rows():
    table = score_table(
        domain=("openfake", "openfake"),
        generator=("flux", "flux"),
        split=("train", "validation"),
        label_ai=(1, 1),
        p_clip=(0.9, 0.8),
        p_dino=(0.8, 0.7),
    )
    with pytest.raises(ValueError, match="out of bounds"):
        validate_no_test_leakage(table, fit_mask=np.array([0, 2]))


def test_integer_fit_mask_rejects_duplicate_rows():
    table = score_table(
        domain=("openfake", "openfake"),
        generator=("flux", "flux"),
        split=("train", "validation"),
        label_ai=(1, 1),
        p_clip=(0.9, 0.8),
        p_dino=(0.8, 0.7),
    )
    with pytest.raises(ValueError, match="unique"):
        validate_no_test_leakage(table, fit_mask=np.array([0, 0]))


def test_boolean_fit_mask_requires_one_value_per_row():
    table = score_table(
        domain=("openfake", "openfake"),
        generator=("flux", "flux"),
        split=("train", "validation"),
        label_ai=(1, 1),
        p_clip=(0.9, 0.8),
        p_dino=(0.8, 0.7),
    )
    with pytest.raises(ValueError, match=r"shape \(N,\)"):
        validate_no_test_leakage(table, fit_mask=np.array([True]))


def test_contract_rejects_misaligned_rows():
    with pytest.raises(ValueError, match="same row count"):
        score_table(
            domain=("openfake", "openfake"),
            generator=("flux",),
            split=("train", "validation"),
            label_ai=(1, 1),
            p_clip=(0.9, 0.8),
            p_dino=(0.8, 0.7),
        )


@pytest.mark.parametrize("field_name", ["p_clip", "p_dino"])
def test_contract_rejects_probabilities_outside_unit_interval(field_name):
    values = {
        "p_clip": (1.1,),
        "p_dino": (0.8,),
    }
    values[field_name] = (-0.1,)
    with pytest.raises(ValueError, match="between 0 and 1"):
        score_table(**values)


def test_contract_rejects_invalid_labels():
    with pytest.raises(ValueError, match="labels must be binary"):
        score_table(label_ai=(2,))


def test_contract_rejects_unknown_split_values():
    with pytest.raises(ValueError, match="unsupported split"):
        score_table(split=("holdout",))

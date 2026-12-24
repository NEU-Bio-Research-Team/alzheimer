from __future__ import annotations

import numpy as np

from scripts.run_phase1_p1_1 import materialize_nested_splits, validate_nested_splits
from src.biology_guided import _fit_branch_transform


def test_nested_manifest_is_subject_disjoint_and_deterministic():
    participant_ids = np.asarray([f"sub-{index:03d}" for index in range(18)])
    labels = np.repeat(np.arange(3), 6)
    evaluation = {
        "outer_splits": 3,
        "outer_repeats": 2,
        "inner_splits": 3,
        "split_seed": 42,
    }
    first = materialize_nested_splits(participant_ids, labels, evaluation)
    second = materialize_nested_splits(participant_ids, labels, evaluation)
    validate_nested_splits(first, participant_ids)
    assert first.equals(second)


def test_evaluation_outlier_does_not_change_train_fitted_scaling():
    train = np.asarray([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]])
    evaluation = np.asarray([[1.0e9, -1.0e9]])
    transformed_train, transformed_evaluation, imputer, scaler = _fit_branch_transform(
        train, evaluation
    )
    np.testing.assert_allclose(transformed_train.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaler.mean_, train.mean(axis=0))
    np.testing.assert_allclose(imputer.statistics_, train.mean(axis=0))
    assert np.abs(transformed_evaluation).min() > 1.0e8

import numpy as np

import mlinaric2026.evaluation as evaluation
from mlinaric2026.config import load_config
from mlinaric2026.evaluation import (
    aggregate_subject_probabilities,
    binary_metrics,
    class_distinctiveness,
    fgmdm_fit_predict,
    subject_sample_weights,
    subject_stratified_folds,
)
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def synthetic_epochs():
    subjects = np.repeat([f"sub-{index:03d}" for index in range(12)], [2, 3, 4] * 4)
    subject_labels = np.asarray([0] * 6 + [1] * 6)
    counts = np.asarray([2, 3, 4] * 4)
    return np.repeat(subject_labels, counts), subjects


def test_subject_weights_give_every_subject_equal_total_weight() -> None:
    y, subjects = synthetic_epochs()
    weights = subject_sample_weights(subjects)
    totals = [weights[subjects == subject].sum() for subject in np.unique(subjects)]
    np.testing.assert_allclose(totals, totals[0])
    assert len(weights) == len(y)


def test_inner_folds_are_subject_disjoint_and_cover_each_epoch_once() -> None:
    y, subjects = synthetic_epochs()
    folds = subject_stratified_folds(y, subjects, requested=5, seed=42)
    validation_count = np.zeros(len(y), dtype=int)
    for train, validation in folds:
        assert not (set(subjects[train]) & set(subjects[validation]))
        validation_count[validation] += 1
    np.testing.assert_array_equal(validation_count, 1)


def test_subject_probability_is_mean_of_epoch_probabilities() -> None:
    frame = aggregate_subject_probabilities(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.3, 0.6, 1.0]),
        np.asarray(["a", "a", "b", "b"]),
    )
    assert frame.p_ftd.tolist() == [0.2, 0.8]
    assert frame.n_epochs.tolist() == [2, 2]


def test_binary_metrics_use_ftd_as_positive_class() -> None:
    metrics = binary_metrics(np.asarray([0, 0, 1, 1]), np.asarray([0.1, 0.8, 0.7, 0.9]))
    assert metrics["sensitivity_ftd"] == 1.0
    assert metrics["specificity_ad"] == 0.5
    assert metrics["roc_auc"] == 0.75


def test_fgmdm_and_distinctiveness_accept_subject_weights() -> None:
    rng = np.random.default_rng(7)
    factors = rng.normal(size=(12, 3, 3))
    matrices = factors @ factors.transpose(0, 2, 1) + np.eye(3)
    labels = np.repeat([0, 1], 6)
    subjects = np.asarray([f"s{index}" for index in range(12)])
    for metric in ("riemann", "logeuclid", "euclid"):
        probability = fgmdm_fit_predict(
            matrices, labels, subjects, matrices[:2], metric, 1e-6
        )
        assert probability.shape == (2,)
        assert np.isfinite(probability).all()
        assert np.isfinite(class_distinctiveness(matrices, labels, subjects, metric))


def test_run_stacking_passes_configured_spd_floor(monkeypatch, tmp_path) -> None:
    config = load_config(ROOT / "config.yaml")
    config["paths"]["results_dir"] = str(tmp_path)
    subjects = np.repeat(np.asarray(["a0", "a1", "f0", "f1"]), 2)
    labels = np.repeat(np.asarray([0, 0, 1, 1]), 2)
    matrices = np.repeat(np.eye(3)[None, :, :], len(labels), axis=0)
    monkeypatch.setattr(
        evaluation,
        "_load_candidates",
        lambda _: ({"delta__correlation": matrices}, labels, subjects),
    )
    monkeypatch.setattr(evaluation, "class_distinctiveness", lambda *args: 1.0)
    seen_floors = []

    def fake_oof(x, y, subject, metric, folds, seed, floor):
        seen_floors.append(floor)
        return np.where(y == 1, 0.8, 0.2)

    def fake_predict(train_x, train_y, train_subject, test_x, metric, floor):
        seen_floors.append(floor)
        return np.full(len(test_x), 0.6)

    monkeypatch.setattr(evaluation, "oof_base_predictions", fake_oof)
    monkeypatch.setattr(evaluation, "fgmdm_fit_predict", fake_predict)
    monkeypatch.setattr(
        evaluation, "greedy_forward_selection", lambda *args: ([0], [{"step": 1}])
    )
    metrics, predictions = evaluation.run_stacking(config)
    assert len(predictions) == 4
    assert len(metrics) == 1
    assert seen_floors and set(seen_floors) == {1e-6}


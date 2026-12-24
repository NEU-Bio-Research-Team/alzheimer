"""Focused checks for the locked-fold dispersion comparison."""

import numpy as np
import pytest

from scripts import run_phase2_pd_b2 as runner
from src.phase0_b0 import evaluate, fit_features, subject_means
from src.phase0_io import GateError
from src.phase0_splits import make_splits
from src.phase2_pd_dispersion import dispersion, icc_absolute_agreement, paired_ba_interval


def test_dispersion_closed_form_and_congruence_invariance():
    a = np.array([0.2, -0.5, 0.7])
    covariances = np.stack([np.diag(np.exp(a)), np.diag(np.exp(-a))])
    mean = subject_means(covariances[None])[0]
    np.testing.assert_allclose(mean, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(dispersion(covariances, mean), a @ a, atol=1e-10)
    transform = np.array([[2.0, 1.0, 0.0], [1.0, 4.0, 0.5], [0.0, 1.0, 3.0]])
    np.testing.assert_allclose(dispersion(transform @ covariances @ transform.T, transform @ mean @ transform.T),
                               a @ a, atol=1e-10)
    assert dispersion(np.stack([np.eye(3)] * 5), np.eye(3)) == 0


def test_b2_scaler_has_688_features():
    training = np.stack([np.stack([np.eye(18) * scalar] * 4) for scalar in (1, 2, 3)])
    extras = np.arange(12).reshape(3, 4)
    references, scaler = fit_features(training, extras)
    assert references.shape == (4, 18, 18)
    assert scaler.n_features_in_ == 688
    np.testing.assert_array_equal(scaler.mean_[-4:], extras.mean(axis=0))


def test_b2_outer_perturbation_and_determinism(monkeypatch):
    import src.phase0_b0 as baseline

    labels = {f"s{index}": index % 2 for index in range(18)}
    rng = np.random.default_rng(18)
    means = {key: np.stack([np.eye(3) * factor for factor in rng.uniform(0.5, 4, 4)]) for key in labels}
    extra = {key: rng.random(4) for key in labels}
    fold = make_splits(labels, seed=12, repeats=1, outer_folds=3, inner_folds=2)[0]
    original_fit = baseline.fit_features
    seen = []

    def observe(training, supplemental):
        seen.append(supplemental.copy())
        return original_fit(training, supplemental)

    monkeypatch.setattr(baseline, "fit_features", observe)
    first = evaluate(means, labels, [fold], [0.1, 1.0], 12, diagnostics=True, extra=extra)
    for actual, partition in zip(seen, [*fold["inner"], fold], strict=True):
        np.testing.assert_array_equal(actual, np.stack([extra[key] for key in partition["train"]]))
    assert evaluate(means, labels, [fold], [0.1, 1.0], 12, diagnostics=True, extra=extra) == first
    changed = {**extra, **{key: extra[key] * 50 for key in fold["test"]}}
    result = evaluate(means, labels, [fold], [0.1, 1.0], 12, diagnostics=True, extra=changed)
    for key in ("C", "inner_mean_ba", "fit_sha256"):
        assert result[0][key] == first[0][key]
    assert result[0]["pd_probability"] != first[0]["pd_probability"]


def test_paired_predictions_require_matching_subject_order():
    fold = {"repeat": 0, "fold": 0, "test": ["a", "b"]}
    stored = dict(repeat=0, fold=0, test_subjects=["a", "b"], y_true=[0, 1],
                  y_pred=[0, 1], pd_probability=[0.2, 0.8], n_features=688,
                  **dict.fromkeys(runner.METRICS, 1.0))
    runner.check_emitted_metrics([stored], [stored], [fold], 688)
    with pytest.raises(GateError, match="Fold identities"):
        runner.check_emitted_metrics([{**stored, "test_subjects": ["b", "a"]}], [stored], [fold], 688)
    assert paired_ba_interval([stored], [stored], ["a", "b"], np.random.default_rng(1), 20) == [0, 0]


def test_b0_file_guard_detects_changes_and_does_not_write(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    file = tmp_path / "p1_pd_b0_ds004584.json"
    file.write_text("locked B0")
    expected = runner.snapshot([file])
    runner.assert_snapshot(expected)
    assert file.read_text() == "locked B0"
    file.write_text("changed B0")
    with pytest.raises(GateError, match="B0 artifact changed"):
        runner.assert_snapshot(expected)
    assert file.read_text() == "changed B0"


def test_icc_absolute_agreement_penalizes_systematic_half_difference():
    subjects = np.arange(1, 11, dtype=float)
    assert icc_absolute_agreement(np.column_stack([subjects, subjects])) == 1
    assert icc_absolute_agreement(np.column_stack([subjects, subjects + 10])) < 0.3


def test_bootstrap_weights_classes_equally_with_shared_subjects():
    from scripts.run_dispersion_followup import paired_audit

    old = dict(repeat=0, fold=0, test_subjects=["a", "b", "c", "d"],
               y_true=[0, 1, 1, 1], y_pred=[1, 1, 1, 1])
    new = {**old, "y_pred": [0, 1, 1, 1]}
    second_old = {**old, "repeat": 1}
    second_new = {**new, "repeat": 1}
    actual = paired_audit([old, second_old], [new, second_new], old["test_subjects"], 42)
    np.testing.assert_allclose(actual, [0.5, 0.5])

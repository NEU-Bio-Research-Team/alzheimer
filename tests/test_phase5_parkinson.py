import numpy as np
import pandas as pd

from src.phase5_parkinson import (
    _epoch_windows,
    _classifier,
    _positive_probability,
    _transform_features,
    bures_displacement,
    create_split_manifest,
    riemannian_mean,
    save_confusion_figure,
    spd_exp,
    spd_log,
    spd_power,
    vectorize_symmetric,
)
from src.phase6_threshold_calibration import _positive_decision_score, select_threshold
from src.e0_6_decision_head import _metrics


def _spd_matrix(seed, size=3):
    rng = np.random.default_rng(seed)
    sample = rng.normal(size=(size, size))
    return sample @ sample.T + np.eye(size) * 0.5


def test_spd_matrix_functions_reconstruct():
    matrix = _spd_matrix(2)
    root = spd_power(matrix, 0.5)
    assert np.allclose(root @ root, matrix, rtol=1e-10, atol=1e-10)
    assert np.allclose(spd_exp(spd_log(matrix)), matrix, rtol=1e-10, atol=1e-10)


def test_spd_log_is_stable_for_near_singular_input():
    matrix = np.diag([1.0, 1e-14, 1e-16])
    assert np.isfinite(spd_log(matrix)).all()
    assert np.linalg.eigvalsh(spd_power(matrix, 0.5))[0] > 0


def test_riemannian_mean_converges_on_identical_matrices():
    matrix = _spd_matrix(3)
    mean, iterations, residual, converged = riemannian_mean(
        np.repeat(matrix[None, :, :], 4, axis=0), 1e-10, 10
    )
    assert converged
    assert iterations == 1
    assert residual < 1e-10
    assert np.allclose(mean, matrix)


def test_symmetric_vectorization_preserves_frobenius_norm():
    matrix = _spd_matrix(4)
    assert np.isclose(
        np.linalg.norm(vectorize_symmetric(matrix)),
        np.linalg.norm(matrix, ord="fro"),
    )
    assert vectorize_symmetric(matrix).shape == (6,)


def test_bures_displacement_norm_matches_bures_distance():
    reference = _spd_matrix(5)
    target = _spd_matrix(6)
    root = spd_power(reference, 0.5)
    expected_squared = (
        np.trace(reference)
        + np.trace(target)
        - 2 * np.trace(spd_power(root @ target @ root, 0.5))
    )
    displacement = bures_displacement(reference, target)
    assert np.isclose(np.linalg.norm(displacement, ord="fro") ** 2, expected_squared, rtol=1e-8)


def test_geometry_references_are_fit_from_training_only():
    train = np.stack([_spd_matrix(seed) for seed in range(3)])
    heldout = _spd_matrix(20)
    covariances = train[:, None, :, :]
    heldout_cov = heldout[None, None, :, :]
    psd_train = np.zeros((3, 1, 3))
    psd_eval = np.zeros((1, 1, 3))
    config = {"airm_mean_tolerance": 1e-7, "airm_mean_max_iterations": 50}

    for method in ("airm", "logeuclidean", "bures"):
        train_features, _, diagnostics = _transform_features(
            method, covariances, heldout_cov, psd_train, psd_eval, config=config
        )
        altered_eval = heldout_cov * 1000
        train_features_again, _, diagnostics_again = _transform_features(
            method, covariances, altered_eval, psd_train, psd_eval, config=config
        )
        assert np.allclose(train_features, train_features_again)
        assert diagnostics == diagnostics_again


def test_banded_feature_dimensions_are_consistent():
    covariances = np.stack(
        [[_spd_matrix(seed + band * 10) for band in range(2)] for seed in range(4)]
    )
    psd = np.ones((4, 2, 3))
    config = {"airm_mean_tolerance": 1e-7, "airm_mean_max_iterations": 50}
    for method in ("covariance", "airm", "logeuclidean", "bures", "psd"):
        train_features, eval_features, _ = _transform_features(
            method,
            covariances[:3],
            covariances[3:],
            psd[:3],
            psd[3:],
            config=config,
        )
        assert train_features.shape[0] == 3
        assert eval_features.shape[0] == 1
        assert train_features.shape[1] == eval_features.shape[1]
        assert np.isfinite(train_features).all()
        assert np.isfinite(eval_features).all()


def test_calibrated_predictions_match_positive_probability():
    rng = np.random.default_rng(12)
    labels = np.tile([0, 1], 30)
    features = rng.normal(size=(len(labels), 4))
    features[:, 0] += labels * 2.0
    model = _classifier(1.0, 42).fit(features, labels)
    probabilities = _positive_probability(model, features)
    predictions = model.predict(features)
    assert np.array_equal(predictions, (probabilities >= 0.5).astype(int))


def test_oriented_decision_score_matches_calibrated_probability_ranking():
    rng = np.random.default_rng(13)
    labels = np.tile([0, 1], 30)
    features = rng.normal(size=(len(labels), 4))
    features[:, 0] += labels * 2.0
    model = _classifier(1.0, 42).fit(features, labels)
    probabilities = _positive_probability(model, features)
    decisions = _positive_decision_score(model, features)
    assert np.corrcoef(probabilities, decisions)[0, 1] > 0.98


def test_epoch_windows_reports_tail_samples():
    data = np.arange(2 * 15).reshape(2, 15)
    epochs, n_epochs, tail_samples = _epoch_windows(data, 2.0, 0.0, 7.5, 2.0)
    assert epochs.shape == (3, 2, 4)
    assert n_epochs == 3
    assert tail_samples == 3


def test_split_manifest_is_subject_disjoint_and_persistent(tmp_path):
    participants = pd.DataFrame(
        {
            "participant_id": [f"sub-{index:03d}" for index in range(30)],
            "subject_id": [f"subject-{index}" for index in range(30)],
            "group": ["HC"] * 10 + ["PD"] * 20,
            "age": [60] * 30,
            "sex": ["F"] * 30,
        }
    )
    path = tmp_path / "manifest.csv"
    manifest = create_split_manifest(
        participants, path, {"HC": 0, "PD": 1}, test_fraction=0.2, seed=42
    )
    development = set(manifest.loc[manifest.partition == "development", "participant_id"])
    test = set(manifest.loc[manifest.partition == "test", "participant_id"])
    assert not development.intersection(test)
    assert len(test) == 6
    assert manifest.loc[manifest.partition == "test", "group"].value_counts().to_dict() == {
        "PD": 4,
        "HC": 2,
    }
    assert create_split_manifest(
        participants, path, {"HC": 0, "PD": 1}, test_fraction=0.2, seed=42
    ).equals(manifest)


def test_confusion_figure_is_written_for_each_method(tmp_path):
    methods = ("psd", "covariance", "airm", "logeuclidean", "bures")
    predictions = pd.DataFrame(
        [
            {"method": method, "true_label": truth, "predicted_label": predicted}
            for method in methods
            for truth, predicted in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
    )
    output = tmp_path / "confusion.png"
    save_confusion_figure(predictions, output)
    assert output.exists()
    assert output.stat().st_size > 0


def test_threshold_selection_is_deterministic_and_training_only():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.7, 0.8])
    threshold, score = select_threshold(labels, probabilities)
    assert threshold == 0.5
    assert score == 1.0
    assert select_threshold(labels, probabilities) == (threshold, score)


def test_e0_6_metrics_use_explicit_multiclass_ovr_auroc():
    labels = np.array([0, 1, 2, 0, 1, 2])
    predictions = np.array([0, 1, 1, 2, 1, 2])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.2, 0.5, 0.3],
            [0.2, 0.2, 0.6],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    metrics = _metrics(labels, predictions, probabilities)
    assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
    assert 0.0 <= metrics["auroc"] <= 1.0
    assert np.isnan(metrics["auprc"])

import json

import numpy as np
import pandas as pd

from src.e2_epoch_aggregation import (
    EpochTaskData,
    _aggregate_subject_features,
    _channel_indices,
    _epoch_training_weights,
    _fit_geometry_reference,
    _metrics,
    _transform_epochs,
    load_epoch_archive,
    run_task_cv,
    save_epoch_archive,
)


def _spd(seed, size=3):
    rng = np.random.default_rng(seed)
    sample = rng.normal(size=(size, size))
    return sample @ sample.T + np.eye(size) * 0.75


def test_canonical_channel_mapping_reorders_and_renames_temporal_sites():
    canonical = ["Fp1", "T3", "T4", "T5", "T6"]
    source_order = ["T8", "Fp1", "P8", "T7", "P7"]
    mapping = {"Fp1": "Fp1", "T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    assert _channel_indices(source_order, canonical, mapping) == [1, 3, 0, 4, 2]


def test_epoch_classifier_weights_equalize_each_subject_and_class():
    labels = np.array([0, 0, 1])
    lengths = [2, 8, 4]
    weights = _epoch_training_weights(labels, lengths)
    totals = [weights[:2].sum(), weights[2:10].sum(), weights[10:].sum()]
    assert np.allclose(totals, [0.25, 0.25, 0.5])
    assert np.isclose(weights.sum(), 1)


def test_geometry_reference_uses_only_training_subject_covariances():
    training = [np.stack([_spd(seed + epoch) for epoch in range(3)])[:, None] for seed in range(4)]
    heldout = np.stack([_spd(100 + epoch) for epoch in range(3)])[:, None]
    reference, diagnostics = _fit_geometry_reference(
        training, "logeuclidean", {"airm_tolerance": 1e-7}
    )
    changed_heldout = heldout * 100
    reference_again, diagnostics_again = _fit_geometry_reference(
        training, "logeuclidean", {"airm_tolerance": 1e-7}
    )
    assert np.allclose(reference, reference_again)
    assert diagnostics == diagnostics_again
    before = _transform_epochs(heldout, "logeuclidean", reference)
    after = _transform_epochs(changed_heldout, "logeuclidean", reference)
    assert not np.allclose(before, after)
    assert np.allclose(reference, reference_again)
    assert reference.shape == (1, 3, 3)


def test_aggregation_shapes_and_half_vectorization():
    subject = np.stack(
        [[_spd(seed + band * 10) for band in range(2)] for seed in range(5)]
    )
    reference, _ = _fit_geometry_reference([subject], "logeuclidean", {})
    expected_epoch_shape = (5, 2 * 6)
    assert _transform_epochs(subject, "logeuclidean", reference).shape == expected_epoch_shape
    assert _aggregate_subject_features(
        subject, "logeuclidean", "early_covariance", reference
    ).shape == (12,)
    assert _aggregate_subject_features(
        subject, "logeuclidean", "epoch_mean", reference
    ).shape == (12,)
    mean_std = _aggregate_subject_features(
        subject, "logeuclidean", "epoch_mean_std", reference
    )
    assert mean_std.shape == (24,)
    assert np.isfinite(mean_std).all()


def test_epoch_archive_round_trip_preserves_subject_order_and_covariances(tmp_path):
    covariances = [np.stack([_spd(20 + i), _spd(30 + i)])[:, None] for i in range(4)]
    data = EpochTaskData(
        participant_ids=np.asarray(["a", "b", "c", "d"]),
        labels=np.asarray([0, 0, 1, 1]),
        covariances=covariances,
        diagnostics=pd.DataFrame(
            {
                "participant_id": ["a", "b", "c", "d"],
                "n_epochs_retained": [2, 2, 2, 2],
            }
        ),
        band_names=("alpha",),
        channel_names=("a", "b", "c"),
    )
    path = tmp_path / "epochs.npz"
    save_epoch_archive(data, path)
    restored = load_epoch_archive(path)
    assert restored.participant_ids.tolist() == data.participant_ids.tolist()
    assert restored.labels.tolist() == data.labels.tolist()
    for expected, actual in zip(data.covariances, restored.covariances):
        assert np.allclose(expected, actual, rtol=1e-6, atol=1e-6)


def test_nested_cv_runs_all_aggregation_modes_subject_wise():
    rng = np.random.default_rng(42)
    labels = np.tile([0, 1], 12)
    subject_covariances = []
    for label in labels:
        epochs = []
        for _ in range(4):
            covariance = _spd(int(rng.integers(10_000)))
            covariance[0, 0] += 0.5 * label
            epochs.append(covariance)
        subject_covariances.append(np.asarray(epochs)[:, None])
    data = EpochTaskData(
        participant_ids=np.asarray([f"sub-{index:02d}" for index in range(len(labels))]),
        labels=labels,
        covariances=subject_covariances,
        diagnostics=pd.DataFrame(
            {
                "participant_id": [f"sub-{index:02d}" for index in range(len(labels))],
                "max_epoch_covariance_condition": np.ones(len(labels)),
                "n_epochs_retained": np.full(len(labels), 4),
            }
        ),
        band_names=("alpha",),
        channel_names=("a", "b", "c"),
    )
    evaluation = {
        "geometry": ["logeuclidean"],
        "aggregation": [
            "early_covariance",
            "epoch_mean",
            "epoch_mean_std",
            "epoch_prediction",
        ],
        "classifier": "logistic_regression",
        "c_values": [0.1, 1.0],
        "outer_splits": 2,
        "outer_repeats": 1,
        "inner_splits": 2,
        "split_seed": 42,
    }
    results, predictions = run_task_cv(data, "PD_HC", evaluation, {})
    assert len(results) == 8
    assert len(predictions) == len(labels) * 4
    assert set(results["aggregation"]) == set(evaluation["aggregation"])
    coverage = predictions.groupby(["aggregation", "participant_id"]).size()
    assert (coverage == 1).all()
    assert results["confusion_matrix"].map(lambda value: np.asarray(json.loads(value)).shape).apply(
        lambda shape: shape == (2, 2)
    ).all()
    assert np.isfinite(
        predictions["probabilities"]
        .map(lambda value: sum(json.loads(value)))
        .to_numpy()
    ).all()


def test_e2_metrics_report_binary_orientation_and_calibration_score():
    labels = np.array([0, 0, 1, 1])
    predictions = np.array([0, 0, 1, 0])
    probabilities = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.7, 0.3]])
    result = _metrics(labels, predictions, probabilities, np.array([0, 1]))
    assert result["recall_class_1"] == 0.5
    assert result["auroc"] == 1.0
    assert np.isclose(result["brier_score"], 0.145)

import numpy as np
from types import SimpleNamespace

from src.biology_guided import (
    BiologyFeatures,
    REGION_PAIRS,
    _spd_branch_features,
    _connectivity_from_fourier,
    _dpli_from_imaginary_csd,
    _get_features,
    _spectral_features,
    _validate_regions,
    _b3_gate_decision,
    connectivity_gate,
    run_benchmark,
)


def _config():
    regions = {
        "frontal": ["Fp1", "Fp2"],
        "central": ["C3", "C4"],
        "temporal": ["T3", "T4"],
        "parietal": ["P3", "P4"],
        "occipital": ["O1", "O2"],
    }
    return {
        "sampling_rate_hz": 100,
        "bands_hz": {
            "delta": [1.0, 4.0],
            "theta": [4.0, 8.0],
            "alpha": [8.0, 13.0],
            "beta": [13.0, 30.0],
        },
        "relative_power_total_band_hz": [1.0, 40.0],
        "alpha_peak_search_hz": [7.0, 13.0],
        "alpha_peak_min_prominence_ratio": 1.5,
        "minimum_epochs_per_reliability_half": 4,
        "multitaper_time_bandwidth": 2.0,
        "multitaper_count": 3,
        "regions": regions,
    }


def test_regions_cover_each_canonical_channel_exactly_once():
    channels = ["Fp1", "Fp2", "C3", "C4", "T3", "T4", "P3", "P4", "O1", "O2"]
    regions = _config()["regions"]
    indices = _validate_regions(channels, regions)
    assert set(indices) == set(regions)
    assert sum(map(len, indices.values())) == len(channels)


def test_region_validation_rejects_missing_or_overlapping_electrodes():
    channels = ["Fp1", "Fp2", "C3", "C4", "T3", "T4", "P3", "P4", "O1", "O2"]
    bad = _config()["regions"] | {"extra": ["Fp1", "Fp2"]}
    try:
        _validate_regions(channels, bad)
    except ValueError as error:
        assert "exactly one region" in str(error)
    else:
        raise AssertionError("Overlapping regional assignment was accepted")


def test_debiased_wpli_separates_phase_lag_from_zero_lag():
    rng = np.random.default_rng(4)
    sfreq = 100
    time = np.arange(500) / sfreq
    lagged = []
    zero_lag = []
    for _ in range(24):
        phase = rng.uniform(-np.pi, np.pi)
        source = np.sin(2 * np.pi * 10 * time + phase)
        lagged.append(np.stack([source, np.sin(2 * np.pi * 10 * time + phase + np.pi / 2)]))
        zero_lag.append(np.stack([source, source.copy()]))
    tapers = __import__("scipy").signal.windows.dpss(500, NW=2, Kmax=3, sym=False)
    frequencies = np.fft.rfftfreq(500, 1 / sfreq)
    band_mask = (frequencies >= 8) & (frequencies < 13)

    def estimate(epochs):
        coeff = np.fft.rfft(np.asarray(epochs)[:, None] * tapers[None, :, None], axis=-1)
        imaginary = np.imag(coeff[:, :, 0] * np.conjugate(coeff[:, :, 1])).mean(axis=1)
        return float(np.mean(_dpli_from_imaginary_csd(imaginary[:, band_mask])))

    assert estimate(lagged) > 0.8
    assert abs(estimate(zero_lag)) < 0.1


def test_regional_connectivity_feature_dimension_and_finiteness():
    config = _config()
    channels = ["Fp1", "Fp2", "C3", "C4", "T3", "T4", "P3", "P4", "O1", "O2"]
    regions = _validate_regions(channels, config["regions"])
    rng = np.random.default_rng(12)
    epochs = rng.normal(size=(12, len(channels), 500))
    tapers = __import__("scipy").signal.windows.dpss(500, NW=2, Kmax=3, sym=False)
    coeff = np.fft.rfft(epochs[:, None] * tapers[None, :, None], axis=-1)
    frequencies = np.fft.rfftfreq(500, 1 / config["sampling_rate_hz"])
    features, names = _connectivity_from_fourier(
        coeff, frequencies, config, regions, np.arange(12)
    )
    assert len(REGION_PAIRS) == 15
    assert features.shape == (len(config["bands_hz"]) * len(REGION_PAIRS),)
    assert len(names) == len(features)
    assert np.isfinite(features).all()


def test_spectral_features_include_regional_contrasts_and_alpha_quality():
    config = _config()
    channels = ["Fp1", "Fp2", "C3", "C4", "T3", "T4", "P3", "P4", "O1", "O2"]
    regions = _validate_regions(channels, config["regions"])
    rng = np.random.default_rng(13)
    sfreq = config["sampling_rate_hz"]
    time = np.arange(500) / sfreq
    epochs = rng.normal(scale=0.1, size=(10, len(channels), 500))
    epochs[:, 6:] += np.sin(2 * np.pi * 10 * time)[None, None, :]
    features, names, diagnostics = _spectral_features(epochs, sfreq, config, regions)
    assert len(features) == len(names)
    assert "spectral_contrast_alpha_frontal_minus_occipital" in names
    assert "posterior_alpha_peak_hz" in names
    assert diagnostics["posterior_alpha_peak_measurable"]
    assert np.isfinite(features[np.isfinite(features)]).all()


def test_connectivity_gate_requires_all_task_reliability():
    gate = {
        "minimum_median_split_half_spearman": 0.3,
        "minimum_fraction_positive_reliability": 0.7,
        "maximum_missing_feature_fraction": 0.0,
    }
    def features(task, scores):
        return BiologyFeatures(
            participant_ids=np.asarray([f"{task}-{i}" for i in range(len(scores))]),
            labels=np.zeros(len(scores), dtype=int),
            spectral=np.zeros((len(scores), 1)),
            connectivity=np.zeros((len(scores), 1)),
            spectral_names=("spectral",),
            connectivity_names=("connectivity",),
            diagnostics=__import__("pandas").DataFrame(
                {
                    "connectivity_split_half_spearman": scores,
                    "connectivity_missing_feature_fraction": np.zeros(len(scores)),
                }
            ),
            metadata=__import__("pandas").DataFrame(),
        )

    passed, report = connectivity_gate(
        {"AD": features("AD", [0.4, 0.5, 0.6]), "PD": features("PD", [0.4, 0.5, 0.6])},
        gate,
    )
    assert passed and report.gate_pass.all()
    passed, report = connectivity_gate(
        {"AD": features("AD", [0.4, 0.5, 0.6]), "PD": features("PD", [-0.4, -0.5, -0.6])},
        gate,
    )
    assert not passed
    assert not report.loc[report.task == "PD", "gate_pass"].item()


def test_b1_b2_do_not_add_spd_when_covariances_are_available():
    data = BiologyFeatures(
        participant_ids=np.asarray(["a", "b", "c"], dtype=str),
        labels=np.asarray([0, 1, 0]),
        spectral=np.ones((3, 2)),
        connectivity=np.ones((3, 1)),
        spectral_names=("s1", "s2"),
        connectivity_names=("c1",),
        diagnostics=__import__("pandas").DataFrame(),
        metadata=__import__("pandas").DataFrame(),
    )
    train, evaluation = _get_features(
        data, object(), np.asarray([0, 1]), np.asarray([2]), "B1_spectral", "logeuclidean"
    )
    assert len(train) == len(evaluation) == 1
    train, evaluation = _get_features(
        data,
        object(),
        np.asarray([0, 1]),
        np.asarray([2]),
        "B2_spectral_connectivity",
        "logeuclidean",
    )
    assert len(train) == len(evaluation) == 2


def test_logeuclidean_reference_is_fit_from_training_subjects_only():
    class CovarianceArchive:
        covariances = [
            np.asarray([[[[1.0, 0.0], [0.0, 2.0]]]]),
            np.asarray([[[[2.0, 0.0], [0.0, 3.0]]]]),
            np.asarray([[[[5.0, 0.0], [0.0, 7.0]]]]),
        ]

    archive = CovarianceArchive()
    train_indices = np.asarray([0, 1])
    evaluation_indices = np.asarray([2])
    train_before, evaluation_before = _spd_branch_features(
        archive, train_indices, evaluation_indices, "logeuclidean"
    )
    archive.covariances[2] = np.asarray([[[[50.0, 0.0], [0.0, 70.0]]]])
    train_after, evaluation_after = _spd_branch_features(
        archive, train_indices, evaluation_indices, "logeuclidean"
    )
    np.testing.assert_allclose(train_before, train_after)
    assert not np.allclose(evaluation_before, evaluation_after)


def test_b3_gate_uses_inner_fold_evidence_and_requires_consistency():
    gate = {
        "minimum_inner_folds_improved": 2,
        "minimum_mean_inner_balanced_accuracy_gain": 0.0,
        "maximum_disease_recall_loss": 0.05,
        "require_both_tasks": True,
    }

    def evidence(task, split, branch, scores):
        labels = (0, 1) if task == "PD_HC" else (0, 1, 2)
        return [
            {
                "balanced_accuracy": score,
                "class_recalls": {str(label): 0.7 for label in labels},
            }
            for score in scores
        ]

    rows = {}
    for task in ("AD_FTD_HC", "PD_HC"):
        for split in range(2):
            rows[(task, split, "B1_spectral")] = evidence(
                task, split, "B1_spectral", [0.5, 0.6, 0.5]
            )
            rows[(task, split, "B2_spectral_connectivity")] = evidence(
                task, split, "B2_spectral_connectivity", [0.6, 0.7, 0.5]
            )
    passed = _b3_gate_decision(rows, ("AD_FTD_HC", "PD_HC"), 2, gate, covariance_available=True)
    assert passed["data_gate_pass"]
    assert passed["run_b3"]
    assert passed["shared_outer_training_gate"] == [True, True]

    rows[("PD_HC", 1, "B2_spectral_connectivity")] = evidence(
        "PD_HC", 1, "B2_spectral_connectivity", [0.4, 0.5, 0.4]
    )
    failed = _b3_gate_decision(rows, ("AD_FTD_HC", "PD_HC"), 2, gate, covariance_available=True)
    assert not failed["data_gate_pass"]
    assert failed["run_b3"]
    assert failed["shared_outer_training_gate"] == [True, False]
    assert not failed["task_checks"]["PD_HC"]["outer_training_splits"][1]["fold_gate_pass"]
    assert failed["task_checks"]["PD_HC"]["outer_training_splits"][0]["fold_gate_pass"]


def test_nested_benchmark_emits_complete_b1_b2_and_fold_gated_policy():
    rng = np.random.default_rng(31)
    tasks = {}
    covariances = {}
    labels_by_task = {
        "AD_FTD_HC": np.repeat([0, 1, 2], 6),
        "PD_HC": np.repeat([0, 1], 9),
    }
    for task, labels in labels_by_task.items():
        spectral = rng.normal(size=(len(labels), 4))
        connectivity = rng.normal(size=(len(labels), 2))
        spectral[:, 0] += labels
        connectivity[:, 0] += labels
        tasks[task] = BiologyFeatures(
            participant_ids=np.asarray([f"{task}-{i}" for i in range(len(labels))]),
            labels=labels,
            spectral=spectral,
            connectivity=connectivity,
            spectral_names=("s1", "s2", "s3", "s4"),
            connectivity_names=("c1", "c2"),
            diagnostics=__import__("pandas").DataFrame(),
            metadata=__import__("pandas").DataFrame(),
        )
        covariances[task] = SimpleNamespace(
            covariances=[
                np.asarray(
                    [
                        [
                            [[1.0 + 0.1 * label, 0.01], [0.01, 2.0 + 0.1 * label]]
                        ],
                        [
                            [[1.2 + 0.1 * label, 0.02], [0.02, 2.2 + 0.1 * label]]
                        ],
                    ]
                )
                for label in labels
            ]
        )
    results, predictions, gate = run_benchmark(
        tasks,
        {
            "outer_splits": 2,
            "outer_repeats": 1,
            "inner_splits": 2,
            "split_seed": 3,
            "c_values": [0.1, 1.0],
            "positive_label": 1,
            "threshold_metric": "balanced_accuracy",
        },
        {
            "minimum_inner_folds_improved": 1,
            "minimum_mean_inner_balanced_accuracy_gain": -1.0,
            "maximum_disease_recall_loss": 1.0,
            "require_both_tasks": True,
        },
        covariances,
    )
    assert set(results["branch"]) == {
        "B1_spectral",
        "B2_spectral_connectivity",
        "B2_or_B3_inner_gated",
    }
    assert len(results) == 2 * len(tasks) * 3
    assert predictions.groupby("task").size().to_dict() == {
        "AD_FTD_HC": len(labels_by_task["AD_FTD_HC"]) * 3,
        "PD_HC": len(labels_by_task["PD_HC"]) * 3,
    }
    base = results[results["branch"].isin(["B1_spectral", "B2_spectral_connectivity"])]
    assert set(base["geometry"]) == {"none"}
    assert gate["selection_data_policy"].startswith("Inner out-of-fold")

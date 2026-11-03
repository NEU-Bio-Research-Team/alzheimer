"""Subject-level preprocessing and evaluation for the ds007526 PD/HC pilot."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import yaml
from scipy import signal
from scipy.integrate import trapezoid
from sklearn.calibration import CalibratedClassifierCV
from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


AUXILIARY_CHANNELS = ("EOG1", "EOG2", "EOG3", "EOG4", "VREF")
METHODS = ("psd", "covariance", "airm", "logeuclidean", "bures")


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def create_split_manifest(
    participants: pd.DataFrame,
    path: Path,
    label_map: dict[str, int],
    test_fraction: float,
    seed: int,
) -> pd.DataFrame:
    required = {"participant_id", "group", "age", "sex"}
    missing = required.difference(participants.columns)
    if missing:
        raise ValueError(f"participants.tsv is missing columns: {sorted(missing)}")
    if participants["participant_id"].duplicated().any():
        raise ValueError("participants.tsv contains duplicate participant IDs")
    if set(participants["group"]) != set(label_map):
        raise ValueError("Participant group labels do not match the configured label map")

    ids = participants["participant_id"].to_numpy()
    labels = participants["group"].map(label_map).to_numpy()
    train_ids, test_ids = train_test_split(
        ids,
        test_size=test_fraction,
        random_state=seed,
        stratify=labels,
    )
    partition_by_id = {subject: "development" for subject in train_ids}
    partition_by_id.update({subject: "test" for subject in test_ids})

    output = participants.copy()
    output.insert(2, "label", output["group"].map(label_map).astype(int))
    output["partition"] = output["participant_id"].map(partition_by_id)
    output["split_seed"] = seed
    columns = [
        "participant_id",
        "subject_id",
        "group",
        "label",
        "partition",
        "split_seed",
        "age",
        "sex",
        "updrs_part_iii",
        "updrs_total",
        "moca",
        "disease_duration",
        "ledd",
    ]
    output = output[[column for column in columns if column in output.columns]]
    output = output.sort_values("participant_id").reset_index(drop=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        previous = pd.read_csv(path)
        if not previous.equals(output):
            raise FileExistsError(
                f"Existing split manifest differs from the configured split: {path}"
            )
    else:
        output.to_csv(path, index=False)
    return output


def _epoch_windows(
    data: np.ndarray,
    sfreq: float,
    start_seconds: float,
    stop_seconds: float,
    epoch_seconds: float,
) -> tuple[np.ndarray, int, int]:
    samples_per_epoch = int(round(sfreq * epoch_seconds))
    start_sample = int(np.ceil(start_seconds * sfreq - 1e-10))
    stop_sample = int(np.floor(stop_seconds * sfreq + 1e-10))
    available_samples = max(0, stop_sample - start_sample)
    n_epochs = available_samples // samples_per_epoch
    if n_epochs == 0:
        raise ValueError("Recording contains no complete epochs after the selected crop")
    end_sample = start_sample + n_epochs * samples_per_epoch
    epochs = data[:, start_sample:end_sample]
    epochs = epochs.reshape(data.shape[0], n_epochs, samples_per_epoch).transpose(1, 0, 2)
    tail_samples = available_samples - n_epochs * samples_per_epoch
    return epochs, n_epochs, tail_samples


def _epoch_interval(events: pd.DataFrame, duration: float, settling_seconds: float) -> tuple[float, float]:
    if not {"onset", "duration", "trial_type"}.issubset(events.columns):
        raise ValueError("events.tsv lacks onset, duration, or trial_type")
    boundaries = events.loc[events["trial_type"] == "boundary"]
    start = 0.0
    if not boundaries.empty:
        start = float((boundaries["onset"] + boundaries["duration"]).max())
    start += settling_seconds

    breaks = events.loc[
        (events["trial_type"] == "break cnt") & (events["onset"] > start),
        "onset",
    ]
    stop = min(duration, float(breaks.min())) if not breaks.empty else duration
    if stop <= start:
        raise ValueError(f"Invalid usable interval: start={start}, stop={stop}")
    return start, stop


def _validate_subject_channels(
    raw: mne.io.BaseRaw,
    channels: pd.DataFrame,
    expected_order: tuple[str, ...] | None,
    config: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if "name" not in channels or "units" not in channels:
        raise ValueError("channels.tsv must contain name and units columns")
    if "type" in channels and set(channels["type"].astype(str)) != {"EEG"}:
        raise ValueError("Channel types differ from the audited BIDS metadata")
    if "status" in channels and set(channels["status"].astype(str).str.lower()) != {"good"}:
        raise ValueError("Non-good channel status requires an explicit preprocessing policy")
    if "sampling_frequency" in channels:
        frequencies = channels["sampling_frequency"].dropna().astype(float).unique()
        if len(frequencies) != 1 or frequencies[0] != config["expected_sfreq_hz"]:
            raise ValueError("Channel sidecar sampling frequency is inconsistent")
    sidecar_order = tuple(channels["name"].astype(str))
    if tuple(raw.ch_names) != sidecar_order:
        raise ValueError("EEGLAB channel order does not match channels.tsv")
    if expected_order is not None and sidecar_order != expected_order:
        raise ValueError("Channel order differs from the first processed subject")
    if len(sidecar_order) != config["expected_channel_count_in_file"]:
        raise ValueError(f"Unexpected channel count: {len(sidecar_order)}")
    expected_units = config["units_in_bids"]
    if set(channels["units"].astype(str)) != {expected_units}:
        raise ValueError("Channel units differ from the audited BIDS units")

    excluded = tuple(config["excluded_channels"])
    if not set(excluded).issubset(sidecar_order):
        raise ValueError(f"Expected auxiliary channel labels are missing: {excluded}")
    scalp = tuple(name for name in sidecar_order if name not in excluded)
    if len(scalp) != config["expected_scalp_channel_count"]:
        raise ValueError(f"Unexpected selected channel count: {len(scalp)}")
    if float(raw.info["sfreq"]) != float(config["expected_sfreq_hz"]):
        raise ValueError(f"Unexpected sampling frequency: {raw.info['sfreq']}")
    return sidecar_order, scalp


def preprocess_subject(
    raw_root: Path,
    subject: str,
    config: dict[str, Any],
    expected_order: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], tuple[str, ...]]:
    eeg_path = raw_root / subject / "eeg" / f"{subject}_task-rest_eeg.set"
    channels_path = raw_root / subject / "eeg" / f"{subject}_task-rest_channels.tsv"
    events_path = raw_root / subject / "eeg" / f"{subject}_task-rest_events.tsv"
    for path in (eeg_path, channels_path, events_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required resting-state input is missing: {path}")

    raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
    channel_table = pd.read_csv(channels_path, sep="\t")
    channel_order, scalp_channels = _validate_subject_channels(
        raw, channel_table, expected_order, config
    )
    events = pd.read_csv(events_path, sep="\t")
    sfreq = float(raw.info["sfreq"])
    duration = raw.n_times / sfreq
    start, stop = _epoch_interval(
        events,
        duration,
        float(config["boundary_settling_seconds"]),
    )
    data = raw.get_data(picks=list(scalp_channels))
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite raw EEG values for {subject}")

    low, high = map(float, config["filter_hz"])
    broadband = mne.filter.filter_data(
        data, sfreq=sfreq, l_freq=low, h_freq=high, verbose="ERROR"
    )
    broadband_epochs, n_epochs, tail_samples = _epoch_windows(
        broadband,
        sfreq,
        start,
        stop,
        float(config["epoch_duration_seconds"]),
    )
    if not np.isfinite(broadband_epochs).all():
        raise ValueError(f"Non-finite filtered EEG values for {subject}")

    frequencies, spectral_density = signal.welch(
        broadband_epochs,
        fs=sfreq,
        nperseg=min(int(4 * sfreq), broadband_epochs.shape[-1]),
        noverlap=min(int(2 * sfreq), broadband_epochs.shape[-1] // 2),
        axis=-1,
        detrend="constant",
        scaling="density",
    )
    band_names = tuple(config["bands_hz"])
    band_powers = []
    covariances = []
    covariance_min_eigenvalues = []
    covariance_max_conditions = []

    for band_name in band_names:
        band_low, band_high = map(float, config["bands_hz"][band_name])
        mask = (frequencies >= band_low) & (frequencies < band_high)
        if mask.sum() < 2:
            raise ValueError(f"Insufficient PSD bins for band {band_name}")
        power_per_epoch = trapezoid(
            spectral_density[..., mask], x=frequencies[mask], axis=-1
        )
        mean_power = power_per_epoch.mean(axis=0)
        band_powers.append(np.log(np.maximum(mean_power, np.finfo(float).tiny)))

        band_data = mne.filter.filter_data(
            data,
            sfreq=sfreq,
            l_freq=band_low,
            h_freq=band_high,
            verbose="ERROR",
        )
        band_epochs, band_epoch_count, _ = _epoch_windows(
            band_data,
            sfreq,
            start,
            stop,
            float(config["epoch_duration_seconds"]),
        )
        if band_epoch_count != n_epochs:
            raise RuntimeError("Band-filtered epoch count changed unexpectedly")
        epoch_covariances = np.stack(
            [LedoitWolf().fit(epoch.T).covariance_ for epoch in band_epochs]
        )
        mean_epoch_covariance = epoch_covariances.mean(axis=0)
        mean_covariance = (mean_epoch_covariance + mean_epoch_covariance.T) / 2
        eigenvalues = np.linalg.eigvalsh(mean_covariance)
        if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= 0:
            raise ValueError(f"Non-SPD subject covariance for {subject}, band {band_name}")
        covariances.append(mean_covariance)
        covariance_min_eigenvalues.append(float(eigenvalues[0]))
        covariance_max_conditions.append(float(eigenvalues[-1] / eigenvalues[0]))

    raw_std = np.std(data, axis=1)
    filtered_std = np.std(broadband_epochs, axis=(0, 2))
    filtered_ptp = np.median(np.ptp(broadband_epochs, axis=2), axis=0)
    diagnostics = {
        "participant_id": subject,
        "sampling_frequency_hz": sfreq,
        "recording_duration_seconds": duration,
        "selected_channel_count": len(scalp_channels),
        "selected_channels": "|".join(scalp_channels),
        "excluded_channels": "|".join(config["excluded_channels"]),
        "epoch_start_seconds": start,
        "epoch_stop_seconds": stop,
        "n_epochs_retained": n_epochs,
        "n_epochs_rejected": 0,
        "tail_dropped_samples": tail_samples,
        "raw_median_channel_std_uV": float(np.median(raw_std) * 1e6),
        "filtered_median_channel_std_uV": float(np.median(filtered_std) * 1e6),
        "filtered_median_epoch_ptp_uV": float(np.median(filtered_ptp) * 1e6),
        "minimum_covariance_eigenvalue": min(covariance_min_eigenvalues),
        "maximum_covariance_condition_number": max(covariance_max_conditions),
    }
    return (
        np.stack(covariances),
        np.stack(band_powers),
        diagnostics,
        channel_order,
    )


def prepare_subject_features(
    participants: pd.DataFrame,
    raw_root: Path,
    config: dict[str, Any],
    diagnostics_path: Path,
    feature_path: Path,
    subjects: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, tuple[str, ...]]:
    selected = participants if subjects is None else participants.loc[
        participants["participant_id"].isin(subjects)
    ]
    if selected.empty:
        raise ValueError("No participant rows selected for preprocessing")
    subject_ids = selected["participant_id"].astype(str).tolist()
    covariance_rows = []
    psd_rows = []
    diagnostics = []
    canonical_order = None

    for subject in subject_ids:
        covariance, psd, subject_diagnostics, order = preprocess_subject(
            raw_root, subject, config, canonical_order
        )
        canonical_order = order if canonical_order is None else canonical_order
        covariance_rows.append(covariance)
        psd_rows.append(psd)
        diagnostics.append(subject_diagnostics)

    diagnostics_frame = pd.DataFrame(diagnostics)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_frame.to_csv(diagnostics_path, index=False)
    if subjects is None:
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            feature_path,
            subject_ids=np.asarray(subject_ids),
            covariances=np.stack(covariance_rows),
            psd=np.stack(psd_rows),
            band_names=np.asarray(tuple(config["bands_hz"])),
            channel_order=np.asarray(canonical_order),
        )
    return (
        np.stack(covariance_rows),
        np.stack(psd_rows),
        diagnostics_frame,
        canonical_order or (),
    )


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) * 0.5


def _symmetric_function(matrix: np.ndarray, function: Any) -> np.ndarray:
    values, vectors = np.linalg.eigh(_symmetrize(matrix))
    transformed = function(values)
    if not np.isfinite(transformed).all():
        raise FloatingPointError("SPD matrix function produced non-finite eigenvalues")
    result = (vectors * transformed) @ vectors.T
    return _symmetrize(result)


def spd_power(matrix: np.ndarray, exponent: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(_symmetrize(matrix))
    floor = max(float(values[-1]) * 1e-12, np.finfo(float).tiny)
    values = np.maximum(values, floor)
    powered = np.power(values, exponent)
    result = (vectors * powered) @ vectors.T
    return _symmetrize(result)


def spd_log(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(_symmetrize(matrix))
    floor = max(float(values[-1]) * 1e-12, np.finfo(float).tiny)
    if values[-1] <= 0:
        raise ValueError("Expected a positive-definite matrix")
    result = (vectors * np.log(np.maximum(values, floor))) @ vectors.T
    return _symmetrize(result)


def spd_exp(matrix: np.ndarray) -> np.ndarray:
    return _symmetric_function(matrix, np.exp)


def vectorize_symmetric(matrix: np.ndarray) -> np.ndarray:
    matrix = _symmetrize(matrix)
    rows, columns = np.triu_indices(matrix.shape[0])
    values = matrix[rows, columns].copy()
    values[rows != columns] *= np.sqrt(2.0)
    return values


def riemannian_mean(
    matrices: np.ndarray,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, int, float, bool]:
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError("Expected a stack of square covariance matrices")
    mean = _symmetrize(matrices.mean(axis=0))
    for iteration in range(1, max_iterations + 1):
        root = spd_power(mean, 0.5)
        inverse_root = spd_power(mean, -0.5)
        tangent = np.mean(
            [
                spd_log(inverse_root @ matrix @ inverse_root)
                for matrix in matrices
            ],
            axis=0,
        )
        residual = float(np.linalg.norm(tangent, ord="fro"))
        mean = _symmetrize(root @ spd_exp(tangent) @ root)
        if residual <= tolerance:
            return mean, iteration, residual, True
    return mean, max_iterations, residual, False


def bures_displacement(reference: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    reference_root = spd_power(reference, 0.5)
    reference_inverse_root = spd_power(reference, -0.5)
    middle_root = spd_power(reference_root @ matrix @ reference_root, 0.5)
    transport = reference_inverse_root @ middle_root @ reference_inverse_root
    return (transport - np.eye(reference.shape[0])) @ reference_root


def _transform_features(
    method: str,
    train_covariances: np.ndarray,
    eval_covariances: np.ndarray,
    train_psd: np.ndarray,
    eval_psd: np.ndarray,
    bands: list[int] | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if method not in METHODS:
        raise ValueError(f"Unknown feature method: {method}")
    selected_bands = list(range(train_covariances.shape[1])) if bands is None else bands
    if method == "psd":
        return (
            train_psd[:, selected_bands, :].reshape(len(train_psd), -1),
            eval_psd[:, selected_bands, :].reshape(len(eval_psd), -1),
            {"method": method, "bands": selected_bands},
        )

    train_blocks = []
    eval_blocks = []
    diagnostic_bands = []
    tolerance = float(config["airm_mean_tolerance"]) if config else 1e-7
    max_iterations = int(config["airm_mean_max_iterations"]) if config else 50
    for band in selected_bands:
        train_matrices = train_covariances[:, band]
        eval_matrices = eval_covariances[:, band]
        if method == "covariance":
            train_block = np.stack([vectorize_symmetric(m) for m in train_matrices])
            eval_block = np.stack([vectorize_symmetric(m) for m in eval_matrices])
            diagnostic_bands.append({"band": band})
        elif method == "airm":
            reference, iterations, residual, converged = riemannian_mean(
                train_matrices, tolerance, max_iterations
            )
            if not converged:
                raise RuntimeError(
                    f"AIRM reference did not converge for band index {band}: "
                    f"iterations={iterations}, residual={residual}"
                )
            inverse_root = spd_power(reference, -0.5)
            train_block = np.stack(
                [
                    vectorize_symmetric(spd_log(inverse_root @ m @ inverse_root))
                    for m in train_matrices
                ]
            )
            eval_block = np.stack(
                [
                    vectorize_symmetric(spd_log(inverse_root @ m @ inverse_root))
                    for m in eval_matrices
                ]
            )
            diagnostic_bands.append(
                {
                    "band": band,
                    "iterations": iterations,
                    "residual": residual,
                    "converged": converged,
                    "reference_min_eigenvalue": float(
                        np.linalg.eigvalsh(reference)[0]
                    ),
                }
            )
        elif method == "logeuclidean":
            train_logs = np.stack([spd_log(m) for m in train_matrices])
            eval_logs = np.stack([spd_log(m) for m in eval_matrices])
            reference_log = train_logs.mean(axis=0)
            train_block = np.stack(
                [vectorize_symmetric(m - reference_log) for m in train_logs]
            )
            eval_block = np.stack(
                [vectorize_symmetric(m - reference_log) for m in eval_logs]
            )
            diagnostic_bands.append(
                {
                    "band": band,
                    "reference_min_eigenvalue": float(
                        np.linalg.eigvalsh(np.mean(train_matrices, axis=0))[0]
                    ),
                }
            )
        else:
            reference = _symmetrize(train_matrices.mean(axis=0))
            train_block = np.stack(
                [bures_displacement(reference, m).reshape(-1) for m in train_matrices]
            )
            eval_block = np.stack(
                [bures_displacement(reference, m).reshape(-1) for m in eval_matrices]
            )
            diagnostic_bands.append(
                {
                    "band": band,
                    "reference_min_eigenvalue": float(
                        np.linalg.eigvalsh(reference)[0]
                    ),
                    "reference": "training arithmetic covariance mean",
                }
            )
        train_blocks.append(train_block)
        eval_blocks.append(eval_block)

    train_features = np.concatenate(train_blocks, axis=1)
    eval_features = np.concatenate(eval_blocks, axis=1)
    return train_features, eval_features, {
        "method": method,
        "bands": selected_bands,
        "references": diagnostic_bands,
    }


def _classifier(c_value: float, seed: int) -> Any:
    return make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(
            estimator=SVC(
                kernel="rbf",
                C=float(c_value),
                class_weight="balanced",
                random_state=seed,
            ),
            method="sigmoid",
            cv=5,
            ensemble=False,
        ),
    )


def _positive_probability(model: Any, features: np.ndarray) -> np.ndarray:
    classifier = model.named_steps["calibratedclassifiercv"]
    classes = list(classifier.classes_)
    if 1 not in classes:
        raise ValueError("PD positive label 1 is absent from the fitted classifier")
    return model.predict_proba(features)[:, classes.index(1)]


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, p_pd: np.ndarray) -> dict[str, float]:
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "pd_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "hc_recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "auroc_pd": float(roc_auc_score(y_true, p_pd)),
    }


def _select_c(
    covariances: np.ndarray,
    psd: np.ndarray,
    labels: np.ndarray,
    method: str,
    c_values: list[float],
    inner_splits: int,
    seed: int,
    config: dict[str, Any],
    bands: list[int] | None = None,
) -> tuple[float, dict[float, float], list[dict[str, Any]]]:
    splitter = StratifiedKFold(
        n_splits=inner_splits, shuffle=True, random_state=seed
    )
    transformed_folds = []
    reference_diagnostics = []
    for train_index, validation_index in splitter.split(np.zeros(len(labels)), labels):
        train_features, validation_features, diagnostic = _transform_features(
            method,
            covariances[train_index],
            covariances[validation_index],
            psd[train_index],
            psd[validation_index],
            bands=bands,
            config=config,
        )
        transformed_folds.append(
            (
                train_features,
                validation_features,
                labels[train_index],
                labels[validation_index],
            )
        )
        reference_diagnostics.append(diagnostic)

    scores = {}
    for c_value in c_values:
        fold_scores = []
        for fold_index, (x_train, x_validation, y_train, y_validation) in enumerate(
            transformed_folds
        ):
            model = _classifier(c_value, seed + fold_index)
            model.fit(x_train, y_train)
            fold_scores.append(
                balanced_accuracy_score(y_validation, model.predict(x_validation))
            )
        scores[float(c_value)] = float(np.mean(fold_scores))
    best_c = max(scores, key=lambda value: (scores[value], -value))
    return best_c, scores, reference_diagnostics


def _bootstrap_balanced_accuracy(
    labels: np.ndarray,
    predictions: np.ndarray,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    class_indices = [np.flatnonzero(labels == label) for label in (0, 1)]
    samples = np.empty(iterations, dtype=float)
    for index in range(iterations):
        draw = np.concatenate(
            [
                rng.choice(indices, size=len(indices), replace=True)
                for indices in class_indices
            ]
        )
        samples[index] = balanced_accuracy_score(labels[draw], predictions[draw])
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return float(lower), float(upper)


def run_nested_cv(
    covariances: np.ndarray,
    psd: np.ndarray,
    labels: np.ndarray,
    methods: tuple[str, ...],
    config: dict[str, Any],
    bands: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outer_splits = int(config["outer_splits"])
    outer_repeats = int(config["outer_repeats"])
    c_values = [float(value) for value in config["svm_c_values"]]
    cv = RepeatedStratifiedKFold(
        n_splits=outer_splits,
        n_repeats=outer_repeats,
        random_state=int(config["split_seed"]),
    )
    result_rows = []
    prediction_rows = []
    split_indices = list(cv.split(np.zeros(len(labels)), labels))
    band_names = tuple(config["bands_hz"])
    selected_band_names = [
        band_names[index] for index in (bands or range(covariances.shape[1]))
    ]

    for method in methods:
        for split_number, (train_index, validation_index) in enumerate(split_indices):
            seed = int(config["split_seed"]) + split_number
            best_c, inner_scores, inner_diagnostics = _select_c(
                covariances[train_index],
                psd[train_index],
                labels[train_index],
                method,
                c_values,
                int(config["inner_splits"]),
                seed,
                config,
                bands,
            )
            train_features, validation_features, outer_diagnostic = _transform_features(
                method,
                covariances[train_index],
                covariances[validation_index],
                psd[train_index],
                psd[validation_index],
                bands=bands,
                config=config,
            )
            model = _classifier(best_c, seed)
            model.fit(train_features, labels[train_index])
            predictions = model.predict(validation_features)
            probabilities = _positive_probability(model, validation_features)
            metrics = _metrics(labels[validation_index], predictions, probabilities)
            repeat = split_number // outer_splits
            fold = split_number % outer_splits
            result_rows.append(
                {
                    "method": method,
                    "bands": ",".join(selected_band_names),
                    "repeat": repeat,
                    "fold": fold,
                    "n_train_subjects": len(train_index),
                    "n_validation_subjects": len(validation_index),
                    "selected_c": best_c,
                    "inner_balanced_accuracy_by_c": json.dumps(inner_scores, sort_keys=True),
                    "reference_diagnostics": json.dumps(
                        {
                            "inner": inner_diagnostics,
                            "outer": outer_diagnostic,
                        },
                        sort_keys=True,
                    ),
                    "feature_count": int(train_features.shape[1]),
                    **metrics,
                }
            )
            for local_index, subject_index in enumerate(validation_index):
                prediction_rows.append(
                    {
                        "method": method,
                        "repeat": repeat,
                        "fold": fold,
                        "subject_index": int(subject_index),
                        "true_label": int(labels[subject_index]),
                        "predicted_label": int(predictions[local_index]),
                        "pd_probability": float(probabilities[local_index]),
                    }
                )
    return pd.DataFrame(result_rows), pd.DataFrame(prediction_rows)


def evaluate_holdout(
    covariances: np.ndarray,
    psd: np.ndarray,
    labels: np.ndarray,
    manifest: pd.DataFrame,
    participants: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_order = participants["participant_id"].astype(str).tolist()
    id_to_index = {subject: index for index, subject in enumerate(feature_order)}
    development_ids = manifest.loc[
        manifest["partition"] == "development", "participant_id"
    ].tolist()
    test_ids = manifest.loc[manifest["partition"] == "test", "participant_id"].tolist()
    development_index = np.asarray([id_to_index[subject] for subject in development_ids])
    test_index = np.asarray([id_to_index[subject] for subject in test_ids])
    y_development = labels[development_index]
    y_test = labels[test_index]
    c_values = [float(value) for value in config["svm_c_values"]]
    result_rows = []
    prediction_rows = []

    for method in tuple(config["methods"]):
        best_c, inner_scores, inner_diagnostics = _select_c(
            covariances[development_index],
            psd[development_index],
            y_development,
            method,
            c_values,
            int(config["inner_splits"]),
            int(config["split_seed"]) + 991,
            config,
        )
        train_features, test_features, final_diagnostic = _transform_features(
            method,
            covariances[development_index],
            covariances[test_index],
            psd[development_index],
            psd[test_index],
            config=config,
        )
        model = _classifier(best_c, int(config["split_seed"]))
        model.fit(train_features, y_development)
        predictions = model.predict(test_features)
        probabilities = _positive_probability(model, test_features)
        metrics = _metrics(y_test, predictions, probabilities)
        lower, upper = _bootstrap_balanced_accuracy(
            y_test,
            predictions,
            int(config["test_bootstrap_iterations"]),
            int(config["split_seed"]),
        )
        result_rows.append(
            {
                "method": method,
                "n_development_subjects": len(development_index),
                "n_test_subjects": len(test_index),
                "selected_c": best_c,
                "inner_balanced_accuracy_by_c": json.dumps(inner_scores, sort_keys=True),
                "reference_diagnostics": json.dumps(
                    {"inner": inner_diagnostics, "final": final_diagnostic},
                    sort_keys=True,
                ),
                "balanced_accuracy_ci_lower": lower,
                "balanced_accuracy_ci_upper": upper,
                **metrics,
            }
        )
        for local_index, subject_index in enumerate(test_index):
            subject = feature_order[subject_index]
            participant = participants.loc[
                participants["participant_id"] == subject
            ].iloc[0]
            prediction_rows.append(
                {
                    "method": method,
                    "participant_id": subject,
                    "group": participant["group"],
                    "true_label": int(labels[subject_index]),
                    "predicted_label": int(predictions[local_index]),
                    "pd_probability": float(probabilities[local_index]),
                    "age": participant.get("age"),
                    "sex": participant.get("sex"),
                    "updrs_part_iii": participant.get("updrs_part_iii"),
                    "updrs_total": participant.get("updrs_total"),
                    "moca": participant.get("moca"),
                    "disease_duration": participant.get("disease_duration"),
                    "ledd": participant.get("ledd"),
                    "selected_c": best_c,
                }
            )
    return pd.DataFrame(result_rows), pd.DataFrame(prediction_rows)


def save_confusion_figure(
    predictions: pd.DataFrame,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    methods = list(METHODS)
    figure, axes = plt.subplots(1, len(methods), figsize=(4 * len(methods), 4))
    for axis, method in zip(axes, methods):
        rows = predictions.loc[predictions["method"] == method]
        matrix = confusion_matrix(
            rows["true_label"], rows["predicted_label"], labels=[0, 1]
        )
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["HC", "PD"],
        )
        display.plot(ax=axis, colorbar=False, cmap="Blues", values_format="d")
        axis.set_title(method)
    figure.suptitle("ds007526 rest-only fixed test split")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_metadata(
    project_root: Path,
    dataset_root: Path,
    config_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    repository_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    repository_changes = subprocess.run(
        ["git", "status", "--short"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    dataset_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=dataset_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    packages = (
        "numpy",
        "scipy",
        "scikit-learn",
        "pandas",
        "mne",
        "pyriemann",
        "matplotlib",
    )
    return {
        "dataset_id": config["dataset"]["id"],
        "dataset_snapshot": config["dataset"]["snapshot"],
        "dataset_doi": config["dataset"]["doi"],
        "dataset_git_commit": dataset_commit,
        "repository_commit": repository_commit,
        "repository_changes": repository_changes,
        "config_path": str(config_path.resolve()),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "runtime_versions": {
            package: importlib.metadata.version(package) for package in packages
        },
        "preprocessing": config["preprocessing"],
        "evaluation": config["evaluation"],
    }

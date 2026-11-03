"""Shared epoch-preserving covariance evaluation for the AD/FTD/HC and PD/HC tasks."""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import json
from pathlib import Path
import time
from typing import Any, Sequence

import mne
import numpy as np
import pandas as pd
try:
    from pyriemann.geometry.mean import mean_riemann
except ImportError:
    from pyriemann.utils.mean import mean_riemann
from scipy import signal
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.phase5_parkinson import spd_power
from src.phase6_threshold_calibration import select_threshold


AGGREGATIONS = (
    "early_covariance",
    "epoch_mean",
    "epoch_mean_std",
    "epoch_prediction",
)


@dataclass
class EpochTaskData:
    participant_ids: np.ndarray
    labels: np.ndarray
    covariances: list[np.ndarray]
    diagnostics: pd.DataFrame
    band_names: tuple[str, ...]
    channel_names: tuple[str, ...]


def _channel_indices(
    raw_channel_names: Sequence[str],
    canonical_channels: Sequence[str],
    source_mapping: dict[str, str],
) -> list[int]:
    if len(set(raw_channel_names)) != len(raw_channel_names):
        raise ValueError("Recording contains duplicate channel names")
    indices = []
    for canonical in canonical_channels:
        source = source_mapping.get(canonical, canonical)
        if source not in raw_channel_names:
            raise ValueError(
                f"Canonical channel {canonical!r} maps to missing source {source!r}"
            )
        indices.append(raw_channel_names.index(source))
    if len(set(indices)) != len(indices):
        raise ValueError("Canonical channel mapping selects a source channel more than once")
    return indices


def _usable_interval(
    events_path: Path | None, duration_seconds: float, settling_seconds: float
) -> tuple[float, float]:
    start = 0.0
    stop = duration_seconds
    if events_path is not None and events_path.is_file():
        events = pd.read_csv(events_path, sep="\t")
        if not {"onset", "duration", "trial_type"}.issubset(events.columns):
            raise ValueError(f"Event sidecar has an invalid schema: {events_path}")
        boundaries = events.loc[events["trial_type"] == "boundary"]
        if not boundaries.empty:
            start = float((boundaries["onset"] + boundaries["duration"]).max())
        breaks = events.loc[
            (events["trial_type"] == "break cnt") & (events["onset"] > start),
            "onset",
        ]
        if not breaks.empty:
            stop = min(stop, float(breaks.min()))
    start += settling_seconds
    if not np.isfinite([start, stop]).all() or stop <= start:
        raise ValueError(f"Invalid usable recording interval: start={start}, stop={stop}")
    return start, stop


def _epoch_covariances(
    raw_data: np.ndarray,
    sfreq: float,
    start_seconds: float,
    stop_seconds: float,
    config: dict[str, Any],
) -> tuple[np.ndarray, int]:
    epoch_seconds = float(config["epoch_duration_seconds"])
    samples_per_epoch = int(round(sfreq * epoch_seconds))
    start_sample = int(np.ceil(start_seconds * sfreq - 1e-10))
    stop_sample = int(np.floor(stop_seconds * sfreq + 1e-10))
    available_samples = max(0, stop_sample - start_sample)
    n_epochs = available_samples // samples_per_epoch
    if n_epochs == 0:
        raise ValueError("Recording contains no complete epochs after the common crop")
    end_sample = start_sample + n_epochs * samples_per_epoch
    band_names = tuple(config["bands_hz"])
    band_covariances = []
    for band_name in band_names:
        low, high = map(float, config["bands_hz"][band_name])
        sos = signal.butter(4, (low, high), btype="bandpass", fs=sfreq, output="sos")
        filtered = signal.sosfiltfilt(sos, raw_data, axis=-1)
        cropped = filtered[:, start_sample:end_sample]
        epochs = cropped.reshape(raw_data.shape[0], n_epochs, samples_per_epoch)
        epochs = epochs.transpose(1, 0, 2)
        epoch_covariances = []
        for epoch in epochs:
            covariance = LedoitWolf().fit(epoch.T).covariance_
            covariance = (covariance + covariance.T) * 0.5
            eigenvalues = np.linalg.eigvalsh(covariance)
            if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= 0:
                raise ValueError(f"Non-SPD {band_name} epoch covariance")
            epoch_covariances.append(covariance)
        band_covariances.append(np.stack(epoch_covariances))
    return np.stack(band_covariances, axis=1), available_samples - n_epochs * samples_per_epoch


def preprocess_subject(
    eeg_path: Path,
    events_path: Path | None,
    source_mapping: dict[str, str],
    preprocessing: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
    canonical_channels = tuple(preprocessing["channel_mapping"]["canonical"])
    picks = _channel_indices(raw.ch_names, canonical_channels, source_mapping)
    input_sfreq = float(raw.info["sfreq"])
    target_sfreq = float(preprocessing["sampling_rate_hz"])
    if input_sfreq < 2 * max(float(band[1]) for band in preprocessing["bands_hz"].values()):
        raise ValueError(f"Input sampling rate is too low for configured bands: {input_sfreq}")
    raw.pick(picks)
    if input_sfreq != target_sfreq:
        raw.resample(target_sfreq, npad="auto", verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    if not np.isclose(sfreq, target_sfreq):
        raise ValueError(f"Sampling-rate harmonization failed: got {sfreq} Hz")
    data = raw.get_data()
    if not np.isfinite(data).all():
        raise ValueError(f"Raw EEG contains non-finite values: {eeg_path}")
    low, high = map(float, preprocessing["filter_hz"])
    broadband_sos = signal.butter(
        4, (low, high), btype="bandpass", fs=sfreq, output="sos"
    )
    broadband = signal.sosfiltfilt(broadband_sos, data, axis=-1)
    duration = raw.n_times / sfreq
    start, stop = _usable_interval(
        events_path, duration, float(preprocessing["settling_seconds"])
    )
    covariances, tail_samples = _epoch_covariances(
        data, sfreq, start, stop, preprocessing
    )
    epochs_count = covariances.shape[0]
    eigenvalues = np.linalg.eigvalsh(covariances)
    diagnostics = {
        "participant_id": eeg_path.name.split("_task-")[0],
        "input_sfreq_hz": input_sfreq,
        "harmonized_sfreq_hz": sfreq,
        "signal_units": "V (MNE SI units)",
        "channel_count": len(canonical_channels),
        "canonical_channel_order": "|".join(canonical_channels),
        "channel_source_order": "|".join(
            source_mapping.get(name, name) for name in canonical_channels
        ),
        "epoch_start_seconds": start,
        "epoch_stop_seconds": stop,
        "n_epochs_retained": epochs_count,
        "n_epochs_rejected": 0,
        "tail_dropped_samples": tail_samples,
        "recording_duration_seconds": duration,
        "max_epoch_covariance_condition": float(
            np.max(eigenvalues[..., -1] / eigenvalues[..., 0])
        ),
        "min_epoch_covariance_eigenvalue": float(np.min(eigenvalues[..., 0])),
        "median_broadband_channel_std_v": float(np.median(np.std(broadband, axis=1))),
    }
    return covariances, diagnostics


def prepare_task_data(
    dataset: str,
    raw_root: Path,
    participants: pd.DataFrame,
    preprocessing: dict[str, Any],
    task_config: dict[str, Any],
    participant_ids: Sequence[str] | None = None,
) -> EpochTaskData:
    selected = participants.copy()
    selected["participant_id"] = selected["participant_id"].astype(str)
    if participant_ids is not None:
        requested = set(map(str, participant_ids))
        selected = selected[selected["participant_id"].isin(requested)]
        if set(selected["participant_id"]) != requested:
            missing = sorted(requested.difference(selected["participant_id"]))
            raise ValueError(f"Participant metadata is missing requested IDs: {missing[:5]}")
        selected = selected.set_index("participant_id").loc[list(map(str, participant_ids))].reset_index()
    task_name = str(task_config["task"])
    source_mapping = {
        str(key): str(value)
        for key, value in preprocessing["channel_mapping"][dataset].items()
    }
    covariances: list[np.ndarray] = []
    diagnostics: list[dict[str, Any]] = []
    ids = []
    labels = []
    for row in selected.itertuples(index=False):
        subject = str(row.participant_id)
        eeg_path = raw_root / subject / "eeg" / f"{subject}_task-{task_name}_eeg.set"
        events_path = raw_root / subject / "eeg" / f"{subject}_task-{task_name}_events.tsv"
        if not eeg_path.is_file():
            raise FileNotFoundError(f"Required EEG recording is missing: {eeg_path}")
        subject_covariances, subject_diagnostics = preprocess_subject(
            eeg_path,
            events_path if events_path.is_file() else None,
            source_mapping,
            preprocessing,
        )
        subject_diagnostics["participant_id"] = subject
        covariances.append(subject_covariances)
        diagnostics.append(subject_diagnostics)
        ids.append(subject)
        labels.append(int(task_config["label_map"][str(getattr(row, task_config["label_column"]))]))
    if not covariances or len(set(labels)) != len(task_config["label_map"]):
        raise ValueError(f"{dataset} input does not contain every configured class")
    return EpochTaskData(
        participant_ids=np.asarray(ids, dtype=str),
        labels=np.asarray(labels, dtype=int),
        covariances=covariances,
        diagnostics=pd.DataFrame(diagnostics),
        band_names=tuple(preprocessing["bands_hz"]),
        channel_names=tuple(preprocessing["channel_mapping"]["canonical"]),
    )


def save_epoch_archive(data: EpochTaskData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, columns = np.triu_indices(len(data.channel_names))
    packed = np.concatenate(
        [subject[:, :, rows, columns] for subject in data.covariances], axis=0
    ).astype(np.float32)
    offsets = np.concatenate(
        ([0], np.cumsum([len(subject) for subject in data.covariances]))
    ).astype(np.int64)
    np.savez_compressed(
        path,
        packed_covariances=packed,
        offsets=offsets,
        participant_ids=data.participant_ids,
        labels=data.labels,
        band_names=np.asarray(data.band_names),
        channel_names=np.asarray(data.channel_names),
        diagnostics_json=np.asarray(data.diagnostics.to_json(orient="records")),
    )


def load_epoch_archive(path: Path) -> EpochTaskData:
    with np.load(path, allow_pickle=False) as archive:
        packed = archive["packed_covariances"].astype(np.float64)
        offsets = archive["offsets"]
        participant_ids = archive["participant_ids"].astype(str)
        labels = archive["labels"].astype(int)
        band_names = tuple(archive["band_names"].astype(str))
        channel_names = tuple(archive["channel_names"].astype(str))
        diagnostics = pd.read_json(
            StringIO(str(archive["diagnostics_json"].item())), orient="records"
        )
    channel_count = len(channel_names)
    rows, columns = np.triu_indices(channel_count)
    matrices = np.zeros((len(packed), len(band_names), channel_count, channel_count))
    matrices[:, :, rows, columns] = packed
    matrices[:, :, columns, rows] = packed
    covariances = [
        matrices[offsets[index] : offsets[index + 1]]
        for index in range(len(participant_ids))
    ]
    return EpochTaskData(
        participant_ids, labels, covariances, diagnostics, band_names, channel_names
    )


def _batch_log(matrices: np.ndarray) -> np.ndarray:
    matrices = (matrices + np.swapaxes(matrices, -1, -2)) * 0.5
    values, vectors = np.linalg.eigh(matrices)
    if np.any(values[..., -1] <= 0):
        raise ValueError("Expected positive-definite covariance matrices")
    floor = np.maximum(values[..., -1:] * 1e-12, np.finfo(float).tiny)
    log_values = np.log(np.maximum(values, floor))
    result = (vectors * log_values[..., None, :]) @ np.swapaxes(vectors, -1, -2)
    return (result + np.swapaxes(result, -1, -2)) * 0.5


def _fit_geometry_reference(
    subject_covariances: Sequence[np.ndarray],
    geometry: str,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    if not subject_covariances:
        raise ValueError("Cannot fit a geometry reference without training subjects")
    subject_means = np.stack([cov.mean(axis=0) for cov in subject_covariances])
    n_bands = subject_means.shape[1]
    references = []
    diagnostics = []
    for band in range(n_bands):
        training_matrices = subject_means[:, band]
        eigenvalues = np.linalg.eigvalsh(training_matrices)
        if np.any(eigenvalues[..., 0] <= 0):
            raise ValueError("Training subject covariance is not positive definite")
        condition = eigenvalues[..., -1] / eigenvalues[..., 0]
        if geometry == "airm":
            reference = mean_riemann(
                training_matrices,
                tol=float(config.get("airm_tolerance", 1e-7)),
                maxiter=int(config.get("airm_max_iterations", 50)),
            )
            inverse_root = spd_power(reference, -0.5)
            whitened = np.einsum(
                "ij,njk,kl->nil",
                inverse_root,
                training_matrices,
                inverse_root,
                optimize=True,
            )
            residual = float(np.linalg.norm(_batch_log(whitened).mean(axis=0), ord="fro"))
            reference_min_eigenvalue = float(np.linalg.eigvalsh(reference)[0])
            reference_kind = "affine_invariant_frechet_mean"
        elif geometry == "logeuclidean":
            reference = _batch_log(training_matrices).mean(axis=0)
            residual = None
            reference_min_eigenvalue = float(np.linalg.eigvalsh(training_matrices.mean(axis=0))[0])
            reference_kind = "mean_matrix_log_of_subject_pooled_covariances"
        else:
            raise ValueError(f"Unknown covariance geometry: {geometry}")
        references.append(reference)
        diagnostics.append(
            {
                "band_index": band,
                "reference_kind": reference_kind,
                "n_reference_subjects": len(subject_covariances),
                "max_training_condition_number": float(np.max(condition)),
                "min_training_eigenvalue": float(np.min(eigenvalues[..., 0])),
                "reference_min_eigenvalue": reference_min_eigenvalue,
                "airm_tangent_residual": residual,
                "airm_converged": bool(
                    geometry != "airm"
                    or residual <= float(config.get("airm_tolerance", 1e-7)) * 10
                ),
            }
        )
    return np.stack(references), {"geometry": geometry, "bands": diagnostics}


def _transform_epochs(
    covariances: np.ndarray, geometry: str, references: np.ndarray
) -> np.ndarray:
    n_epochs, n_bands, n_channels, _ = covariances.shape
    rows, columns = np.triu_indices(n_channels)
    blocks = []
    for band in range(n_bands):
        matrices = covariances[:, band]
        if geometry == "airm":
            inverse_root = spd_power(references[band], -0.5)
            whitened = np.einsum(
                "ij,njk,kl->nil",
                inverse_root,
                matrices,
                inverse_root,
                optimize=True,
            )
            mapped = _batch_log(whitened)
        elif geometry == "logeuclidean":
            mapped = _batch_log(matrices) - references[band]
        else:
            raise ValueError(f"Unknown covariance geometry: {geometry}")
        vectors = mapped[:, rows, columns].copy()
        vectors[:, rows != columns] *= np.sqrt(2.0)
        blocks.append(vectors)
    features = np.concatenate(blocks, axis=1)
    if features.shape != (n_epochs, n_bands * len(rows)):
        raise RuntimeError("Unexpected epoch feature dimension")
    return features


def _aggregate_subject_features(
    covariances: np.ndarray,
    geometry: str,
    aggregation: str,
    references: np.ndarray,
) -> np.ndarray:
    if aggregation == "early_covariance":
        return _transform_epochs(covariances.mean(axis=0, keepdims=True), geometry, references)[0]
    epoch_features = _transform_epochs(covariances, geometry, references)
    if aggregation == "epoch_mean":
        return epoch_features.mean(axis=0)
    if aggregation == "epoch_mean_std":
        return np.concatenate(
            [epoch_features.mean(axis=0), epoch_features.std(axis=0, ddof=0)]
        )
    if aggregation == "epoch_prediction":
        return epoch_features
    raise ValueError(f"Unknown epoch aggregation: {aggregation}")


def _features_for_subjects(
    data: EpochTaskData,
    indices: np.ndarray,
    geometry: str,
    aggregation: str,
    references: np.ndarray,
) -> list[np.ndarray]:
    return [
        _aggregate_subject_features(
            data.covariances[index], geometry, aggregation, references
        )
        for index in indices
    ]


def _epoch_training_weights(labels: np.ndarray, lengths: Sequence[int]) -> np.ndarray:
    classes, subject_counts = np.unique(labels, return_counts=True)
    class_subject_counts = dict(zip(classes.tolist(), subject_counts.tolist()))
    pieces = [
        np.full(
            int(length),
            1.0 / (len(classes) * class_subject_counts[int(label)] * int(length)),
        )
        for label, length in zip(labels, lengths)
    ]
    weights = np.concatenate(pieces)
    if not np.isclose(weights.sum(), 1.0):
        raise RuntimeError("Epoch sample weights do not sum to one")
    return weights


def _fit_classifier(
    features: Sequence[np.ndarray],
    labels: np.ndarray,
    aggregation: str,
    c_value: float,
    seed: int,
) -> tuple[StandardScaler, LogisticRegression]:
    model = LogisticRegression(
        C=c_value,
        class_weight=None if aggregation == "epoch_prediction" else "balanced",
        max_iter=3000,
        random_state=seed,
        solver="lbfgs",
    )
    if aggregation == "epoch_prediction":
        lengths = [len(matrix) for matrix in features]
        training_x = np.concatenate(features)
        training_y = np.concatenate(
            [np.full(length, label, dtype=int) for label, length in zip(labels, lengths)]
        )
        weights = _epoch_training_weights(labels, lengths)
        scaler = StandardScaler()
        scaler.fit(training_x, sample_weight=weights)
        model.fit(scaler.transform(training_x), training_y, sample_weight=weights)
    else:
        training_x = np.stack(features)
        scaler = StandardScaler()
        scaler.fit(training_x)
        model.fit(scaler.transform(training_x), labels)
    return scaler, model


def _predict_subject_probabilities(
    scaler: StandardScaler,
    model: LogisticRegression,
    features: Sequence[np.ndarray],
    aggregation: str,
) -> np.ndarray:
    class_count = len(model.classes_)
    probabilities = []
    for subject_features in features:
        transformed = scaler.transform(np.atleast_2d(subject_features))
        subject_probabilities = model.predict_proba(transformed)
        if aggregation == "epoch_prediction":
            subject_probabilities = subject_probabilities.mean(axis=0, keepdims=True)
        if subject_probabilities.shape != (1, class_count):
            raise RuntimeError("Subject prediction did not aggregate to one probability vector")
        probabilities.append(subject_probabilities[0])
    return np.stack(probabilities)


def _calibrator_inputs(probabilities: np.ndarray) -> np.ndarray:
    return np.log(np.clip(probabilities, 1e-7, 1.0))


def _fit_calibrator(
    probabilities: np.ndarray, labels: np.ndarray, seed: int
) -> LogisticRegression:
    calibrator = LogisticRegression(
        C=1.0, max_iter=1000, random_state=seed, solver="lbfgs"
    )
    calibrator.fit(_calibrator_inputs(probabilities), labels)
    return calibrator


def _calibrate(
    calibrator: LogisticRegression, probabilities: np.ndarray
) -> np.ndarray:
    calibrated = calibrator.predict_proba(_calibrator_inputs(probabilities))
    if not np.isfinite(calibrated).all():
        raise FloatingPointError("Probability calibration produced non-finite values")
    return calibrated


def _metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    class_order: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": json.dumps(
            confusion_matrix(labels, predictions, labels=class_order).tolist()
        ),
    }
    for label in class_order:
        mask = labels == label
        result[f"recall_class_{int(label)}"] = float(np.mean(predictions[mask] == label))
    if len(class_order) == 2:
        positive_index = int(np.flatnonzero(class_order == 1)[0])
        result["brier_score"] = float(
            brier_score_loss(labels, probabilities[:, positive_index])
        )
        result["auroc"] = float(roc_auc_score(labels, probabilities[:, positive_index]))
        result["auprc"] = float(
            average_precision_score(labels, probabilities[:, positive_index])
        )
        result["multiclass_auroc_macro_ovr"] = float("nan")
    else:
        one_hot = np.column_stack([labels == label for label in class_order]).astype(float)
        result["brier_score"] = float(
            np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
        )
        result["auroc"] = float("nan")
        result["auprc"] = float("nan")
        result["multiclass_auroc_macro_ovr"] = float(
            roc_auc_score(labels, probabilities, labels=class_order, multi_class="ovr", average="macro")
        )
    return result


def _fit_fold_representation(
    data: EpochTaskData,
    train_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    geometry: str,
    aggregation: str,
    config: dict[str, Any],
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    references, diagnostics = _fit_geometry_reference(
        [data.covariances[index] for index in train_indices], geometry, config
    )
    train_features = _features_for_subjects(
        data, train_indices, geometry, aggregation, references
    )
    evaluation_features = _features_for_subjects(
        data, evaluation_indices, geometry, aggregation, references
    )
    return train_features, evaluation_features, diagnostics


def run_task_cv(
    data: EpochTaskData,
    task: str,
    evaluation: dict[str, Any],
    geometry_config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outer = RepeatedStratifiedKFold(
        n_splits=int(evaluation["outer_splits"]),
        n_repeats=int(evaluation["outer_repeats"]),
        random_state=int(evaluation["split_seed"]),
    )
    splits = list(outer.split(np.zeros(len(data.labels)), data.labels))
    classes = np.unique(data.labels)
    c_values = [float(value) for value in evaluation["c_values"]]
    result_rows = []
    prediction_rows = []
    epoch_counts = np.asarray([len(subject) for subject in data.covariances])

    for geometry in evaluation["geometry"]:
        for aggregation in evaluation["aggregation"]:
            for split_number, (train_indices, test_indices) in enumerate(splits):
                fold_start = time.perf_counter()
                seed = int(evaluation["split_seed"]) + split_number
                inner = StratifiedKFold(
                    n_splits=int(evaluation["inner_splits"]),
                    shuffle=True,
                    random_state=seed,
                )
                inner_splits = list(
                    inner.split(np.zeros(len(train_indices)), data.labels[train_indices])
                )
                inner_data = []
                reference_diagnostics = []
                for inner_train_local, inner_valid_local in inner_splits:
                    inner_train = train_indices[inner_train_local]
                    inner_valid = train_indices[inner_valid_local]
                    x_inner_train, x_inner_valid, diagnostics = _fit_fold_representation(
                        data,
                        inner_train,
                        inner_valid,
                        geometry,
                        aggregation,
                        geometry_config,
                    )
                    inner_data.append(
                        (
                            inner_train_local,
                            inner_valid_local,
                            x_inner_train,
                            x_inner_valid,
                        )
                    )
                    reference_diagnostics.append(diagnostics)

                c_scores: dict[float, float] = {}
                for c_value in c_values:
                    scores = []
                    for fold_index, (
                        inner_train_local,
                        inner_valid_local,
                        x_inner_train,
                        x_inner_valid,
                    ) in enumerate(inner_data):
                        scaler, model = _fit_classifier(
                            x_inner_train,
                            data.labels[train_indices[inner_train_local]],
                            aggregation,
                            c_value,
                            seed + fold_index,
                        )
                        probabilities = _predict_subject_probabilities(
                            scaler, model, x_inner_valid, aggregation
                        )
                        predicted = model.classes_[np.argmax(probabilities, axis=1)]
                        scores.append(
                            balanced_accuracy_score(
                                data.labels[train_indices[inner_valid_local]], predicted
                            )
                        )
                    c_scores[c_value] = float(np.mean(scores))
                selected_c = max(c_scores, key=lambda value: (c_scores[value], -value))

                oof_probabilities = np.empty((len(train_indices), len(classes)), dtype=float)
                for fold_index, (
                    inner_train_local,
                    inner_valid_local,
                    x_inner_train,
                    x_inner_valid,
                ) in enumerate(inner_data):
                    scaler, model = _fit_classifier(
                        x_inner_train,
                        data.labels[train_indices[inner_train_local]],
                        aggregation,
                        selected_c,
                        seed + 100 + fold_index,
                    )
                    fold_probabilities = _predict_subject_probabilities(
                        scaler, model, x_inner_valid, aggregation
                    )
                    oof_probabilities[inner_valid_local] = fold_probabilities
                calibrator = _fit_calibrator(
                    oof_probabilities, data.labels[train_indices], seed + 200
                )
                calibrated_oof = _calibrate(calibrator, oof_probabilities)
                threshold = 0.5
                if len(classes) == 2:
                    threshold, inner_threshold_ba = select_threshold(
                        data.labels[train_indices], calibrated_oof[:, 1]
                    )
                else:
                    inner_threshold_ba = float("nan")

                x_train, x_test, outer_diagnostics = _fit_fold_representation(
                    data,
                    train_indices,
                    test_indices,
                    geometry,
                    aggregation,
                    geometry_config,
                )
                scaler, model = _fit_classifier(
                    x_train,
                    data.labels[train_indices],
                    aggregation,
                    selected_c,
                    seed + 300,
                )
                prediction_start = time.perf_counter()
                raw_probabilities = _predict_subject_probabilities(
                    scaler, model, x_test, aggregation
                )
                calibrated_probabilities = _calibrate(calibrator, raw_probabilities)
                inference_seconds = time.perf_counter() - prediction_start
                predicted_labels = classes[np.argmax(calibrated_probabilities, axis=1)]
                policy = "argmax"
                if len(classes) == 2:
                    predicted_labels = (
                        calibrated_probabilities[:, 1] >= threshold
                    ).astype(int)
                    policy = "inner_oof_balanced_accuracy_threshold"
                fold = split_number % int(evaluation["outer_splits"])
                repeat = split_number // int(evaluation["outer_splits"])
                fold_diagnostics = {
                    "inner_reference_diagnostics": reference_diagnostics,
                    "outer_reference_diagnostics": outer_diagnostics,
                }
                train_variability_norms = []
                if aggregation == "epoch_mean_std":
                    train_variability_norms = [
                        float(np.linalg.norm(feature[len(feature) // 2 :]))
                        for feature in x_train
                    ]
                variability_epoch_spearman = float("nan")
                if (
                    len(train_variability_norms) > 2
                    and np.ptp(train_variability_norms) > 0
                    and np.ptp(epoch_counts[train_indices]) > 0
                ):
                    variability_epoch_spearman = float(
                        spearmanr(
                            train_variability_norms, epoch_counts[train_indices]
                        ).statistic
                    )
                common = {
                    "task": task,
                    "geometry": geometry,
                    "aggregation": aggregation,
                    "classifier": str(evaluation["classifier"]),
                    "decision_policy": policy,
                    "repeat": repeat,
                    "fold": fold,
                    "selected_c": selected_c,
                    "inner_balanced_accuracy_by_c": json.dumps(c_scores, sort_keys=True),
                    "inner_selected_threshold": threshold,
                    "inner_threshold_balanced_accuracy": inner_threshold_ba,
                    "feature_dimension": int(
                        sum(np.asarray(feature).shape[-1] for feature in x_train)
                        / len(x_train)
                        if aggregation == "epoch_prediction"
                        else len(x_train[0])
                    ),
                    "n_train_subjects": len(train_indices),
                    "n_test_subjects": len(test_indices),
                    "n_train_epochs": int(epoch_counts[train_indices].sum()),
                    "n_test_epochs": int(epoch_counts[test_indices].sum()),
                    "max_train_epochs_per_subject": int(epoch_counts[train_indices].max()),
                    "max_train_covariance_condition": float(
                        data.diagnostics.set_index("participant_id")
                        .loc[data.participant_ids[train_indices], "max_epoch_covariance_condition"]
                        .max()
                    ),
                    "variability_epoch_count_spearman_train": variability_epoch_spearman,
                    "reference_diagnostics": json.dumps(fold_diagnostics, sort_keys=True),
                    "fit_runtime_seconds": float(time.perf_counter() - fold_start),
                    "inference_runtime_seconds": float(inference_seconds),
                }
                metric_values = _metrics(
                    data.labels[test_indices],
                    predicted_labels,
                    calibrated_probabilities,
                    classes,
                )
                result_rows.append({**common, **metric_values})
                for local_index, subject_index in enumerate(test_indices):
                    prediction_rows.append(
                        {
                            **common,
                            "participant_id": str(data.participant_ids[subject_index]),
                            "true_label": int(data.labels[subject_index]),
                            "predicted_label": int(predicted_labels[local_index]),
                            "raw_probabilities": json.dumps(
                                raw_probabilities[local_index].tolist()
                            ),
                            "probabilities": json.dumps(
                                calibrated_probabilities[local_index].tolist()
                            ),
                        }
                    )
    return pd.DataFrame(result_rows), pd.DataFrame(prediction_rows)


def save_comparison_figures(
    results: pd.DataFrame, output_directory: Path
) -> None:
    import matplotlib.pyplot as plt

    output_directory.mkdir(parents=True, exist_ok=True)
    summary = (
        results.groupby(["task", "geometry", "aggregation"])
        .balanced_accuracy.agg(["mean", "std"])
        .reset_index()
    )
    tasks = list(summary["task"].drop_duplicates())
    figure, axes = plt.subplots(1, len(tasks), figsize=(8 * len(tasks), 5), squeeze=False)
    for axis, task in zip(axes[0], tasks):
        rows = summary[summary["task"] == task]
        labels = [f"{row.geometry}\n{row.aggregation}" for row in rows.itertuples()]
        axis.bar(
            np.arange(len(rows)),
            rows["mean"],
            yerr=rows["std"],
            capsize=3,
        )
        axis.set_xticks(np.arange(len(rows)), labels, rotation=35, ha="right")
        axis.set_ylim(0, 1)
        axis.set_title(task)
        axis.set_ylabel("Balanced accuracy (mean ± outer-fold SD)")
    figure.tight_layout()
    figure.savefig(output_directory / "E2_aggregation_comparison.png", dpi=180)
    plt.close(figure)

    recall_columns = sorted(
        column for column in results.columns if column.startswith("recall_class_")
    )
    recall_summary = (
        results.groupby(["task", "geometry", "aggregation"])[recall_columns]
        .mean()
        .reset_index()
    )
    figure, axes = plt.subplots(
        len(tasks), 1, figsize=(10, 4.5 * len(tasks)), squeeze=False
    )
    for axis, task in zip(axes[:, 0], tasks):
        rows = recall_summary[recall_summary["task"] == task]
        task_recall_columns = [
            column for column in recall_columns if rows[column].notna().any()
        ]
        positions = np.arange(len(rows))
        width = 0.8 / len(task_recall_columns)
        for index, column in enumerate(task_recall_columns):
            axis.bar(
                positions - 0.4 + width * (index + 0.5),
                rows[column],
                width,
                label=column.replace("recall_class_", "class "),
            )
        axis.set_xticks(
            positions,
            [f"{row.geometry}\n{row.aggregation}" for row in rows.itertuples()],
            rotation=35,
            ha="right",
        )
        axis.set_ylim(0, 1)
        axis.set_title(task)
        axis.set_ylabel("Mean outer-fold recall")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_directory / "E2_classwise_recall.png", dpi=180)
    plt.close(figure)

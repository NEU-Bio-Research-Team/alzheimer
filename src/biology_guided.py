"""Regional spectral and debiased-wPLI feature pipeline for both EEG tasks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement, combinations
import json
from pathlib import Path
import time
from typing import Any, Sequence

import mne
import numpy as np
import pandas as pd
from scipy import signal
from scipy.integrate import trapezoid
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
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

from src.e2_epoch_aggregation import _usable_interval
from src.phase6_threshold_calibration import select_threshold


REGION_PAIRS = tuple(combinations_with_replacement(
    ("frontal", "central", "temporal", "parietal", "occipital"), 2
))
REGION_CONTRASTS = tuple(combinations(
    ("frontal", "central", "temporal", "parietal", "occipital"), 2
))
MODEL_BRANCHES = ("B1_spectral", "B2_spectral_connectivity", "B3_spectral_connectivity_spd")


@dataclass
class BiologyFeatures:
    participant_ids: np.ndarray
    labels: np.ndarray
    spectral: np.ndarray
    connectivity: np.ndarray
    spectral_names: tuple[str, ...]
    connectivity_names: tuple[str, ...]
    diagnostics: pd.DataFrame
    metadata: pd.DataFrame


def _validate_regions(
    canonical_channels: Sequence[str], regions: dict[str, Sequence[str]]
) -> dict[str, np.ndarray]:
    channel_set = set(canonical_channels)
    membership: dict[str, int] = {channel: 0 for channel in canonical_channels}
    indices = {}
    for region, channels in regions.items():
        if len(channels) < 2:
            raise ValueError(f"Region {region!r} must contain at least two channels")
        missing = set(channels).difference(channel_set)
        if missing:
            raise ValueError(f"Region {region!r} uses non-canonical channels: {sorted(missing)}")
        for channel in channels:
            membership[channel] += 1
        indices[region] = np.asarray([canonical_channels.index(name) for name in channels])
    invalid = {name: count for name, count in membership.items() if count != 1}
    if invalid:
        raise ValueError(f"Canonical channels must belong to exactly one region: {invalid}")
    return indices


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
                f"Canonical channel {canonical!r} maps to missing channel {source!r}"
            )
        indices.append(raw_channel_names.index(source))
    if len(set(indices)) != len(indices):
        raise ValueError("Channel harmonization maps multiple canonical channels to one source")
    return indices


def _make_epochs(
    eeg_path: Path,
    events_path: Path | None,
    source_mapping: dict[str, str],
    config: dict[str, Any],
) -> tuple[np.ndarray, float, dict[str, Any]]:
    raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
    canonical_channels = tuple(config["channel_mapping"]["canonical"])
    picks = _channel_indices(raw.ch_names, canonical_channels, source_mapping)
    source_sfreq = float(raw.info["sfreq"])
    target_sfreq = float(config["sampling_rate_hz"])
    raw.pick(picks)
    if source_sfreq != target_sfreq:
        raw.resample(target_sfreq, npad="auto", verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    if not np.isclose(sfreq, target_sfreq):
        raise ValueError(f"Resampling failed: expected {target_sfreq} Hz, got {sfreq} Hz")
    data = raw.get_data()
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite EEG input: {eeg_path}")

    low, high = map(float, config["filter_hz"])
    sos = signal.butter(4, (low, high), btype="bandpass", fs=sfreq, output="sos")
    filtered = signal.sosfiltfilt(sos, data, axis=-1)
    duration = raw.n_times / sfreq
    start, stop = _usable_interval(
        events_path, duration, float(config["settling_seconds"])
    )
    samples_per_epoch = int(round(sfreq * float(config["epoch_duration_seconds"])))
    first = int(np.ceil(start * sfreq - 1e-10))
    last = int(np.floor(stop * sfreq + 1e-10))
    available = max(0, last - first)
    count = available // samples_per_epoch
    if count < 2 * int(config["minimum_epochs_per_reliability_half"]):
        raise ValueError(f"Not enough complete epochs for reliability: {count}")
    end = first + count * samples_per_epoch
    epochs = filtered[:, first:end].reshape(
        filtered.shape[0], count, samples_per_epoch
    ).transpose(1, 0, 2)
    diagnostics = {
        "input_sfreq_hz": source_sfreq,
        "harmonized_sfreq_hz": sfreq,
        "signal_units": "V (MNE SI units)",
        "n_epochs_retained": count,
        "n_epochs_rejected": 0,
        "tail_dropped_samples": available - count * samples_per_epoch,
        "epoch_start_seconds": start,
        "epoch_stop_seconds": stop,
        "recording_duration_seconds": duration,
        "median_channel_std_v": float(np.median(np.std(filtered, axis=1))),
        "median_epoch_rms_v": float(np.median(np.sqrt(np.mean(epochs**2, axis=(1, 2))))),
        "median_epoch_ptp_v": float(np.median(np.ptp(epochs, axis=2))),
        "canonical_channel_order": "|".join(canonical_channels),
        "channel_source_order": "|".join(
            source_mapping.get(name, name) for name in canonical_channels
        ),
    }
    return epochs, sfreq, diagnostics


def _band_masks(
    frequencies: np.ndarray, bands: dict[str, Sequence[float]]
) -> dict[str, np.ndarray]:
    masks = {
        name: (frequencies >= float(bounds[0])) & (frequencies < float(bounds[1]))
        for name, bounds in bands.items()
    }
    for name, mask in masks.items():
        if mask.sum() < 2:
            raise ValueError(f"Insufficient frequency bins for band {name}")
    return masks


def _spectral_features(
    epochs: np.ndarray,
    sfreq: float,
    config: dict[str, Any],
    region_indices: dict[str, np.ndarray],
) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
    nperseg = min(int(round(4 * sfreq)), epochs.shape[-1])
    frequencies, density = signal.welch(
        epochs,
        fs=sfreq,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        axis=-1,
        detrend="constant",
        scaling="density",
    )
    mean_density = density.mean(axis=0)
    total_low, total_high = map(float, config["relative_power_total_band_hz"])
    total_mask = (frequencies >= total_low) & (frequencies <= total_high)
    band_masks = _band_masks(frequencies, config["bands_hz"])
    band_names = tuple(config["bands_hz"])
    regional_log_relative = {}
    names = []
    values = []
    for region, indices in region_indices.items():
        region_density = mean_density[indices].mean(axis=0)
        total_power = float(trapezoid(region_density[total_mask], frequencies[total_mask]))
        if not np.isfinite(total_power) or total_power <= 0:
            raise ValueError(f"Invalid total spectral power for {region}")
        regional_log_relative[region] = {}
        for band in band_names:
            mask = band_masks[band]
            band_power = float(trapezoid(region_density[mask], frequencies[mask]))
            relative_power = band_power / total_power
            log_relative = float(np.log(max(relative_power, np.finfo(float).tiny)))
            values.append(log_relative)
            names.append(f"log_relative_power_{region}_{band}")
            regional_log_relative[region][band] = log_relative

    for band in band_names:
        for first, second in REGION_CONTRASTS:
            values.append(
                regional_log_relative[first][band] - regional_log_relative[second][band]
            )
            names.append(f"spectral_contrast_{band}_{first}_minus_{second}")

    posterior_indices = np.concatenate(
        [region_indices["parietal"], region_indices["occipital"]]
    )
    posterior_density = mean_density[posterior_indices].mean(axis=0)
    peak_low, peak_high = map(float, config["alpha_peak_search_hz"])
    peak_mask = (frequencies >= peak_low) & (frequencies <= peak_high)
    alpha_frequencies = frequencies[peak_mask]
    alpha_spectrum = posterior_density[peak_mask]
    peak_index = int(np.argmax(alpha_spectrum))
    peak_power = float(alpha_spectrum[peak_index])
    baseline = float(np.median(alpha_spectrum))
    peak_ratio = peak_power / max(baseline, np.finfo(float).tiny)
    measurable = bool(
        np.isfinite(peak_ratio)
        and peak_ratio >= float(config["alpha_peak_min_prominence_ratio"])
    )
    values.extend(
        [
            float(alpha_frequencies[peak_index]) if measurable else float("nan"),
            float(measurable),
            float(peak_ratio),
        ]
    )
    names.extend(
        [
            "posterior_alpha_peak_hz",
            "posterior_alpha_peak_measurable",
            "posterior_alpha_peak_prominence_ratio",
        ]
    )
    diagnostics = {
        "posterior_alpha_peak_hz": float(alpha_frequencies[peak_index]),
        "posterior_alpha_peak_prominence_ratio": peak_ratio,
        "posterior_alpha_peak_measurable": measurable,
    }
    return np.asarray(values, dtype=float), tuple(names), diagnostics


def _dpli_from_imaginary_csd(imaginary_csd: np.ndarray) -> np.ndarray:
    """Return debiased squared wPLI per frequency from epoch-level CSD."""
    imaginary_csd = np.asarray(imaginary_csd, dtype=float)
    if imaginary_csd.ndim != 2:
        raise ValueError("Expected observations by frequency imaginary CSD")
    sum_imaginary = imaginary_csd.sum(axis=0)
    sum_squared = np.square(imaginary_csd).sum(axis=0)
    sum_absolute = np.abs(imaginary_csd).sum(axis=0)
    numerator = np.square(sum_imaginary) - sum_squared
    denominator = np.square(sum_absolute) - sum_squared
    result = np.zeros_like(numerator)
    valid = denominator > np.finfo(float).eps * np.maximum(
        np.square(sum_absolute), np.finfo(float).tiny
    )
    result[valid] = numerator[valid] / denominator[valid]
    return np.clip(result, -1.0, 1.0)


def _connectivity_from_fourier(
    fourier: np.ndarray,
    frequencies: np.ndarray,
    config: dict[str, Any],
    region_indices: dict[str, np.ndarray],
    epoch_indices: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    if len(epoch_indices) < int(config["minimum_epochs_per_reliability_half"]):
        raise ValueError("Too few epochs for a connectivity reliability estimate")
    band_masks = _band_masks(frequencies, config["bands_hz"])
    channel_count = fourier.shape[2]
    edge_values: dict[tuple[int, int], dict[str, float]] = {}
    for first in range(channel_count):
        for second in range(first + 1, channel_count):
            cross_spectrum = (
                fourier[epoch_indices, :, first, :]
                * np.conjugate(fourier[epoch_indices, :, second, :])
            )
            imaginary_csd = np.imag(cross_spectrum).mean(axis=1)
            edge_values[(first, second)] = {
                band: float(np.mean(_dpli_from_imaginary_csd(imaginary_csd[:, mask])))
                for band, mask in band_masks.items()
            }

    vectors = []
    names = []
    for band in config["bands_hz"]:
        for first_region, second_region in REGION_PAIRS:
            first_indices = region_indices[first_region]
            second_indices = region_indices[second_region]
            if first_region == second_region:
                pairs = list(combinations(first_indices.tolist(), 2))
            else:
                pairs = [
                    (int(first), int(second))
                    for first in first_indices
                    for second in second_indices
                ]
            values = []
            for first, second in pairs:
                edge = (min(first, second), max(first, second))
                values.append(edge_values[edge][band])
            vectors.append(float(np.mean(values)))
            names.append(f"dwpli2_debiased_{band}_{first_region}_{second_region}")
    return np.asarray(vectors, dtype=float), tuple(names)


def _connectivity_features(
    epochs: np.ndarray,
    sfreq: float,
    config: dict[str, Any],
    region_indices: dict[str, np.ndarray],
) -> tuple[np.ndarray, tuple[str, ...], float, float]:
    epochs = epochs - epochs.mean(axis=-1, keepdims=True)
    taper_count = int(config["multitaper_count"])
    tapers = signal.windows.dpss(
        epochs.shape[-1],
        NW=float(config["multitaper_time_bandwidth"]),
        Kmax=taper_count,
        sym=False,
    )
    fourier = np.fft.rfft(
        epochs[:, None, :, :] * tapers[None, :, None, :], axis=-1
    )
    frequencies = np.fft.rfftfreq(epochs.shape[-1], d=1.0 / sfreq)
    full_indices = np.arange(len(epochs))
    connectivity, names = _connectivity_from_fourier(
        fourier, frequencies, config, region_indices, full_indices
    )
    midpoint = len(epochs) // 2
    first_indices = np.arange(midpoint)
    second_indices = np.arange(midpoint, len(epochs))
    first_half, _ = _connectivity_from_fourier(
        fourier, frequencies, config, region_indices, first_indices
    )
    second_half, _ = _connectivity_from_fourier(
        fourier, frequencies, config, region_indices, second_indices
    )
    valid = np.isfinite(first_half) & np.isfinite(second_half)
    if valid.sum() < 3 or np.ptp(first_half[valid]) == 0 or np.ptp(second_half[valid]) == 0:
        reliability = float("nan")
    else:
        reliability = float(
            spearmanr(first_half[valid], second_half[valid]).statistic
        )
    missing_fraction = float(1 - np.isfinite(connectivity).mean())
    return connectivity, names, reliability, missing_fraction


def extract_subject(
    dataset: str,
    subject: str,
    raw_root: Path,
    task_config: dict[str, Any],
    preprocessing: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    task = str(task_config["task"])
    eeg_path = raw_root / subject / "eeg" / f"{subject}_task-{task}_eeg.set"
    events_path = raw_root / subject / "eeg" / f"{subject}_task-{task}_events.tsv"
    if not eeg_path.is_file():
        raise FileNotFoundError(f"Required EEG recording is missing: {eeg_path}")
    source_mapping = {
        str(key): str(value)
        for key, value in preprocessing["channel_mapping"][dataset].items()
    }
    region_indices = _validate_regions(
        tuple(preprocessing["channel_mapping"]["canonical"]),
        preprocessing["regions"],
    )
    epochs, sfreq, diagnostics = _make_epochs(
        eeg_path,
        events_path if events_path.is_file() else None,
        source_mapping,
        preprocessing,
    )
    spectral, spectral_names, alpha_diagnostics = _spectral_features(
        epochs, sfreq, preprocessing, region_indices
    )
    connectivity, connectivity_names, reliability, missing_fraction = (
        _connectivity_features(epochs, sfreq, preprocessing, region_indices)
    )
    diagnostics.update(alpha_diagnostics)
    diagnostics.update(
        {
            "participant_id": subject,
            "connectivity_split_half_spearman": reliability,
            "connectivity_missing_feature_fraction": missing_fraction,
            "task": task_config["task"],
            "dataset": dataset,
            "n_channels": len(preprocessing["channel_mapping"]["canonical"]),
            "connectivity_feature_count": len(connectivity),
            "spectral_feature_count": len(spectral),
        }
    )
    return spectral, connectivity, diagnostics | {
        "spectral_feature_names": spectral_names,
        "connectivity_feature_names": connectivity_names,
    }


def prepare_task(
    dataset: str,
    raw_root: Path,
    participants: pd.DataFrame,
    task_config: dict[str, Any],
    preprocessing: dict[str, Any],
    participant_ids: Sequence[str] | None = None,
) -> BiologyFeatures:
    selected = participants.copy()
    selected["participant_id"] = selected["participant_id"].astype(str)
    if participant_ids is not None:
        requested = list(map(str, participant_ids))
        if len(set(requested)) != len(requested):
            raise ValueError("Requested participant IDs contain duplicates")
        selected = selected[selected["participant_id"].isin(requested)]
        if set(selected["participant_id"]) != set(requested):
            raise ValueError("Participant metadata do not cover the requested manifest IDs")
        selected = selected.set_index("participant_id").loc[requested].reset_index()
    ids, labels, spectral_rows, connectivity_rows, diagnostic_rows = [], [], [], [], []
    spectral_names = connectivity_names = None
    for row in selected.itertuples(index=False):
        subject = str(row.participant_id)
        spectral, connectivity, diagnostics = extract_subject(
            dataset, subject, raw_root, task_config, preprocessing
        )
        current_spectral_names = diagnostics.pop("spectral_feature_names")
        current_connectivity_names = diagnostics.pop("connectivity_feature_names")
        if spectral_names is None:
            spectral_names = current_spectral_names
            connectivity_names = current_connectivity_names
        elif (
            spectral_names != current_spectral_names
            or connectivity_names != current_connectivity_names
        ):
            raise RuntimeError("Feature definitions changed within a task")
        ids.append(subject)
        labels.append(
            int(task_config["label_map"][str(getattr(row, task_config["label_column"]))])
        )
        spectral_rows.append(spectral)
        connectivity_rows.append(connectivity)
        diagnostic_rows.append(diagnostics)
    if not ids:
        raise ValueError(f"No participants were selected for {dataset}")
    metadata = selected.copy()
    metadata["participant_id"] = metadata["participant_id"].astype(str)
    metadata = metadata.set_index("participant_id").loc[ids].reset_index()
    return BiologyFeatures(
        participant_ids=np.asarray(ids, dtype=str),
        labels=np.asarray(labels, dtype=int),
        spectral=np.stack(spectral_rows),
        connectivity=np.stack(connectivity_rows),
        spectral_names=spectral_names or (),
        connectivity_names=connectivity_names or (),
        diagnostics=pd.DataFrame(diagnostic_rows),
        metadata=metadata,
    )


def save_feature_archive(data: BiologyFeatures, path: Path, config_sha256: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        participant_ids=data.participant_ids,
        labels=data.labels,
        spectral=data.spectral,
        connectivity=data.connectivity,
        spectral_names=np.asarray(data.spectral_names),
        connectivity_names=np.asarray(data.connectivity_names),
        config_sha256=np.asarray(config_sha256),
    )
    data.diagnostics.to_csv(path.with_name(path.stem + "_diagnostics.csv"), index=False)
    data.metadata.to_csv(path.with_name(path.stem + "_metadata.csv"), index=False)


def load_feature_archive(
    path: Path, expected_config_sha256: str
) -> BiologyFeatures:
    diagnostics_path = path.with_name(path.stem + "_diagnostics.csv")
    metadata_path = path.with_name(path.stem + "_metadata.csv")
    for required in (path, diagnostics_path, metadata_path):
        if not required.is_file():
            raise FileNotFoundError(f"Biology-guided cache component is missing: {required}")
    with np.load(path, allow_pickle=False) as archive:
        actual_hash = str(archive["config_sha256"].item())
        if actual_hash != expected_config_sha256:
            raise ValueError("Biology-guided feature archive uses a different config")
        return BiologyFeatures(
            participant_ids=archive["participant_ids"].astype(str),
            labels=archive["labels"].astype(int),
            spectral=archive["spectral"].astype(float),
            connectivity=archive["connectivity"].astype(float),
            spectral_names=tuple(archive["spectral_names"].astype(str)),
            connectivity_names=tuple(archive["connectivity_names"].astype(str)),
            diagnostics=pd.read_csv(diagnostics_path),
            metadata=pd.read_csv(metadata_path),
        )


def connectivity_gate(
    data_by_task: dict[str, BiologyFeatures], gate_config: dict[str, Any]
) -> tuple[bool, pd.DataFrame]:
    rows = []
    for task, data in data_by_task.items():
        reliability = data.diagnostics["connectivity_split_half_spearman"].to_numpy(float)
        missing = data.diagnostics["connectivity_missing_feature_fraction"].to_numpy(float)
        finite = np.isfinite(reliability)
        median = float(np.median(reliability[finite])) if finite.any() else float("nan")
        fraction_positive = float(np.mean(reliability[finite] > 0)) if finite.any() else 0.0
        missing_fraction = float(np.max(missing))
        passed = bool(
            finite.mean() >= 1 - float(gate_config["maximum_missing_feature_fraction"])
            and median >= float(gate_config["minimum_median_split_half_spearman"])
            and fraction_positive
            >= float(gate_config["minimum_fraction_positive_reliability"])
            and missing_fraction <= float(gate_config["maximum_missing_feature_fraction"])
        )
        rows.append(
            {
                "task": task,
                "n_subjects": len(data.participant_ids),
                "finite_reliability_fraction": float(finite.mean()),
                "median_split_half_spearman": median,
                "fraction_positive_reliability": fraction_positive,
                "maximum_missing_connectivity_fraction": missing_fraction,
                "gate_pass": passed,
            }
        )
    frame = pd.DataFrame(rows)
    return bool(frame["gate_pass"].all()), frame


def descriptive_associations(data_by_task: dict[str, BiologyFeatures]) -> pd.DataFrame:
    rows = []
    for task, data in data_by_task.items():
        frame = data.metadata.copy()
        frame["participant_id"] = frame["participant_id"].astype(str)
        frame["label"] = data.labels
        feature_groups = [
            ("spectral", data.spectral_names, data.spectral),
            ("connectivity", data.connectivity_names, data.connectivity),
        ]
        age_column = "Age" if "Age" in frame else "age"
        sex_column = "Gender" if "Gender" in frame else "sex"
        age = (
            pd.to_numeric(frame[age_column], errors="coerce").to_numpy(float)
            if age_column in frame
            else np.full(len(frame), np.nan)
        )
        sex = (
            frame[sex_column]
            .astype(str)
            .str.lower()
            .map({"f": 0.0, "female": 0.0, "m": 1.0, "male": 1.0})
            .to_numpy(float)
            if sex_column in frame
            else np.full(len(frame), np.nan)
        )
        quality = data.diagnostics.set_index("participant_id").loc[
            data.participant_ids
        ]
        quality_predictors = {
            "age_years": age,
            "sex_male_binary": sex,
            "n_epochs": quality["n_epochs_retained"].to_numpy(float),
            "recording_duration_seconds": quality["recording_duration_seconds"].to_numpy(float),
            "median_epoch_rms_v": quality["median_epoch_rms_v"].to_numpy(float),
            "median_epoch_ptp_v": quality["median_epoch_ptp_v"].to_numpy(float),
        }
        for column in (
            "updrs_part_iii",
            "updrs_total",
            "moca",
            "disease_duration",
            "ledd",
        ):
            if column in frame:
                quality_predictors[column] = pd.to_numeric(
                    frame[column], errors="coerce"
                ).to_numpy(float)
        for feature_type, names, matrix in feature_groups:
            for feature_index, feature_name in enumerate(names):
                feature = matrix[:, feature_index]
                for covariate, values in quality_predictors.items():
                    valid = np.isfinite(feature) & np.isfinite(values)
                    if valid.sum() < 5 or np.ptp(feature[valid]) == 0 or np.ptp(values[valid]) == 0:
                        correlation = float("nan")
                    else:
                        correlation = float(spearmanr(feature[valid], values[valid]).statistic)
                    rows.append(
                        {
                            "task": task,
                            "feature_type": feature_type,
                            "feature": feature_name,
                            "covariate": covariate,
                            "n": int(valid.sum()),
                            "spearman_rho": correlation,
                        }
                    )
    return pd.DataFrame(rows)


def save_descriptive_figures(
    data_by_task: dict[str, BiologyFeatures], output_directory: Path
) -> None:
    import matplotlib.pyplot as plt

    output_directory.mkdir(parents=True, exist_ok=True)
    region_names = ("frontal", "central", "temporal", "parietal", "occipital")
    bands = ("delta", "theta", "alpha", "beta")
    spectral_positions = {
        name: index for index, name in enumerate(next(iter(data_by_task.values())).spectral_names)
    }
    figure, axes = plt.subplots(
        1, len(data_by_task), figsize=(8 * len(data_by_task), 5), squeeze=False
    )
    for axis, (task, data) in zip(axes[0], data_by_task.items()):
        classes = sorted(np.unique(data.labels))
        class_means = np.vstack(
            [
                [
                    float(
                        np.nanmean(
                            data.spectral[
                                data.labels == label,
                                spectral_positions[f"log_relative_power_{region}_{band}"],
                            ]
                        )
                    )
                    for region in region_names
                    for band in bands
                ]
                for label in classes
            ]
        )
        image = axis.imshow(class_means, aspect="auto", cmap="viridis", vmin=-8, vmax=-1)
        axis.set_yticks(np.arange(len(classes)), [f"class {label}" for label in classes])
        axis.set_xticks(
            np.arange(len(region_names) * len(bands)),
            [f"{region}\n{band}" for region in region_names for band in bands],
            rotation=70,
            ha="right",
        )
        axis.set_title(task)
    figure.colorbar(image, ax=axes.ravel().tolist(), label="Mean log relative band power")
    figure.suptitle("Development-cohort regional spectral feature maps")
    figure.tight_layout()
    figure.savefig(output_directory / "regional_spectral_maps.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(
        len(data_by_task), 3, figsize=(12, 4.5 * len(data_by_task)), squeeze=False
    )
    connectivity_positions = {
        name: index
        for index, name in enumerate(next(iter(data_by_task.values())).connectivity_names)
    }
    for row_index, (task, data) in enumerate(data_by_task.items()):
        classes = sorted(np.unique(data.labels))
        for column_index, axis in enumerate(axes[row_index]):
            if column_index >= len(classes):
                axis.axis("off")
                continue
            label = classes[column_index]
            matrix = np.zeros((len(region_names), len(region_names)))
            for band in bands:
                for region_i, first in enumerate(region_names):
                    for region_j in range(region_i, len(region_names)):
                        second = region_names[region_j]
                        key = f"dwpli2_debiased_{band}_{first}_{second}"
                        index = connectivity_positions[key]
                        matrix[region_i, region_j] += float(
                            np.nanmean(data.connectivity[data.labels == label, index])
                        ) / len(bands)
            matrix += np.triu(matrix, 1).T
            image = axis.imshow(matrix, cmap="coolwarm", vmin=-0.25, vmax=0.75)
            axis.set_xticks(np.arange(len(region_names)), region_names, rotation=45, ha="right")
            axis.set_yticks(np.arange(len(region_names)), region_names)
            axis.set_title(f"{task}, class {label}")
    figure.colorbar(image, ax=axes.ravel().tolist(), label="Mean debiased squared wPLI")
    figure.suptitle("Development-cohort regional debiased-wPLI maps (mean across bands)")
    figure.tight_layout()
    figure.savefig(output_directory / "connectivity_comparison.png", dpi=180)
    plt.close(figure)


def _fit_branch_transform(
    train: np.ndarray, evaluation: np.ndarray
) -> tuple[np.ndarray, np.ndarray, SimpleImputer, StandardScaler]:
    imputer = SimpleImputer(strategy="mean", keep_empty_features=True)
    train_imputed = imputer.fit_transform(train)
    evaluation_imputed = imputer.transform(evaluation)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_imputed)
    evaluation_scaled = scaler.transform(evaluation_imputed)
    return train_scaled, evaluation_scaled, imputer, scaler


def _fit_fused_model(
    train_branches: list[np.ndarray],
    labels: np.ndarray,
    evaluation_branches: list[np.ndarray],
    c_value: float,
    seed: int,
) -> tuple[LogisticRegression, np.ndarray, list[dict[str, Any]]]:
    transformed_train = []
    transformed_evaluation = []
    transformers = []
    for train, evaluation in zip(train_branches, evaluation_branches):
        x_train, x_eval, imputer, scaler = _fit_branch_transform(train, evaluation)
        transformed_train.append(x_train)
        transformed_evaluation.append(x_eval)
        transformers.append({"imputer": imputer, "scaler": scaler})
    model = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=3000,
        solver="lbfgs",
        random_state=seed,
    )
    model.fit(np.concatenate(transformed_train, axis=1), labels)
    probabilities = model.predict_proba(np.concatenate(transformed_evaluation, axis=1))
    return model, probabilities, transformers


def _spd_branch_features(
    data: Any,
    train_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    geometry: str,
) -> tuple[np.ndarray, np.ndarray]:
    from src.e2_epoch_aggregation import _fit_geometry_reference, _transform_epochs

    training_covariances = [
        data.covariances[index].mean(axis=0, keepdims=True) for index in train_indices
    ]
    evaluation_covariances = [
        data.covariances[index].mean(axis=0, keepdims=True) for index in evaluation_indices
    ]
    references, _ = _fit_geometry_reference(
        training_covariances, geometry, {"airm_tolerance": 1e-7}
    )
    train = np.vstack(
        [
            _transform_epochs(covariance, geometry, references)[0]
            for covariance in training_covariances
        ]
    )
    evaluation = np.vstack(
        [
            _transform_epochs(covariance, geometry, references)[0]
            for covariance in evaluation_covariances
        ]
    )
    return train, evaluation


def _metrics(
    labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray, classes: np.ndarray
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": json.dumps(confusion_matrix(labels, predictions, labels=classes).tolist()),
    }
    for label in classes:
        result[f"recall_class_{int(label)}"] = float(
            np.mean(predictions[labels == label] == label)
        )
    if len(classes) == 2:
        positive = int(np.flatnonzero(classes == 1)[0])
        result.update(
            {
                "auroc": float(roc_auc_score(labels, probabilities[:, positive])),
                "auprc": float(average_precision_score(labels, probabilities[:, positive])),
                "brier_score": float(brier_score_loss(labels, probabilities[:, positive])),
                "multiclass_auroc_macro_ovr": float("nan"),
            }
        )
    else:
        result.update(
            {
                "auroc": float("nan"),
                "auprc": float("nan"),
                "brier_score": float(
                    np.mean(
                        np.sum(
                            (
                                probabilities
                                - np.column_stack([labels == label for label in classes])
                            )
                            ** 2,
                            axis=1,
                        )
                    )
                ),
                "multiclass_auroc_macro_ovr": float(
                    roc_auc_score(
                        labels,
                        probabilities,
                        labels=classes,
                        multi_class="ovr",
                        average="macro",
                    )
                ),
            }
        )
    return result


def _branch_names(branch: str, include_spd: bool) -> tuple[str, ...]:
    names = ["spectral"]
    if branch != "B1_spectral":
        names.append("connectivity")
    if include_spd:
        names.append("spd")
    return tuple(names)


def _get_features(
    data: BiologyFeatures,
    task_covariances: Any | None,
    train_indices: np.ndarray,
    evaluation_indices: np.ndarray,
    branch: str,
    geometry: str,
    include_spd: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    train = [data.spectral[train_indices]]
    evaluation = [data.spectral[evaluation_indices]]
    if branch != "B1_spectral":
        train.append(data.connectivity[train_indices])
        evaluation.append(data.connectivity[evaluation_indices])
    if include_spd:
        if task_covariances is None:
            raise ValueError("The SPD branch was requested without covariance data")
        x_train, x_eval = _spd_branch_features(
            task_covariances, train_indices, evaluation_indices, geometry
        )
        train.append(x_train)
        evaluation.append(x_eval)
    return train, evaluation


def run_benchmark(
    data_by_task: dict[str, BiologyFeatures],
    evaluation: dict[str, Any],
    gate_config: dict[str, Any],
    covariance_by_task: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    outer = RepeatedStratifiedKFold(
        n_splits=int(evaluation["outer_splits"]),
        n_repeats=int(evaluation["outer_repeats"]),
        random_state=int(evaluation["split_seed"]),
    )
    branches = ["B1_spectral", "B2_spectral_connectivity"]
    result_frames = []
    prediction_frames = []
    fold_predictions: dict[str, pd.DataFrame] = {}
    nested_results = {}
    inner_gate_evidence: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for task, data in data_by_task.items():
        splits = list(outer.split(np.zeros(len(data.labels)), data.labels))
        classes = np.unique(data.labels)
        task_cov = None if covariance_by_task is None else covariance_by_task.get(task)
        for branch in branches:
            rows, predictions = [], []
            for split_number, (train_indices, test_indices) in enumerate(splits):
                seed = int(evaluation["split_seed"]) + split_number
                inner = StratifiedKFold(
                    n_splits=int(evaluation["inner_splits"]),
                    shuffle=True,
                    random_state=seed,
                )
                inner_splits = list(
                    inner.split(np.zeros(len(train_indices)), data.labels[train_indices])
                )
                inner_features = []
                for inner_train_local, inner_valid_local in inner_splits:
                    inner_train = train_indices[inner_train_local]
                    inner_valid = train_indices[inner_valid_local]
                    train_branches, valid_branches = _get_features(
                        data, task_cov, inner_train, inner_valid, branch, "logeuclidean"
                    )
                    inner_features.append(
                        (inner_train_local, inner_valid_local, train_branches, valid_branches)
                    )
                c_scores: dict[float, float] = {}
                oof_by_c: dict[float, np.ndarray] = {}
                for c_value in map(float, evaluation["c_values"]):
                    oof = np.empty((len(train_indices), len(classes)))
                    for inner_fold, (
                        inner_train_local,
                        inner_valid_local,
                        train_branches,
                        valid_branches,
                    ) in enumerate(inner_features):
                        _, fold_probabilities, _ = _fit_fused_model(
                            train_branches,
                            data.labels[train_indices[inner_train_local]],
                            valid_branches,
                            c_value,
                            seed + inner_fold,
                        )
                        oof[inner_valid_local] = fold_probabilities
                    default_predictions = classes[np.argmax(oof, axis=1)]
                    c_scores[c_value] = float(
                        balanced_accuracy_score(data.labels[train_indices], default_predictions)
                    )
                    oof_by_c[c_value] = oof
                selected_c = max(c_scores, key=lambda value: (c_scores[value], -value))
                oof_probabilities = oof_by_c[selected_c]
                if branch in ("B1_spectral", "B2_spectral_connectivity"):
                    inner_rows = []
                    for inner_fold, (_, inner_valid_local) in enumerate(inner_splits):
                        valid_labels = data.labels[train_indices[inner_valid_local]]
                        valid_predictions = classes[
                            np.argmax(oof_probabilities[inner_valid_local], axis=1)
                        ]
                        inner_rows.append(
                            {
                                "fold": inner_fold,
                                "balanced_accuracy": float(
                                    balanced_accuracy_score(valid_labels, valid_predictions)
                                ),
                                "class_recalls": {
                                    str(int(label)): float(
                                        np.mean(valid_predictions[valid_labels == label] == label)
                                    )
                                    for label in classes
                                },
                            }
                        )
                    inner_gate_evidence[(task, split_number, branch)] = inner_rows
                threshold = 0.5
                inner_threshold_ba = float("nan")
                if len(classes) == 2:
                    threshold, inner_threshold_ba = select_threshold(
                        data.labels[train_indices], oof_probabilities[:, 1]
                    )

                x_train_branches, x_test_branches = _get_features(
                    data, task_cov, train_indices, test_indices, branch, "logeuclidean"
                )
                fit_start = time.perf_counter()
                _, probabilities, _ = _fit_fused_model(
                    x_train_branches,
                    data.labels[train_indices],
                    x_test_branches,
                    selected_c,
                    seed + 100,
                )
                fit_runtime = time.perf_counter() - fit_start
                predictions_fold = classes[np.argmax(probabilities, axis=1)]
                policy = "argmax"
                if len(classes) == 2:
                    predictions_fold = (probabilities[:, 1] >= threshold).astype(int)
                    policy = "inner_oof_balanced_accuracy_threshold"
                repeat = split_number // int(evaluation["outer_splits"])
                fold = split_number % int(evaluation["outer_splits"])
                common = {
                    "task": task,
                    "branch": branch,
                    "geometry": "none",
                    "classifier": "L2_logistic_regression",
                    "decision_policy": policy,
                    "repeat": repeat,
                    "fold": fold,
                    "selected_c": selected_c,
                    "inner_balanced_accuracy_by_c": json.dumps(c_scores, sort_keys=True),
                    "inner_selected_threshold": threshold,
                    "inner_threshold_balanced_accuracy": inner_threshold_ba,
                    "feature_dimension": int(sum(matrix.shape[1] for matrix in x_train_branches)),
                    "fit_runtime_seconds": float(fit_runtime),
                    "n_train_subjects": len(train_indices),
                    "n_test_subjects": len(test_indices),
                }
                metrics = _metrics(
                    data.labels[test_indices], predictions_fold, probabilities, classes
                )
                rows.append({**common, **metrics})
                for index, subject_index in enumerate(test_indices):
                    predictions.append(
                        {
                            **common,
                            "participant_id": str(data.participant_ids[subject_index]),
                            "true_label": int(data.labels[subject_index]),
                            "predicted_label": int(predictions_fold[index]),
                            "probabilities": json.dumps(probabilities[index].tolist()),
                            "feature_branches": json.dumps(_branch_names(branch, False)),
                        }
                    )
            result_frame = pd.DataFrame(rows)
            prediction_frame = pd.DataFrame(predictions)
            result_frames.append(result_frame)
            prediction_frames.append(prediction_frame)
            fold_predictions[f"{task}:{branch}"] = prediction_frame
            nested_results[f"{task}:{branch}"] = {
                "rows": result_frame,
                "predictions": prediction_frame,
            }

    b3_decision = _b3_gate_decision(
        inner_gate_evidence,
        tuple(data_by_task),
        int(evaluation["outer_splits"]) * int(evaluation["outer_repeats"]),
        gate_config,
        covariance_available=covariance_by_task is not None,
    )
    policy_rows = []
    policy_predictions = []
    original_geometry = "logeuclidean"
    for task, data in data_by_task.items():
        task_cov = (
            None if covariance_by_task is None else covariance_by_task.get(task)
        )
        splits = list(outer.split(np.zeros(len(data.labels)), data.labels))
        classes = np.unique(data.labels)
        b2_results = nested_results[f"{task}:B2_spectral_connectivity"]["rows"]
        b2_predictions = fold_predictions[f"{task}:B2_spectral_connectivity"]
        for split_number, (train_indices, test_indices) in enumerate(splits):
            gate_pass = b3_decision["shared_outer_training_gate"][split_number]
            use_spd = bool(gate_pass and task_cov is not None)
            repeat = split_number // int(evaluation["outer_splits"])
            fold = split_number % int(evaluation["outer_splits"])
            if not use_spd:
                fallback = b2_results.iloc[split_number].to_dict()
                fallback["branch"] = "B2_or_B3_inner_gated"
                fallback["selected_representation"] = "B2_spectral_connectivity"
                fallback["spd_gate_pass"] = False
                policy_rows.append(fallback)
                fallback_predictions = b2_predictions.loc[
                    (b2_predictions["repeat"] == repeat)
                    & (b2_predictions["fold"] == fold)
                ].copy()
                fallback_predictions["branch"] = "B2_or_B3_inner_gated"
                fallback_predictions["selected_representation"] = (
                    "B2_spectral_connectivity"
                )
                fallback_predictions["spd_gate_pass"] = False
                policy_predictions.extend(fallback_predictions.to_dict(orient="records"))
                continue

            seed = int(evaluation["split_seed"]) + split_number
            inner = StratifiedKFold(
                n_splits=int(evaluation["inner_splits"]),
                shuffle=True,
                random_state=seed,
            )
            inner_splits = list(
                inner.split(np.zeros(len(train_indices)), data.labels[train_indices])
            )
            inner_features = []
            for inner_train_local, inner_valid_local in inner_splits:
                inner_train = train_indices[inner_train_local]
                inner_valid = train_indices[inner_valid_local]
                train_branches, valid_branches = _get_features(
                    data,
                    task_cov,
                    inner_train,
                    inner_valid,
                    "B2_spectral_connectivity",
                    original_geometry,
                    include_spd=True,
                )
                inner_features.append(
                    (inner_train_local, inner_valid_local, train_branches, valid_branches)
                )
            c_scores: dict[float, float] = {}
            oof_by_c: dict[float, np.ndarray] = {}
            for c_value in map(float, evaluation["c_values"]):
                oof = np.empty((len(train_indices), len(classes)))
                for inner_fold, (
                    inner_train_local,
                    inner_valid_local,
                    train_branches,
                    valid_branches,
                ) in enumerate(inner_features):
                    _, fold_probabilities, _ = _fit_fused_model(
                        train_branches,
                        data.labels[train_indices[inner_train_local]],
                        valid_branches,
                        c_value,
                        seed + inner_fold,
                    )
                    oof[inner_valid_local] = fold_probabilities
                c_scores[c_value] = float(
                    balanced_accuracy_score(
                        data.labels[train_indices], classes[np.argmax(oof, axis=1)]
                    )
                )
                oof_by_c[c_value] = oof
            selected_c = max(c_scores, key=lambda value: (c_scores[value], -value))
            oof = oof_by_c[selected_c]
            threshold = 0.5
            inner_threshold_ba = float("nan")
            if len(classes) == 2:
                threshold, inner_threshold_ba = select_threshold(
                    data.labels[train_indices], oof[:, 1]
                )
            train_branches, test_branches = _get_features(
                data,
                task_cov,
                train_indices,
                test_indices,
                "B2_spectral_connectivity",
                original_geometry,
                include_spd=True,
            )
            _, probabilities, _ = _fit_fused_model(
                train_branches,
                data.labels[train_indices],
                test_branches,
                selected_c,
                seed + 100,
            )
            predicted = classes[np.argmax(probabilities, axis=1)]
            policy = "argmax"
            if len(classes) == 2:
                predicted = (probabilities[:, 1] >= threshold).astype(int)
                policy = "inner_oof_balanced_accuracy_threshold"
            common = {
                "task": task,
                "branch": "B2_or_B3_inner_gated",
                "selected_representation": "B3_spectral_connectivity_spd",
                "spd_gate_pass": True,
                "geometry": original_geometry,
                "classifier": "L2_logistic_regression",
                "decision_policy": policy,
                "repeat": repeat,
                "fold": fold,
                "selected_c": selected_c,
                "inner_balanced_accuracy_by_c": json.dumps(c_scores, sort_keys=True),
                "inner_selected_threshold": threshold,
                "inner_threshold_balanced_accuracy": inner_threshold_ba,
                "feature_dimension": int(sum(x.shape[1] for x in train_branches)),
                "n_train_subjects": len(train_indices),
                "n_test_subjects": len(test_indices),
            }
            policy_rows.append(
                {
                    **common,
                    **_metrics(data.labels[test_indices], predicted, probabilities, classes),
                }
            )
            for index, subject_index in enumerate(test_indices):
                policy_predictions.append(
                    {
                        **common,
                        "participant_id": str(data.participant_ids[subject_index]),
                        "true_label": int(data.labels[subject_index]),
                        "predicted_label": int(predicted[index]),
                        "probabilities": json.dumps(probabilities[index].tolist()),
                        "feature_branches": json.dumps(
                            ("spectral", "connectivity", "spd_logeuclidean")
                        ),
                    }
                )
    result_frames.append(pd.DataFrame(policy_rows))
    prediction_frames.append(pd.DataFrame(policy_predictions))
    return (
        pd.concat(result_frames, ignore_index=True),
        pd.concat(prediction_frames, ignore_index=True),
        b3_decision,
    )


def _paired_bootstrap(
    frame: pd.DataFrame, seed: int, iterations: int
) -> tuple[float, float, float]:
    correct = frame.copy()
    correct["correct"] = (correct["true_label"] == correct["predicted_label"]).astype(float)
    per_subject = (
        correct.groupby(["participant_id", "branch", "repeat"])
        .correct.mean()
        .unstack("branch")
    )
    if not {"B1_spectral", "B2_spectral_connectivity"}.issubset(per_subject.columns):
        return float("nan"), float("nan"), float("nan")
    differences = (
        per_subject["B2_spectral_connectivity"] - per_subject["B1_spectral"]
    ).dropna().to_numpy()
    if not len(differences):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = rng.choice(differences, size=(iterations, len(differences)), replace=True)
    means = samples.mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(differences.mean()), float(lower), float(upper)


def _b3_gate_decision(
    inner_evidence: dict[tuple[str, int, str], list[dict[str, Any]]],
    tasks: Sequence[str],
    outer_fold_count: int,
    gate: dict[str, Any],
    *,
    covariance_available: bool,
) -> dict[str, Any]:
    task_checks = {}
    for task in tasks:
        folds = []
        for split_number in range(outer_fold_count):
            b1 = inner_evidence[(task, split_number, "B1_spectral")]
            b2 = inner_evidence[(task, split_number, "B2_spectral_connectivity")]
            if len(b1) != len(b2):
                raise ValueError("B1 and B2 inner evidence use different folds")
            improvements = np.asarray(
                [right["balanced_accuracy"] - left["balanced_accuracy"]
                 for left, right in zip(b1, b2)],
                dtype=float,
            )
            disease_labels = [1] if task == "PD_HC" else [0, 1]
            recall_differences = {
                str(label): [
                    float(right["class_recalls"][str(label)] - left["class_recalls"][str(label)])
                    for left, right in zip(b1, b2)
                ]
                for label in disease_labels
            }
            recall_ok = all(
                min(differences) >= -float(gate["maximum_disease_recall_loss"])
                for differences in recall_differences.values()
            )
            passed = bool(
                int(np.sum(improvements > 0))
                >= int(gate["minimum_inner_folds_improved"])
                and float(np.mean(improvements))
                > float(gate["minimum_mean_inner_balanced_accuracy_gain"])
                and recall_ok
            )
            folds.append(
                {
                    "outer_split": split_number,
                    "inner_balanced_accuracy_differences": improvements.tolist(),
                    "positive_inner_folds": int(np.sum(improvements > 0)),
                    "mean_inner_balanced_accuracy_difference": float(np.mean(improvements)),
                    "disease_recall_differences": recall_differences,
                    "disease_recall_gate_pass": recall_ok,
                    "fold_gate_pass": passed,
                }
            )
        task_checks[task] = {
            "outer_training_splits": folds,
            "all_outer_training_splits_pass": all(row["fold_gate_pass"] for row in folds),
            "passing_outer_training_splits": int(
                sum(row["fold_gate_pass"] for row in folds)
            ),
        }
    required = list(task_checks) if bool(gate["require_both_tasks"]) else [list(task_checks)[0]]
    shared_outer_training_gate = [
        all(
            task_checks[task]["outer_training_splits"][split_number]["fold_gate_pass"]
            for task in required
        )
        for split_number in range(outer_fold_count)
    ]
    all_splits_pass = all(shared_outer_training_gate)
    any_split_pass = any(shared_outer_training_gate)
    return {
        "task_checks": task_checks,
        "shared_outer_training_gate": shared_outer_training_gate,
        "run_b3": bool(any_split_pass and covariance_available),
        "data_gate_pass": bool(all_splits_pass),
        "all_splits_pass": bool(all_splits_pass),
        "nested_policy": "Use B3 only for an outer split whose inner-CV gate passes; otherwise use B2.",
        "covariance_available": covariance_available,
        "required_tasks": required,
        "gate_definition": {
            "minimum_inner_folds_improved": gate["minimum_inner_folds_improved"],
            "minimum_mean_inner_balanced_accuracy_gain": gate[
                "minimum_mean_inner_balanced_accuracy_gain"
            ],
            "maximum_disease_recall_loss": gate["maximum_disease_recall_loss"],
            "require_both_tasks": gate["require_both_tasks"],
        },
        "selection_data_policy": "Inner out-of-fold predictions from each outer training split only; no outer held-out labels.",
        "spd_representation": "logeuclidean",
    }


def benchmark_summary(
    results: pd.DataFrame,
    predictions: pd.DataFrame,
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    paired_rows = []
    for task, frame in predictions.groupby("task"):
        delta, lower, upper = _paired_bootstrap(
            frame,
            bootstrap_seed,
            bootstrap_iterations,
        )
        paired_rows.append(
            {
                "task": task,
                "comparison": "B2_spectral_connectivity_minus_B1_spectral",
                "mean_subject_correctness_difference": delta,
                "subject_bootstrap_95ci_lower": lower,
                "subject_bootstrap_95ci_upper": upper,
            }
        )
    paired = pd.DataFrame(paired_rows)
    return results, paired

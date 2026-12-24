from __future__ import annotations

from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal

from .config import protocol_hash
from .data import load_participants, load_signal, nonoverlapping_epochs
from .graph import normalized_graph_auc, stable_subject_seed


def butter_bandpass(data: np.ndarray, fs: float, band, order: int = 4) -> np.ndarray:
    sos = scipy_signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return scipy_signal.sosfiltfilt(sos, np.asarray(data, dtype=float), axis=-1)


def spectral_power(signal: np.ndarray, fs: float, bands: dict, settings: dict, mode: str) -> np.ndarray:
    """Band power per channel, averaging the first axis when input is epoch x channel x time."""
    signal = np.asarray(signal, dtype=float)
    if signal.ndim not in (2, 3):
        raise ValueError("signal must be channel x time or epoch x channel x time")
    frequencies, psd = scipy_signal.welch(
        signal,
        fs=fs,
        window=settings["window"],
        nperseg=int(settings["nperseg"]),
        noverlap=int(settings["noverlap"]),
        nfft=int(settings["n_fft"]),
        axis=-1,
    )
    total_mask = (frequencies >= 0.5) & (frequencies <= 45.0)
    total = np.trapezoid(psd[..., total_mask], frequencies[total_mask], axis=-1)
    output = []
    for low, high in bands.values():
        keep = (frequencies >= low) & (frequencies <= high)
        power = np.trapezoid(psd[..., keep], frequencies[keep], axis=-1)
        if mode == "relative":
            power = np.divide(power, total, out=np.zeros_like(power), where=total > 0)
        if signal.ndim == 3:
            power = power.mean(axis=0)
        output.append(power)
    return np.asarray(output)


def permutation_entropy(trace: np.ndarray, order: int, delay: int, normalize: bool = True) -> float:
    trace = np.asarray(trace, dtype=float)
    count = len(trace) - (order - 1) * delay
    if count <= 1:
        return float("nan")
    embedded = np.column_stack([trace[offset * delay : offset * delay + count] for offset in range(order)])
    patterns = np.argsort(embedded, axis=1, kind="stable")
    # Base-order encoding avoids an expensive row-wise np.unique on long EEGs.
    codes = np.sum(patterns * (order ** np.arange(order))[None, :], axis=1)
    counts = np.bincount(codes, minlength=order**order)
    counts = counts[counts > 0]
    probability = counts / counts.sum()
    entropy = float(-np.sum(probability * np.log(probability)))
    return entropy / np.log(factorial(order)) if normalize else entropy


def omega_complexity(filtered: np.ndarray) -> float:
    covariance = np.cov(filtered)
    eigenvalues = np.clip(np.linalg.eigvalsh(covariance), 0.0, None)
    if eigenvalues.sum() == 0:
        return 1.0
    probability = eigenvalues / eigenvalues.sum()
    nonzero = probability[probability > 0]
    return float(np.exp(-np.sum(nonzero * np.log(nonzero))))


def ordinary_wpli(epochs: np.ndarray, fs: float, band) -> np.ndarray:
    tapered = epochs * np.hamming(epochs.shape[-1])[None, None, :]
    fourier = np.fft.rfft(tapered, axis=-1)
    frequencies = np.fft.rfftfreq(epochs.shape[-1], 1.0 / fs)
    keep = (frequencies >= float(band[0])) & (frequencies <= float(band[1]))
    n_channels = epochs.shape[1]
    output = np.eye(n_channels, dtype=float)
    for first in range(n_channels):
        for second in range(first + 1, n_channels):
            imaginary = np.imag(fourier[:, first, keep] * np.conj(fourier[:, second, keep]))
            numerator = np.abs(imaginary.sum(axis=0))
            denominator = np.abs(imaginary).sum(axis=0)
            values = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
            output[first, second] = output[second, first] = float(np.mean(values))
    return output


def extract_subject_features(config: dict, subject: str, spectral_mode: str = "absolute", surrogate_count: int | None = None) -> dict:
    fs = float(config["signal"]["sampling_rate_hz"])
    channels = config["signal"]["channels"]
    bands = config["signal"]["bands_hz"]
    continuous = load_signal(config, subject)
    epochs, starts = nonoverlapping_epochs(continuous, fs, config["signal"]["epoch_seconds"])
    # The article describes 2-second epoching followed by 2-second Welch
    # windows and averaging epoch estimates; do not create windows that cross
    # epoch boundaries by applying Welch to the concatenated recording.
    spectral = spectral_power(epochs, fs, bands, config["spectral"], spectral_mode)
    pe = np.empty((len(bands), len(channels)), dtype=float)
    omega = np.empty(len(bands), dtype=float)
    clustering = np.empty((len(bands), len(channels)), dtype=float)
    efficiency = np.empty_like(clustering)
    diagnostics = {"zero_surrogate_denominators": 0}
    nonlinear = config["nonlinear"]
    graph = config["graph"]
    subject_seed = stable_subject_seed(subject, config["machine_learning"]["random_state"])
    count = int(graph["surrogate_count"] if surrogate_count is None else surrogate_count)
    for band_index, limits in enumerate(bands.values()):
        filtered = butter_bandpass(continuous, fs, limits, int(config["signal"]["filter_order"]))
        for channel in range(len(channels)):
            pe[band_index, channel] = permutation_entropy(
                filtered[channel],
                int(nonlinear["permutation_entropy_m"]),
                int(nonlinear["permutation_entropy_tau"]),
                bool(nonlinear["permutation_entropy_normalize_ln_factorial"]),
            )
        omega[band_index] = omega_complexity(filtered)
        wpli = ordinary_wpli(epochs, fs, limits)
        c_auc, e_auc, graph_diagnostics = normalized_graph_auc(
            wpli,
            list(graph["thresholds"]),
            count,
            int(graph["rewires_per_edge"]),
            subject_seed + band_index * 100000,
        )
        clustering[band_index] = c_auc
        efficiency[band_index] = e_auc
        diagnostics["zero_surrogate_denominators"] += graph_diagnostics["zero_surrogate_denominators"]
    return {
        "spectral": spectral,
        "permutation_entropy": pe,
        "omega": omega,
        "clustering": clustering,
        "efficiency": efficiency,
        "n_epochs": len(epochs),
        "n_samples_discarded": int(continuous.shape[1] - len(epochs) * epochs.shape[-1]),
        **diagnostics,
    }


def build_feature_cache(
    config: dict,
    subject_limit_per_class: int | None = None,
    smoke_surrogates: int | None = None,
    spectral_mode: str | None = None,
) -> Path:
    table = load_participants(config)
    spectral_mode = spectral_mode or str(config["spectral"]["mode"])
    if spectral_mode not in config["spectral"]["sensitivity_modes"]:
        raise ValueError(f"Unsupported spectral mode: {spectral_mode}")
    if subject_limit_per_class is not None:
        table = table.groupby("Group", group_keys=False).head(subject_limit_per_class)
    tags = [] if subject_limit_per_class is None else [f"smoke-{subject_limit_per_class}"]
    if spectral_mode != config["spectral"]["mode"]:
        tags.append(spectral_mode)
    suffix = "" if not tags else "/" + "-".join(tags)
    cache_dir = Path(str(config["paths"]["cache_dir"]) + suffix)
    cache_dir.mkdir(parents=True, exist_ok=True)
    arrays = {key: [] for key in ("spectral", "permutation_entropy", "omega", "clustering", "efficiency")}
    rows = []
    for row in table.itertuples(index=False):
        print(f"extract {row.participant_id} group={row.Group}", flush=True)
        features = extract_subject_features(
            config,
            row.participant_id,
            spectral_mode=spectral_mode,
            surrogate_count=smoke_surrogates,
        )
        for key in arrays:
            arrays[key].append(features[key])
        rows.append(
            {
                "participant_id": row.participant_id,
                "group": row.Group,
                "label": int(row.label),
                "n_epochs": features["n_epochs"],
                "n_epochs_before_artifact_rejection": np.nan,
                "n_epochs_after_derivative_cleaning": features["n_epochs"],
                "artifact_rejection_provenance": "provider_derivative; pre-rejection count unavailable",
                "n_samples_discarded": features["n_samples_discarded"],
                "zero_surrogate_denominators": features["zero_surrogate_denominators"],
            }
        )
    manifest = pd.DataFrame(rows)
    output = cache_dir / "subject_features.npz"
    np.savez_compressed(
        output,
        participant_ids=manifest.participant_id.to_numpy(str),
        labels=manifest.label.to_numpy(np.int8),
        groups=manifest.group.to_numpy(str),
        channels=np.asarray(config["signal"]["channels"]),
        bands=np.asarray(list(config["signal"]["bands_hz"])),
        spectral_mode=np.asarray(spectral_mode),
        protocol_sha256=np.asarray(protocol_hash(config)),
        **{key: np.stack(value) for key, value in arrays.items()},
    )
    manifest.to_csv(cache_dir / "subject_manifest.csv", index=False)
    print(f"wrote {output}", flush=True)
    return output


def load_feature_cache(config: dict, path: str | Path | None = None) -> dict[str, np.ndarray]:
    source = Path(path) if path else Path(config["paths"]["cache_dir"]) / "subject_features.npz"
    if not source.is_file():
        raise FileNotFoundError(f"Run `cai2026 extract` first: {source}")
    with np.load(source, allow_pickle=False) as archive:
        output = {key: archive[key] for key in archive.files}
    if str(output["protocol_sha256"]) != protocol_hash(config):
        raise ValueError("Feature cache protocol hash differs from config")
    return output


def flatten_feature_groups(cache: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    bands = cache["bands"].astype(str)
    channels = cache["channels"].astype(str)
    names = {}
    names["spectral"] = [f"spectral__{band}__{channel}" for band in bands for channel in channels]
    names["nonlinear"] = [f"pe__{band}__{channel}" for band in bands for channel in channels] + [
        f"omega__{band}" for band in bands
    ]
    names["graph"] = [f"clustering__{band}__{channel}" for band in bands for channel in channels] + [
        f"efficiency__{band}__{channel}" for band in bands for channel in channels
    ]
    matrices = {
        "spectral": cache["spectral"].reshape(len(cache["labels"]), -1),
        "nonlinear": np.column_stack(
            [cache["permutation_entropy"].reshape(len(cache["labels"]), -1), cache["omega"]]
        ),
        "graph": np.column_stack(
            [cache["clustering"].reshape(len(cache["labels"]), -1), cache["efficiency"].reshape(len(cache["labels"]), -1)]
        ),
    }
    matrices["combined"] = np.column_stack([matrices[key] for key in ("spectral", "nonlinear", "graph")])
    names["combined"] = names["spectral"] + names["nonlinear"] + names["graph"]
    return matrices, names


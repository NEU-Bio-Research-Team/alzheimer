from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from .data import load_participants, load_subject_signal, selected_subjects


EPS = np.finfo(np.float64).tiny


def window_starts(n_samples: int, window: int, overlap: float) -> np.ndarray:
    step = int(round(window * (1.0 - overlap)))
    if step < 1:
        raise ValueError("overlap makes step smaller than one sample")
    if n_samples < window:
        return np.empty(0, dtype=np.int64)
    return np.arange(0, n_samples - window + 1, step, dtype=np.int64)


def iter_windows(
    signal: np.ndarray, window: int, overlap: float, chunk_windows: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (n_windows, n_channels, n_samples) chunks without padding."""
    starts = window_starts(signal.shape[1], window, overlap)
    for offset in range(0, len(starts), chunk_windows):
        chunk_starts = starts[offset : offset + chunk_windows]
        windows = np.stack([signal[:, s : s + window] for s in chunk_starts], axis=0)
        yield chunk_starts, windows


def svd_entropy(windows: np.ndarray, order: int = 3, delay: int = 1, normalize: bool = False) -> np.ndarray:
    n_windows, n_channels, n_samples = windows.shape
    embedded_len = n_samples - (order - 1) * delay
    if embedded_len < order:
        raise ValueError("Window is too short for SVD embedding")
    embedded = np.stack(
        [windows[..., i * delay : i * delay + embedded_len] for i in range(order)], axis=-1
    )
    singular = np.linalg.svd(embedded.reshape(-1, embedded_len, order), compute_uv=False)
    probabilities = singular / np.maximum(singular.sum(axis=1, keepdims=True), EPS)
    entropy = -np.sum(probabilities * np.log2(np.maximum(probabilities, EPS)), axis=1)
    if normalize:
        entropy /= np.log2(order)
    return entropy.reshape(n_windows, n_channels)


def zero_crossing_rate(windows: np.ndarray) -> np.ndarray:
    return np.mean(windows[..., 1:] * windows[..., :-1] < 0.0, axis=-1)


def hjorth_parameters(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = np.diff(windows, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var0 = np.var(windows, axis=-1)
    var1 = np.var(dx, axis=-1)
    var2 = np.var(ddx, axis=-1)
    mobility = np.sqrt(var1 / np.maximum(var0, EPS))
    mobility_dx = np.sqrt(var2 / np.maximum(var1, EPS))
    complexity = mobility_dx / np.maximum(mobility, EPS)
    return mobility, complexity


def higuchi_fd(windows: np.ndarray, kmax: int = 10) -> np.ndarray:
    """Vectorized Higuchi dimension using the conventional k=1..kmax estimator."""
    traces = windows.reshape(-1, windows.shape[-1])
    n = traces.shape[1]
    lengths = []
    valid_k = []
    for k in range(1, kmax + 1):
        by_m = []
        for m in range(k):
            indices = np.arange(m, n, k)
            intervals = len(indices) - 1
            if intervals < 1:
                continue
            variation = np.abs(np.diff(traces[:, indices], axis=1)).sum(axis=1)
            by_m.append(variation * (n - 1) / (intervals * k * k))
        if by_m:
            lengths.append(np.mean(by_m, axis=0))
            valid_k.append(k)
    log_k = np.log(1.0 / np.asarray(valid_k, dtype=float))
    log_l = np.log(np.maximum(np.stack(lengths, axis=1), EPS))
    centered = log_k - log_k.mean()
    slopes = ((log_l - log_l.mean(axis=1, keepdims=True)) * centered).sum(axis=1)
    slopes /= np.sum(centered**2)
    return slopes.reshape(windows.shape[:2])


def detrended_fluctuation(
    windows: np.ndarray, min_scale: int = 4, max_scale_fraction: float = 0.10, n_scales: int = 10
) -> np.ndarray:
    """First-order DFA exponent, vectorized over windows and channels."""
    traces = windows.reshape(-1, windows.shape[-1])
    profile = np.cumsum(traces - traces.mean(axis=1, keepdims=True), axis=1)
    max_scale = max(min_scale + 1, int(traces.shape[1] * max_scale_fraction))
    scales = np.unique(
        np.floor(np.logspace(np.log10(min_scale), np.log10(max_scale), n_scales)).astype(int)
    )
    fluctuations = []
    used_scales = []
    for scale in scales:
        segments = traces.shape[1] // scale
        if segments < 2:
            continue
        values = profile[:, : segments * scale].reshape(len(traces), segments, scale)
        x = np.arange(scale, dtype=float)
        xc = x - x.mean()
        slope = np.sum(values * xc, axis=-1) / np.sum(xc**2)
        intercept = values.mean(axis=-1) - slope * x.mean()
        trend = slope[..., None] * x + intercept[..., None]
        fluctuations.append(np.sqrt(np.mean((values - trend) ** 2, axis=(1, 2))))
        used_scales.append(scale)
    log_s = np.log(np.asarray(used_scales, dtype=float))
    log_f = np.log(np.maximum(np.stack(fluctuations, axis=1), EPS))
    centered = log_s - log_s.mean()
    slopes = ((log_f - log_f.mean(axis=1, keepdims=True)) * centered).sum(axis=1)
    slopes /= np.sum(centered**2)
    return slopes.reshape(windows.shape[:2])


def extract_feature(windows: np.ndarray, name: str, settings: dict) -> tuple[np.ndarray, list[str]]:
    channels = settings["channels"]
    params = settings["features"]
    if name == "svd_entropy":
        values = svd_entropy(
            windows, params["svd_order"], params["svd_delay"], params["svd_normalize"]
        )
        names = [f"svd_entropy__{ch}" for ch in channels]
    elif name == "hfd":
        values = higuchi_fd(windows, params["hfd_kmax"])
        names = [f"hfd__{ch}" for ch in channels]
    elif name == "zcr":
        values = zero_crossing_rate(windows)
        names = [f"zcr__{ch}" for ch in channels]
    elif name == "dfa":
        values = detrended_fluctuation(
            windows,
            params["dfa_min_scale"],
            params["dfa_max_scale_fraction"],
            params["dfa_n_scales"],
        )
        names = [f"dfa__{ch}" for ch in channels]
    elif name == "hjorth":
        mobility, complexity = hjorth_parameters(windows)
        values = np.concatenate([mobility, complexity], axis=1)
        names = [f"hjorth_mobility__{ch}" for ch in channels] + [
            f"hjorth_complexity__{ch}" for ch in channels
        ]
    else:
        raise ValueError(f"Unknown feature: {name}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite {name} features")
    return values.astype(np.float32), names


def feature_column_names(name: str, channels: list[str]) -> list[str]:
    if name in {"svd_entropy", "hfd", "zcr", "dfa"}:
        return [f"{name}__{channel}" for channel in channels]
    if name == "hjorth":
        return [f"hjorth_mobility__{channel}" for channel in channels] + [
            f"hjorth_complexity__{channel}" for channel in channels
        ]
    raise ValueError(f"Unknown feature: {name}")


def cache_path(config: dict, overlap: float, feature: str) -> Path:
    return Path(config["paths"]["cache_dir"]) / f"{feature}_overlap-{int(overlap * 100):02d}.npz"


def build_feature_caches(config: dict, subject_limit_per_class: int | None = None) -> None:
    table = load_participants(config)
    fs = int(config["signal"]["sampling_rate_hz"])
    window = int(round(config["signal"]["window_seconds"] * fs))
    cache_dir = Path(config["paths"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    settings = {"channels": config["signal"]["channels"], "features": config["features"]}
    for overlap in (float(x) for x in config["signal"]["overlaps"]):
        stores = {name: [] for name in config["features"]["names"]}
        subjects: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        starts_all: list[np.ndarray] = []
        for subject, label in selected_subjects(table, subject_limit_per_class):
            print(f"extract overlap={overlap:.2f} subject={subject}", flush=True)
            signal = load_subject_signal(config, subject)
            for starts, windows in iter_windows(
                signal, window, overlap, int(config["features"]["chunk_windows"])
            ):
                for name in stores:
                    values, _ = extract_feature(windows, name, settings)
                    stores[name].append(values)
                subjects.append(np.repeat(subject, len(starts)))
                labels.append(np.full(len(starts), label, dtype=np.int8))
                starts_all.append(starts)
        subject_array = np.concatenate(subjects)
        label_array = np.concatenate(labels)
        start_array = np.concatenate(starts_all)
        for name, blocks in stores.items():
            feature_names = feature_column_names(name, config["signal"]["channels"])
            output = cache_path(config, overlap, name)
            np.savez_compressed(
                output,
                X=np.concatenate(blocks),
                y=label_array,
                subject=subject_array,
                start_sample=start_array,
                feature_names=np.asarray(feature_names),
                overlap=np.asarray(overlap),
                fs=np.asarray(fs),
            )
            print(f"wrote {output}", flush=True)


def load_cache(config: dict, overlap: float, feature: str) -> dict[str, np.ndarray]:
    path = cache_path(config, overlap, feature)
    if not path.is_file():
        raise FileNotFoundError(f"Run `lal2024 extract` first: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy import signal


EPS = np.finfo(np.float64).eps


def nearest_spd(matrix: np.ndarray, epsilon: float = 1e-10) -> np.ndarray:
    """Higham nearest-SPD projection with a final strict-PD eigenvalue floor."""
    array = np.asarray(matrix, dtype=np.float64)
    symmetric = (array + array.T) / 2.0
    _, singular, vh = np.linalg.svd(symmetric)
    polar = (vh.T * singular) @ vh
    projected = (symmetric + polar) / 2.0
    projected = (projected + projected.T) / 2.0
    # A relative floor is essential: covariance values are in V^2 and can be
    # around 1e-12, whereas normalized connectivity has a unit diagonal.
    scale = max(float(np.max(np.abs(np.diag(projected)))), np.finfo(np.float64).tiny)
    floor = float(epsilon) * scale
    minimum = float(np.linalg.eigvalsh(projected)[0])
    if minimum < floor:
        projected += np.eye(projected.shape[0]) * (floor - minimum)
    return (projected + projected.T) / 2.0


def nearest_spd_batch(matrices: np.ndarray, epsilon: float = 1e-10) -> np.ndarray:
    return np.stack([nearest_spd(matrix, epsilon) for matrix in matrices])


def regularize_spd_batch(matrices: np.ndarray, relative_floor: float) -> np.ndarray:
    """Return float64 SPD matrices with a bounded spectral condition number.

    Cached matrices are float32 to control disk use.  A mathematically positive
    matrix can nevertheless acquire a negative eigenvalue inside pyRiemann's
    matrix logarithm when its smallest eigenvalue is close to float32 precision.
    The evaluation boundary is therefore the right place to restore float64 and
    apply an explicit, configurable eigenvalue floor relative to lambda_max.
    """
    array = np.asarray(matrices, dtype=np.float64)
    if array.ndim != 3 or array.shape[1] != array.shape[2]:
        raise ValueError("matrices must have shape observations x channels x channels")
    if not np.isfinite(array).all():
        raise ValueError("Non-finite connectivity matrix at evaluation boundary")
    if not 0 < float(relative_floor) < 1:
        raise ValueError("relative_floor must be between 0 and 1")
    symmetric = (array + array.transpose(0, 2, 1)) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    maximum = np.maximum(eigenvalues[:, -1], np.finfo(np.float64).tiny)
    floor = float(relative_floor) * maximum
    clipped = np.maximum(eigenvalues, floor[:, None])
    repaired = (eigenvectors * clipped[:, None, :]) @ eigenvectors.transpose(0, 2, 1)
    return (repaired + repaired.transpose(0, 2, 1)) / 2.0


def _covariance(epochs: np.ndarray) -> np.ndarray:
    centered = epochs - epochs.mean(axis=-1, keepdims=True)
    return centered @ centered.transpose(0, 2, 1) / max(epochs.shape[-1] - 1, 1)


def _normalize_covariance(covariance: np.ndarray) -> np.ndarray:
    variance = np.diagonal(covariance, axis1=1, axis2=2)
    denominator = np.sqrt(np.maximum(variance[:, :, None] * variance[:, None, :], EPS))
    return covariance / denominator


def _cross_covariance(epochs: np.ndarray, normalized: bool) -> np.ndarray:
    n_epochs, n_channels, n_samples = epochs.shape
    centered = epochs - epochs.mean(axis=-1, keepdims=True)
    output = np.empty((n_epochs, n_channels, n_channels), dtype=np.float64)
    variance = np.var(centered, axis=-1)
    for epoch in range(n_epochs):
        for first in range(n_channels):
            output[epoch, first, first] = variance[epoch, first]
            for second in range(first + 1, n_channels):
                values = signal.correlate(
                    centered[epoch, first], centered[epoch, second], mode="full", method="fft"
                ) / n_samples
                value = float(values[np.argmax(np.abs(values))])
                output[epoch, first, second] = output[epoch, second, first] = value
    if normalized:
        denominator = np.sqrt(np.maximum(variance[:, :, None] * variance[:, None, :], EPS))
        output = output / denominator
        diagonal = np.arange(n_channels)
        output[:, diagonal, diagonal] = 1.0
    return output


def _spectral(epochs: np.ndarray, fs: float, low: float, high: float, config: dict) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(int(config["welch_nperseg"]), epochs.shape[-1])
    noverlap = int(round(nperseg * float(config["welch_overlap"])))
    frequencies, _, z = signal.stft(
        epochs,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
        axis=-1,
    )
    keep = (frequencies >= low) & (frequencies <= high)
    z = z[:, :, keep, :]
    # Welch cross-spectrum: epochs x channels x channels x frequencies.
    cross = np.einsum("ecft,edft->ecdft", z, z.conj(), optimize=True).mean(axis=-1)
    power = np.real(np.diagonal(cross, axis1=1, axis2=2)).transpose(0, 2, 1)
    csd = np.abs(cross).mean(axis=-1)
    denominator = np.maximum(power[:, :, None, :] * power[:, None, :, :], EPS)
    coherence = (np.abs(cross) ** 2 / denominator).mean(axis=-1)
    return csd, coherence


def freedman_diaconis_edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]
    if len(finite) < 2 or np.ptp(finite) == 0:
        center = float(finite[0]) if len(finite) else 0.0
        return np.asarray([center - 0.5, center + 0.5])
    q25, q75 = np.percentile(finite, [25, 75])
    width = 2.0 * (q75 - q25) / np.cbrt(len(finite))
    bins = int(np.ceil(np.ptp(finite) / width)) if width > 0 else int(np.sqrt(len(finite)))
    bins = int(np.clip(bins, 2, 256))
    return np.linspace(float(finite.min()), float(finite.max()), bins + 1)


def _entropy(probability: np.ndarray) -> float:
    nonzero = probability[probability > 0]
    return float(-np.sum(nonzero * np.log(nonzero)))


def _information(epochs: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_epochs, n_channels, _ = epochs.shape
    mutual = np.empty((n_epochs, n_channels, n_channels), dtype=np.float64)
    ecc = np.empty_like(mutual)
    for epoch in range(n_epochs):
        entropies = np.empty(n_channels, dtype=np.float64)
        for channel in range(n_channels):
            counts = np.histogram(epochs[epoch, channel], bins=edges)[0]
            entropies[channel] = _entropy(counts / max(counts.sum(), 1))
            mutual[epoch, channel, channel] = entropies[channel]
            ecc[epoch, channel, channel] = 1.0
        for first in range(n_channels):
            for second in range(first + 1, n_channels):
                counts = np.histogram2d(
                    epochs[epoch, first], epochs[epoch, second], bins=(edges, edges)
                )[0]
                joint = _entropy(counts / max(counts.sum(), 1))
                value = entropies[first] + entropies[second] - joint
                mutual[epoch, first, second] = mutual[epoch, second, first] = value
                denominator = np.sqrt(max(entropies[first] * entropies[second], EPS))
                ecc[epoch, first, second] = ecc[epoch, second, first] = value / denominator
    return mutual, ecc


def _analytic(epochs: np.ndarray) -> dict[str, np.ndarray]:
    analytic = signal.hilbert(epochs, axis=-1)
    amplitude = np.abs(analytic)
    envelope_covariance = _covariance(amplitude)
    unit_phase = analytic / np.maximum(amplitude, EPS)
    plv = np.abs(unit_phase @ unit_phase.conj().transpose(0, 2, 1)) / epochs.shape[-1]
    numerator = np.abs(analytic @ analytic.conj().transpose(0, 2, 1))
    denominator = np.maximum(amplitude @ amplitude.transpose(0, 2, 1), EPS)
    return {
        "amplitude_envelope_covariance": envelope_covariance,
        "amplitude_envelope_correlation": _normalize_covariance(envelope_covariance),
        "plv": plv,
        "wplv": numerator / denominator,
    }


def bandpass_epochs(epochs: np.ndarray, fs: float, band: Iterable[float], order: int = 4) -> np.ndarray:
    low, high = (float(value) for value in band)
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(epochs, dtype=np.float64), axis=-1)


def connectivity_matrices(
    epochs: np.ndarray,
    metric: str,
    fs: float,
    band: Iterable[float],
    settings: dict,
    histogram_edges: np.ndarray | None = None,
) -> np.ndarray:
    """Calculate one 19x19 matrix per epoch and project it to strict SPD."""
    return connectivity_matrices_many(
        epochs, [metric], fs, band, settings, histogram_edges=histogram_edges
    )[metric]


def connectivity_matrices_many(
    epochs: np.ndarray,
    metrics: Iterable[str],
    fs: float,
    band: Iterable[float],
    settings: dict,
    histogram_edges: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Calculate several metrics while sharing expensive intermediate transforms."""
    epochs = np.asarray(epochs, dtype=np.float64)
    if epochs.ndim != 3:
        raise ValueError("epochs must have shape epochs x channels x samples")
    requested = list(dict.fromkeys(metrics))
    allowed = {
        "covariance", "correlation", "cross_covariance", "cross_correlation", "csd",
        "coherence", "mutual_information", "entropy_correlation",
        "amplitude_envelope_covariance", "amplitude_envelope_correlation", "plv", "wplv",
    }
    unknown = set(requested) - allowed
    if unknown:
        raise ValueError(f"Unknown connectivity metrics: {sorted(unknown)}")
    raw: dict[str, np.ndarray] = {}
    if set(requested) & {"covariance", "correlation"}:
        covariance = _covariance(epochs)
        raw["covariance"] = covariance
        raw["correlation"] = _normalize_covariance(covariance)
    if set(requested) & {"cross_covariance", "cross_correlation"}:
        cross_covariance = _cross_covariance(epochs, normalized=False)
        raw["cross_covariance"] = cross_covariance
        diagonal = np.diagonal(cross_covariance, axis1=1, axis2=2)
        denominator = np.sqrt(np.maximum(diagonal[:, :, None] * diagonal[:, None, :], EPS))
        cross_correlation = cross_covariance / denominator
        index = np.arange(epochs.shape[1])
        cross_correlation[:, index, index] = 1.0
        raw["cross_correlation"] = cross_correlation
    if set(requested) & {"csd", "coherence"}:
        raw["csd"], raw["coherence"] = _spectral(
            epochs, fs, *[float(x) for x in band], settings
        )
    if set(requested) & {"mutual_information", "entropy_correlation"}:
        edges = freedman_diaconis_edges(epochs) if histogram_edges is None else histogram_edges
        raw["mutual_information"], raw["entropy_correlation"] = _information(epochs, edges)
    analytic_metrics = {
        "amplitude_envelope_covariance", "amplitude_envelope_correlation", "plv", "wplv"
    }
    if set(requested) & analytic_metrics:
        raw.update(_analytic(epochs))
    # The cache is float32, so a smaller relative floor can vanish on casting.
    relative_floor = max(
        float(settings["nearest_spd_epsilon"]), 10.0 * float(np.finfo(np.float32).eps)
    )
    output = {}
    for metric in requested:
        if not np.isfinite(raw[metric]).all():
            raise ValueError(f"Non-finite values in {metric}")
        output[metric] = nearest_spd_batch(raw[metric], relative_floor).astype(np.float32)
    return output


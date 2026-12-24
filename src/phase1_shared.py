"""Small leakage-safe utilities shared by the current Phase 1 pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
try:
    from pyriemann.geometry.mean import mean_riemann
except ImportError:  # pyriemann < 0.7
    from pyriemann.utils.mean import mean_riemann
from sklearn.metrics import balanced_accuracy_score


def usable_interval(
    events_path: Path | None, duration_seconds: float, settling_seconds: float
) -> tuple[float, float]:
    """Return the valid recording interval after boundaries, breaks and settling."""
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


def select_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    default_threshold: float = 0.5,
) -> tuple[float, float]:
    """Select a balanced-accuracy threshold, preferring the closest to 0.5."""
    unique = np.unique(np.asarray(probabilities, dtype=float))
    candidates = np.unique(
        np.concatenate(
            ([default_threshold], unique, np.nextafter(unique, np.inf), [-np.inf, np.inf])
        )
    )
    scores = np.asarray(
        [balanced_accuracy_score(labels, probabilities >= value) for value in candidates]
    )
    best_score = float(scores.max())
    tied = candidates[np.isclose(scores, best_score, rtol=0.0, atol=1e-12)]
    threshold = min(tied, key=lambda value: (abs(value - default_threshold), value))
    return float(threshold), best_score


def _spd_power(matrix: np.ndarray, exponent: float) -> np.ndarray:
    matrix = (matrix + matrix.T) * 0.5
    values, vectors = np.linalg.eigh(matrix)
    floor = max(float(values[-1]) * 1e-12, np.finfo(float).tiny)
    if values[-1] <= 0:
        raise ValueError("Expected a positive-definite matrix")
    result = (vectors * np.power(np.maximum(values, floor), exponent)) @ vectors.T
    return (result + result.T) * 0.5


def _batch_log(matrices: np.ndarray) -> np.ndarray:
    matrices = (matrices + np.swapaxes(matrices, -1, -2)) * 0.5
    values, vectors = np.linalg.eigh(matrices)
    if np.any(values[..., -1] <= 0):
        raise ValueError("Expected positive-definite covariance matrices")
    floor = np.maximum(values[..., -1:] * 1e-12, np.finfo(float).tiny)
    result = (vectors * np.log(np.maximum(values, floor))[..., None, :]) @ np.swapaxes(
        vectors, -1, -2
    )
    return (result + np.swapaxes(result, -1, -2)) * 0.5


def fit_geometry_reference(
    subject_covariances: Sequence[np.ndarray],
    geometry: str,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit band-wise geometry references using training subjects only."""
    if not subject_covariances:
        raise ValueError("Cannot fit a geometry reference without training subjects")
    subject_means = np.stack([cov.mean(axis=0) for cov in subject_covariances])
    references, diagnostics = [], []
    for band in range(subject_means.shape[1]):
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
            inverse_root = _spd_power(reference, -0.5)
            whitened = np.einsum(
                "ij,njk,kl->nil", inverse_root, training_matrices, inverse_root, optimize=True
            )
            residual = float(np.linalg.norm(_batch_log(whitened).mean(axis=0), ord="fro"))
            reference_kind = "affine_invariant_frechet_mean"
            reference_minimum = float(np.linalg.eigvalsh(reference)[0])
        elif geometry == "logeuclidean":
            reference = _batch_log(training_matrices).mean(axis=0)
            residual = None
            reference_kind = "mean_matrix_log_of_subject_pooled_covariances"
            reference_minimum = float(np.linalg.eigvalsh(training_matrices.mean(axis=0))[0])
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
                "reference_min_eigenvalue": reference_minimum,
                "airm_tangent_residual": residual,
                "airm_converged": bool(
                    geometry != "airm"
                    or residual <= float(config.get("airm_tolerance", 1e-7)) * 10
                ),
            }
        )
    return np.stack(references), {"geometry": geometry, "bands": diagnostics}


def transform_epochs(
    covariances: np.ndarray, geometry: str, references: np.ndarray
) -> np.ndarray:
    """Map epoch/band covariance matrices using already-fitted references."""
    n_epochs, n_bands, n_channels, _ = covariances.shape
    rows, columns = np.triu_indices(n_channels)
    blocks = []
    for band in range(n_bands):
        matrices = covariances[:, band]
        if geometry == "airm":
            inverse_root = _spd_power(references[band], -0.5)
            mapped = _batch_log(
                np.einsum(
                    "ij,njk,kl->nil", inverse_root, matrices, inverse_root, optimize=True
                )
            )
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

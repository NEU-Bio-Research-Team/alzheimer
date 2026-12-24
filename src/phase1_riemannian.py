"""Leakage-safe Riemannian representations and classifiers for Phase 1 P1.4."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from pyriemann.classification import FgMDM
from pyriemann.tangentspace import TangentSpace
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CovarianceBlocks = Sequence[np.ndarray]


def validate_covariance_blocks(blocks: CovarianceBlocks, n_subjects: int) -> None:
    if not blocks:
        raise ValueError("At least one covariance block is required")
    for block in blocks:
        if block.ndim != 3 or block.shape[0] != n_subjects or block.shape[1] != block.shape[2]:
            raise ValueError("Each covariance block must have shape subjects x channels x channels")
        eigenvalues = np.linalg.eigvalsh(block)
        if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
            raise ValueError("Covariance blocks must be finite and positive definite")


def tangent_features(
    train_blocks: CovarianceBlocks, evaluation_blocks: CovarianceBlocks
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one train-only AIRM tangent reference per covariance block."""
    if len(train_blocks) != len(evaluation_blocks):
        raise ValueError("Train and evaluation covariance block counts differ")
    train_parts, evaluation_parts = [], []
    for train, evaluation in zip(train_blocks, evaluation_blocks):
        transformer = TangentSpace(metric="riemann")
        train_parts.append(transformer.fit_transform(train))
        evaluation_parts.append(transformer.transform(evaluation))
    return np.concatenate(train_parts, axis=1), np.concatenate(evaluation_parts, axis=1)


def fit_flat_svm(
    train_x: np.ndarray, train_y: np.ndarray, c_value: float, seed: int
) -> object:
    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="linear",
            C=float(c_value),
            class_weight="balanced",
            probability=True,
            random_state=int(seed),
        ),
    )
    model.fit(train_x, train_y)
    return model


def aligned_probabilities(model: object, x: np.ndarray, classes=(0, 1, 2)) -> np.ndarray:
    raw = np.asarray(model.predict_proba(x), dtype=float)
    output = np.zeros((len(x), len(classes)), dtype=float)
    fitted_classes = np.asarray(model.classes_, dtype=int)
    for source, label in enumerate(fitted_classes):
        output[:, list(classes).index(int(label))] = raw[:, source]
    return output


def fgmdm_probabilities(
    train_blocks: CovarianceBlocks,
    train_y: np.ndarray,
    evaluation_blocks: CovarianceBlocks,
    classes=(0, 1, 2),
) -> np.ndarray:
    """Average block-wise FgMDM posteriors; every model sees training subjects only."""
    probabilities = []
    for train, evaluation in zip(train_blocks, evaluation_blocks):
        model = FgMDM(metric="riemann", tsupdate=False, n_jobs=1)
        model.fit(train, train_y)
        raw = np.asarray(model.predict_proba(evaluation), dtype=float)
        aligned = np.zeros((len(evaluation), len(classes)), dtype=float)
        for source, label in enumerate(np.asarray(model.classes_, dtype=int)):
            aligned[:, list(classes).index(int(label))] = raw[:, source]
        probabilities.append(aligned)
    result = np.mean(probabilities, axis=0)
    return result / result.sum(axis=1, keepdims=True)


def hierarchical_probabilities(
    train_x: np.ndarray,
    train_y: np.ndarray,
    evaluation_x: np.ndarray,
    c_value: float,
    seed: int,
) -> np.ndarray:
    """Soft HC-vs-disease then AD-vs-FTD probabilities in AD/FTD/HC order."""
    disease = (train_y != 2).astype(int)
    stage_one = fit_flat_svm(train_x, disease, c_value, seed)
    p_disease = aligned_probabilities(stage_one, evaluation_x, classes=(0, 1))[:, 1]
    disease_mask = train_y != 2
    stage_two = fit_flat_svm(
        train_x[disease_mask], train_y[disease_mask], c_value, seed + 1
    )
    conditional = aligned_probabilities(stage_two, evaluation_x, classes=(0, 1))
    probabilities = np.column_stack(
        [p_disease * conditional[:, 0], p_disease * conditional[:, 1], 1.0 - p_disease]
    )
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def predictions_from_probabilities(probabilities: np.ndarray) -> np.ndarray:
    return np.asarray((0, 1, 2), dtype=int)[np.argmax(probabilities, axis=1)]


def score_probabilities(labels: np.ndarray, probabilities: np.ndarray) -> float:
    return float(balanced_accuracy_score(labels, predictions_from_probabilities(probabilities)))

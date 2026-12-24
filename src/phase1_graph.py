"""Regional wPLI graph construction, topology and reliability helpers."""

from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr


REGIONS = ("frontal", "central", "temporal", "parietal", "occipital")
BANDS = ("delta", "theta", "alpha", "beta")


def regional_connectivity_matrices(
    values: np.ndarray, names: Sequence[str]
) -> tuple[np.ndarray, int]:
    values = np.asarray(values, dtype=float)
    if len(values) != len(names):
        raise ValueError("Connectivity values and names differ in length")
    matrices = np.zeros((len(BANDS), len(REGIONS), len(REGIONS)), dtype=float)
    missing = 0
    positions = {region: index for index, region in enumerate(REGIONS)}
    bands = {band: index for index, band in enumerate(BANDS)}
    for value, name in zip(values, names):
        prefix = "dwpli2_debiased_"
        if not str(name).startswith(prefix):
            raise ValueError(f"Unexpected connectivity feature name: {name}")
        suffix = str(name)[len(prefix):]
        band = next((candidate for candidate in BANDS if suffix.startswith(candidate + "_")), None)
        if band is None:
            raise ValueError(f"Cannot parse connectivity band: {name}")
        pair = suffix[len(band) + 1 :]
        first = next((region for region in REGIONS if pair.startswith(region + "_")), None)
        if first is None:
            raise ValueError(f"Cannot parse first region: {name}")
        second = pair[len(first) + 1 :]
        if second not in positions:
            raise ValueError(f"Cannot parse second region: {name}")
        if first == second:
            continue
        if not np.isfinite(value):
            missing += 1
            value = 0.0
        weight = float(np.clip(value, 0.0, 1.0))
        i, j = positions[first], positions[second]
        matrices[bands[band], i, j] = matrices[bands[band], j, i] = weight
    return matrices, missing


def weighted_global_efficiency(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    distances = np.full_like(weights, np.inf)
    positive = weights > 0
    distances[positive] = 1.0 / weights[positive]
    np.fill_diagonal(distances, 0.0)
    paths = shortest_path(distances, directed=False, unweighted=False)
    n = len(weights)
    off_diagonal = ~np.eye(n, dtype=bool)
    inverse = np.zeros_like(paths)
    finite = np.isfinite(paths) & (paths > 0) & off_diagonal
    inverse[finite] = 1.0 / paths[finite]
    return float(inverse[off_diagonal].sum() / (n * (n - 1)))


def weighted_clustering(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    maximum = float(np.max(weights))
    if maximum <= 0:
        return 0.0
    normalized = weights / maximum
    coefficients = []
    for node in range(len(weights)):
        neighbors = np.flatnonzero(normalized[node] > 0)
        degree = len(neighbors)
        if degree < 2:
            coefficients.append(0.0)
            continue
        triangles = 0.0
        for first, second in combinations(neighbors.tolist(), 2):
            triangles += (
                normalized[node, first]
                * normalized[node, second]
                * normalized[first, second]
            ) ** (1.0 / 3.0)
        coefficients.append(2.0 * triangles / (degree * (degree - 1)))
    return float(np.mean(coefficients))


def graph_features(
    connectivity: np.ndarray, names: Sequence[str]
) -> tuple[np.ndarray, tuple[str, ...], dict[str, float]]:
    matrices, missing_edges = regional_connectivity_matrices(connectivity, names)
    values = []
    feature_names = []
    for band_index, band in enumerate(BANDS):
        matrix = matrices[band_index]
        values.extend(
            [weighted_global_efficiency(matrix), weighted_clustering(matrix)]
        )
        feature_names.extend(
            [f"global_efficiency_{band}", f"clustering_coefficient_{band}"]
        )
        strength = matrix.sum(axis=1) / (len(REGIONS) - 1)
        values.extend(strength.tolist())
        feature_names.extend(f"node_strength_{band}_{region}" for region in REGIONS)
    return (
        np.asarray(values, dtype=float),
        tuple(feature_names),
        {
            "missing_graph_edges": float(missing_edges),
            "missing_graph_feature_fraction": float(
                1.0 - np.isfinite(np.asarray(values)).mean()
            ),
        },
    )


def split_half_reliability(first: np.ndarray, second: np.ndarray) -> float:
    valid = np.isfinite(first) & np.isfinite(second)
    if valid.sum() < 3 or np.ptp(first[valid]) == 0 or np.ptp(second[valid]) == 0:
        return float("nan")
    return float(spearmanr(first[valid], second[valid]).statistic)

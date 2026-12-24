from __future__ import annotations

import hashlib

import networkx as nx
import numpy as np


def proportional_adjacency(weights: np.ndarray, density: float) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    n = len(weights)
    upper = np.triu_indices(n, 1)
    edge_count = int(round(float(density) * len(upper[0])))
    edge_count = int(np.clip(edge_count, 1, len(upper[0])))
    order = np.argsort(weights[upper], kind="stable")[-edge_count:]
    adjacency = np.zeros((n, n), dtype=np.int8)
    first, second = upper[0][order], upper[1][order]
    adjacency[first, second] = adjacency[second, first] = 1
    return adjacency


def nodal_metrics(adjacency: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    graph = nx.from_numpy_array(np.asarray(adjacency, dtype=int))
    n = graph.number_of_nodes()
    clustering = np.asarray([nx.clustering(graph, node) for node in range(n)], dtype=float)
    efficiency = np.zeros(n, dtype=float)
    for node, lengths in nx.all_pairs_shortest_path_length(graph):
        efficiency[node] = sum(1.0 / distance for target, distance in lengths.items() if target != node)
        efficiency[node] /= max(n - 1, 1)
    return clustering, efficiency


def degree_preserving_surrogate(adjacency: np.ndarray, swaps_per_edge: int, seed: int) -> np.ndarray:
    graph = nx.from_numpy_array(np.asarray(adjacency, dtype=int))
    edges = graph.number_of_edges()
    if edges < 2:
        return np.asarray(adjacency, dtype=np.int8).copy()
    requested = max(1, int(swaps_per_edge) * edges)
    try:
        nx.double_edge_swap(graph, nswap=requested, max_tries=max(100, requested * 20), seed=seed)
    except (nx.NetworkXAlgorithmError, nx.NetworkXError):
        pass
    return nx.to_numpy_array(graph, dtype=np.int8)


def normalized_graph_auc(
    wpli: np.ndarray,
    thresholds: list[float],
    surrogate_count: int,
    rewires_per_edge: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    normalized_clustering, normalized_efficiency = [], []
    zero_denominators = 0
    for threshold_index, threshold in enumerate(thresholds):
        empirical = proportional_adjacency(wpli, threshold)
        clustering, efficiency = nodal_metrics(empirical)
        surrogate_clustering, surrogate_efficiency = [], []
        for index in range(int(surrogate_count)):
            surrogate = degree_preserving_surrogate(
                empirical, rewires_per_edge, seed + threshold_index * 10000 + index
            )
            values = nodal_metrics(surrogate)
            surrogate_clustering.append(values[0])
            surrogate_efficiency.append(values[1])
        mean_c = np.mean(surrogate_clustering, axis=0)
        mean_e = np.mean(surrogate_efficiency, axis=0)
        zero_denominators += int(np.sum(mean_c == 0) + np.sum(mean_e == 0))
        normalized_clustering.append(
            np.divide(clustering, mean_c, out=np.zeros_like(clustering), where=mean_c > 0)
        )
        normalized_efficiency.append(
            np.divide(efficiency, mean_e, out=np.zeros_like(efficiency), where=mean_e > 0)
        )
    thresholds_array = np.asarray(thresholds, dtype=float)
    clustering_auc = np.trapezoid(np.asarray(normalized_clustering), thresholds_array, axis=0)
    efficiency_auc = np.trapezoid(np.asarray(normalized_efficiency), thresholds_array, axis=0)
    return clustering_auc, efficiency_auc, {"zero_surrogate_denominators": zero_denominators}


def stable_subject_seed(subject: str, base_seed: int) -> int:
    digest = hashlib.sha256(subject.encode()).digest()
    return (int.from_bytes(digest[:4], "little") + int(base_seed)) % (2**32 - 1)


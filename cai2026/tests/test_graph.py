import numpy as np

from cai2026.graph import degree_preserving_surrogate, nodal_metrics, proportional_adjacency


def test_proportional_threshold_and_surrogate_preserve_degree() -> None:
    rng = np.random.default_rng(1)
    weights = rng.uniform(size=(10, 10))
    weights = (weights + weights.T) / 2
    np.fill_diagonal(weights, 0)
    adjacency = proportional_adjacency(weights, 0.3)
    surrogate = degree_preserving_surrogate(adjacency, swaps_per_edge=2, seed=42)
    np.testing.assert_array_equal(adjacency.sum(axis=0), surrogate.sum(axis=0))


def test_nodal_metrics_handle_disconnected_graph() -> None:
    adjacency = np.zeros((4, 4), dtype=int)
    adjacency[0, 1] = adjacency[1, 0] = 1
    clustering, efficiency = nodal_metrics(adjacency)
    assert np.isfinite(clustering).all()
    assert np.isfinite(efficiency).all()
    assert efficiency[2] == 0


from __future__ import annotations

import numpy as np

from src.phase1_graph import weighted_clustering, weighted_global_efficiency


def test_complete_unit_graph_has_unit_efficiency_and_clustering():
    graph = np.ones((5, 5)) - np.eye(5)
    assert np.isclose(weighted_global_efficiency(graph), 1.0)
    assert np.isclose(weighted_clustering(graph), 1.0)


def test_disconnected_graph_metrics_are_finite():
    graph = np.zeros((5, 5))
    graph[0, 1] = graph[1, 0] = 0.5
    assert np.isfinite(weighted_global_efficiency(graph))
    assert np.isfinite(weighted_clustering(graph))

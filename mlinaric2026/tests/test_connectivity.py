import numpy as np

from mlinaric2026.connectivity import (
    bandpass_epochs,
    connectivity_matrices,
    freedman_diaconis_edges,
    nearest_spd,
    regularize_spd_batch,
)


SETTINGS = {
    "welch_nperseg": 100,
    "welch_overlap": 0.5,
    "nearest_spd_epsilon": 1e-10,
}


def test_nearest_spd_repairs_indefinite_symmetric_matrix() -> None:
    matrix = np.asarray([[1.0, 2.0], [2.0, 1.0]])
    repaired = nearest_spd(matrix)
    np.testing.assert_allclose(repaired, repaired.T)
    assert np.linalg.eigvalsh(repaired).min() > 0


def test_evaluation_regularization_stabilizes_float32_matrix_logarithm() -> None:
    rng = np.random.default_rng(19)
    basis, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    eigenvalues = np.asarray([1.0, 0.2, 0.03, 1e-5, 3e-8, 1e-9])
    near_singular = (basis * eigenvalues) @ basis.T
    repaired = regularize_spd_batch(near_singular.astype(np.float32)[None], 1e-6)[0]
    repaired_eigenvalues = np.linalg.eigvalsh(repaired)
    assert repaired.dtype == np.float64
    assert repaired_eigenvalues[0] > 0
    assert repaired_eigenvalues[-1] / repaired_eigenvalues[0] <= 1.000001e6
    assert np.isfinite(np.linalg.slogdet(repaired)[1])


def test_correlation_connectivity_is_spd_with_unit_like_diagonal() -> None:
    rng = np.random.default_rng(4)
    epochs = rng.normal(size=(3, 4, 500))
    matrices = connectivity_matrices(epochs, "correlation", 100.0, (1.0, 20.0), SETTINGS)
    assert matrices.shape == (3, 4, 4)
    assert np.linalg.eigvalsh(matrices).min() > 0
    np.testing.assert_allclose(np.diagonal(matrices, axis1=1, axis2=2), 1.0, atol=1e-5)


def test_analytic_metrics_are_finite_spd() -> None:
    time = np.arange(500) / 100.0
    first = np.sin(2 * np.pi * 8 * time)
    second = np.sin(2 * np.pi * 8 * time + 0.4)
    epochs = np.stack([first, second])[None, :, :]
    for metric in ("amplitude_envelope_correlation", "plv", "wplv"):
        matrix = connectivity_matrices(epochs, metric, 100.0, (4.0, 12.0), SETTINGS)[0]
        assert np.isfinite(matrix).all()
        assert np.linalg.eigvalsh(matrix).min() > 0


def test_spectral_and_information_metrics_have_expected_shape() -> None:
    rng = np.random.default_rng(8)
    epochs = bandpass_epochs(rng.normal(size=(2, 3, 500)), 100.0, (4.0, 12.0))
    edges = freedman_diaconis_edges(epochs)
    for metric in ("csd", "coherence", "mutual_information", "entropy_correlation"):
        matrices = connectivity_matrices(
            epochs, metric, 100.0, (4.0, 12.0), SETTINGS, histogram_edges=edges
        )
        assert matrices.shape == (2, 3, 3)
        assert np.linalg.eigvalsh(matrices).min() > 0


def test_cross_correlation_detects_shift_and_remains_symmetric() -> None:
    first = np.zeros(128)
    first[30:40] = 1.0
    second = np.roll(first, 7)
    epochs = np.stack([first, second])[None, :, :]
    matrix = connectivity_matrices(
        epochs, "cross_correlation", 100.0, (1.0, 20.0), SETTINGS
    )[0]
    np.testing.assert_allclose(matrix, matrix.T)
    assert matrix[0, 1] > 0.9


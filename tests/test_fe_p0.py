import numpy as np
import pytest
from pyriemann.geometry.tangentspace import tangent_space

from src.fe_p0 import correlation, representation
from src.phase0_preproc import zero_sum_basis


@pytest.mark.parametrize("dimension", [18, 19])
def test_representation_dimensions(dimension):
    covariance = np.diag(np.linspace(1, 3, dimension))
    means = {"example": np.stack([covariance] * 4)}
    epochs = {"example": np.repeat(means["example"][:, None], 5, axis=1)}
    dimensions = {"L0": dimension, "L1": dimension, "L1+R": dimension * (dimension + 1) // 2}
    if dimension == 18:
        dimensions.update({"L0s": 19, "L1s": 19, "L1s+Rs": 190})
    for branch, size in dimensions.items():
        tangent, extra = representation(branch, means, epochs, zero_sum_basis())
        assert tangent is None
        assert extra["example"].shape == (4 * size,)
    for branch in ("L4", "L5", "L2x"):
        tangent, extra = representation(branch, means, epochs)
        assert extra is None
        assert tangent["example"].shape == (4, dimension, dimension)


def test_correlation_and_log_diagonal():
    rho = 0.6
    cov = np.array([[4, 6 * rho], [6 * rho, 9]])
    corr = correlation(cov)
    assert np.linalg.eigvalsh(corr).min() > 0
    np.testing.assert_array_equal(corr.diagonal(), np.ones(2))
    assert abs(corr[0, 1]) < 1
    vector = tangent_space(corr[None], np.eye(2), metric="riemann")[0]
    assert vector[0] == pytest.approx(0.5 * np.log(1 - rho**2))


def test_electrode_covariance_is_zero_sum():
    basis = zero_sum_basis()
    covariance = basis @ np.diag(np.arange(1., 19.)) @ basis.T
    np.testing.assert_allclose(covariance.sum(axis=1), 0, atol=1e-14)


def test_b0_feature_fits_receive_training_subjects_only(monkeypatch):
    from src import phase0_b0

    labels = dict(zip("abcdef", (0, 1, 0, 1, 0, 1), strict=True))
    extra = {key: np.array([i, i**2]) for i, key in enumerate(labels)}
    outer = {"repeat": 0, "fold": 0, "train": list("abcd"), "test": list("ef"),
             "inner": [{"train": list("ab"), "test": list("cd")},
                       {"train": list("cd"), "test": list("ab")}]}
    fitted = []
    original = phase0_b0.fit_features

    def record(training, features):
        fitted.append(features[:, 0].tolist())
        return original(training, features)

    monkeypatch.setattr(phase0_b0, "fit_features", record)
    phase0_b0.evaluate(None, labels, [outer], [0.1], 11, diagnostics=True, extra=extra)
    assert fitted == [[0, 1], [2, 3], [0, 1, 2, 3]]


def test_scm_reconstruction_and_oas_match_sklearn():
    from sklearn.covariance import LedoitWolf, OAS, empirical_covariance

    from scripts.run_fe_p0 import recover_covariances

    rng = np.random.default_rng(11)
    observations = rng.standard_normal((1000, 5)) * np.arange(1., 6.)
    lw = LedoitWolf().fit(observations)
    recovered, oas, error = recover_covariances(lw.covariance_, np.asarray(lw.shrinkage_))
    np.testing.assert_allclose(recovered, empirical_covariance(observations), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(oas, OAS().fit(observations).covariance_, rtol=1e-13, atol=1e-14)
    assert error <= 1e-10

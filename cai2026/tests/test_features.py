import numpy as np

from cai2026.features import omega_complexity, ordinary_wpli, permutation_entropy, spectral_power


def test_permutation_entropy_is_normalized() -> None:
    constant = permutation_entropy(np.ones(100), order=3, delay=1)
    random = permutation_entropy(np.random.default_rng(2).normal(size=1000), order=3, delay=1)
    assert abs(constant) < 1e-12
    assert 0.8 < random <= 1.0


def test_omega_complexity_reflects_effective_rank() -> None:
    time = np.linspace(0, 10, 2000)
    synchronized = np.vstack([np.sin(time), np.sin(time), np.sin(time)])
    independent = np.random.default_rng(3).normal(size=(3, 2000))
    assert omega_complexity(synchronized) < omega_complexity(independent)


def test_ordinary_wpli_is_symmetric_and_bounded() -> None:
    rng = np.random.default_rng(4)
    epochs = rng.normal(size=(12, 4, 1000))
    matrix = ordinary_wpli(epochs, 500.0, (8.0, 13.0))
    np.testing.assert_allclose(matrix, matrix.T)
    assert np.all((matrix >= 0) & (matrix <= 1))


def test_welch_averages_epoch_estimates_without_crossing_boundaries() -> None:
    fs = 500.0
    time = np.arange(1000) / fs
    epochs = np.asarray([
        [np.sin(2 * np.pi * 10 * time)],
        [2 * np.sin(2 * np.pi * 10 * time)],
    ])
    settings = {"window": "hamming", "nperseg": 1000, "noverlap": 500, "n_fft": 1024}
    power = spectral_power(epochs, fs, {"alpha": [8.0, 13.0]}, settings, "absolute")
    single = [spectral_power(epoch, fs, {"alpha": [8.0, 13.0]}, settings, "absolute") for epoch in epochs]
    np.testing.assert_allclose(power, np.mean(single, axis=0))


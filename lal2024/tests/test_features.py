import numpy as np

from lal2024.features import (
    detrended_fluctuation,
    higuchi_fd,
    hjorth_parameters,
    iter_windows,
    svd_entropy,
    window_starts,
    zero_crossing_rate,
)


def test_window_counts_and_overlap() -> None:
    assert np.array_equal(window_starts(1500, 500, 0.5), [0, 250, 500, 750, 1000])
    assert len(window_starts(1500, 500, 0.9)) == 21
    signal = np.arange(2 * 1500, dtype=float).reshape(2, 1500)
    chunks = list(iter_windows(signal, 500, 0.5, chunk_windows=2))
    assert sum(len(starts) for starts, _ in chunks) == 5
    assert chunks[0][1].shape == (2, 2, 500)


def test_features_are_finite_and_have_channel_shape() -> None:
    rng = np.random.default_rng(7)
    windows = rng.normal(size=(3, 2, 500))
    assert svd_entropy(windows).shape == (3, 2)
    assert higuchi_fd(windows).shape == (3, 2)
    assert zero_crossing_rate(windows).shape == (3, 2)
    assert detrended_fluctuation(windows).shape == (3, 2)
    mobility, complexity = hjorth_parameters(windows)
    assert mobility.shape == complexity.shape == (3, 2)
    for values in (svd_entropy(windows), higuchi_fd(windows), zero_crossing_rate(windows),
                   detrended_fluctuation(windows), mobility, complexity):
        assert np.isfinite(values).all()


def test_zcr_known_alternating_signal() -> None:
    alternating = np.tile([1.0, -1.0], 250)[None, None, :]
    assert zero_crossing_rate(alternating)[0, 0] == 1.0


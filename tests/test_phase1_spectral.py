from __future__ import annotations

import numpy as np

from src.biology_guided import _validate_regions
from src.phase1_spectral import extract_spectral_variants


def test_spectral_e1_adds_ratios_contrasts_and_paf():
    rng = np.random.default_rng(7)
    epochs = rng.normal(size=(20, 10, 500))
    channels = [f"C{index}" for index in range(10)]
    regions = {
        "frontal": channels[0:2],
        "central": channels[2:4],
        "temporal": channels[4:6],
        "parietal": channels[6:8],
        "occipital": channels[8:10],
    }
    indices = _validate_regions(channels, regions)
    config = {
        "relative_power_total_band_hz": [1.0, 40.0],
        "bands_hz": {
            "delta": [1.0, 4.0],
            "theta": [4.0, 8.0],
            "alpha": [8.0, 13.0],
            "beta": [13.0, 30.0],
        },
        "alpha_peak_search_hz": [7.0, 13.0],
        "alpha_peak_min_prominence_ratio": 1.5,
    }
    variants = extract_spectral_variants(epochs, 100.0, config, indices)
    for representation in ("absolute", "relative", "log_relative"):
        assert variants.e0[representation].shape == (20,)
        assert variants.e1[representation].shape == (32,)
        assert len(variants.e1_names[representation]) == 32
        assert any("theta_alpha" in name for name in variants.e1_names[representation])
        assert any("frontal_minus_posterior" in name for name in variants.e1_names[representation])

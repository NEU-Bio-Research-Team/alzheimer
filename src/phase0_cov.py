"""Continuous filter bank and Ledoit-Wolf epoch covariance."""

import numpy as np
from mne.filter import filter_data
from sklearn.covariance import LedoitWolf

from src.phase0_io import GateError


def check_covariances(cov, tolerance):
    if not np.isfinite(cov).all() or not np.allclose(cov, cov.swapaxes(-1, -2), rtol=1e-12, atol=0):
        raise GateError("Covariance contains nonfinite values or is asymmetric")
    eig = np.linalg.eigvalsh(cov)
    invalid = (eig[..., 0] <= 0) | (eig[..., 0] <= tolerance * eig.mean(axis=-1))
    if np.any(invalid):
        raise GateError(f"Covariance failed relative SPD tolerance at {np.argwhere(invalid).tolist()}")
    return eig[..., -1] / eig[..., 0]


def filter_bank(projected, rate, samples, indices, bands, tolerance):
    covariances, shrinkages = [], []
    for low, high in bands.values():
        band = filter_data(projected, rate, low, high, phase="zero", verbose=False)
        estimates = [
            LedoitWolf().fit(band[:, index * samples:(index + 1) * samples].T)
            for index in indices
        ]
        covariances.append([item.covariance_ for item in estimates])
        shrinkages.append([item.shrinkage_ for item in estimates])
    covariances = np.asarray(covariances)
    return covariances, np.asarray(shrinkages), check_covariances(covariances, tolerance)

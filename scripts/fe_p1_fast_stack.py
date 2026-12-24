"""Log-Euclidean stack primitives with cached matrix logarithms."""

import numpy as np
from pyriemann.geometry.base import ddexpm, ddlogm, expm, logm
from pyriemann.geometry.tangentspace import upper, unupper
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def distinctiveness(logs, y, weights):
    means, within = [], []
    for label in (0, 1):
        mask = y == label
        mean = np.average(logs[mask], weights=weights[mask], axis=0)
        means.append(mean)
        distance = np.linalg.norm(logs[mask] - mean, axis=(-2, -1))
        within.append(np.average(distance, weights=weights[mask]))
    return float(np.linalg.norm(means[0] - means[1]) / max(sum(within), 1e-12))


def fgmdm(train_logs, y, weights, test_logs, floor):
    """Use the binary FGDA rank-one projection and equivalent log-domain SPD repair."""
    # Match TangentSpace's weighted Log-Euclidean reference and differential maps.
    reference = expm(np.average(train_logs, weights=weights, axis=0))
    center = logm(reference)
    tangent = upper(ddexpm(train_logs - center, center))
    lda = LinearDiscriminantAnalysis(n_components=1, solver="lsqr", shrinkage="auto").fit(tangent, y)
    direction = lda.coef_[0]
    inverse_norm = np.linalg.pinv(lda.coef_ @ lda.coef_.T)[0, 0]
    projected_direction = ddlogm(unupper(direction), reference)
    # The exponential differential is self-adjoint under the Frobenius product.
    test_direction = ddexpm(unupper(direction), center)
    test_coordinate = np.einsum("nij,ij->n", test_logs - center, test_direction)

    def repaired_log(coordinates):
        matrices = center + (coordinates * inverse_norm)[:, None, None] * projected_direction
        values, vectors = np.linalg.eigh(matrices)
        values = np.maximum(values, values[:, -1:] + np.log(floor))
        return (vectors * values[:, None, :]) @ vectors.swapaxes(-1, -2)

    filtered = repaired_log(tangent @ direction)
    means = [np.average(filtered[y == label], weights=weights[y == label], axis=0) for label in (0, 1)]
    test = repaired_log(test_coordinate)
    squared = np.column_stack([np.square(test - mean).sum(axis=(-2, -1)) for mean in means])
    return softmax(-squared, axis=1)[:, 1]

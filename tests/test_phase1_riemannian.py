import numpy as np

from src.phase1_riemannian import (
    hierarchical_probabilities,
    tangent_features,
    validate_covariance_blocks,
)


def _spd(seed, n=3):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n, n))
    return matrix @ matrix.T + np.eye(n)


def test_tangent_dimensions_and_train_only_reference():
    train = [np.stack([_spd(i) for i in range(9)])]
    evaluation = [np.stack([_spd(20 + i) for i in range(3)])]
    x_train, x_eval = tangent_features(train, evaluation)
    _, altered = tangent_features(train, [evaluation[0] * 50.0])
    assert x_train.shape == (9, 6)
    assert x_eval.shape == altered.shape == (3, 6)
    np.testing.assert_allclose(x_train, tangent_features(train, evaluation)[0])
    assert not np.allclose(x_eval, altered)


def test_hierarchical_probabilities_are_three_class_and_normalized():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(18, 5))
    y = np.repeat([0, 1, 2], 6)
    probabilities = hierarchical_probabilities(x, y, x[:4], 1.0, 42)
    assert probabilities.shape == (4, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert np.all(probabilities >= 0)


def test_covariance_validation_rejects_non_spd():
    valid = np.stack([_spd(i) for i in range(4)])
    validate_covariance_blocks([valid], 4)
    invalid = valid.copy()
    invalid[0, 0, 0] = -10
    try:
        validate_covariance_blocks([invalid], 4)
    except ValueError:
        pass
    else:
        raise AssertionError("non-SPD covariance was accepted")

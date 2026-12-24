import numpy as np
from pyriemann.geometry.base import logm

from scripts.fe_p1_fast_stack import fgmdm
from scripts.run_fe_p1 import evaluate_geometry, geometric_features


def test_binary_logeuclidean_fgmdm_matches_reference():
    from pyriemann.classification import MDM
    from pyriemann.tangentspace import FGDA

    rng = np.random.default_rng(12)
    raw = rng.normal(size=(50, 4, 4))
    x = raw @ raw.swapaxes(-1, -2) + 0.1 * np.eye(4)
    y = np.repeat([0, 1], 20)
    weights = np.linspace(0.5, 1.5, 40)
    transform = FGDA(metric="logeuclid")
    xtrain = transform.fit_transform(x[:40], y, sample_weight=weights)
    expected = MDM(metric="logeuclid").fit(xtrain, y, sample_weight=weights)
    np.testing.assert_allclose(
        fgmdm(logm(x[:40]), y, weights, logm(x[40:]), 1e-6),
        expected.predict_proba(transform.transform(x[40:]))[:, 1], atol=1e-10, rtol=0,
    )


def test_reference_is_fitted_from_training_only():
    values = {str(i): np.array([np.diag([i+1., i+2.])]) for i in range(4)}
    train, test = ["0", "1"], ["2", "3"]
    for metric in ("AIRM", "Log-Euclidean"):
        inputs = {k: logm(v) for k, v in values.items()} if metric == "Log-Euclidean" else values
        x, z, _ = geometric_features(inputs, train, test, metric)
        changed = {**inputs, **{k: inputs[k] * 2 for k in test}}
        x2, z2, _ = geometric_features(changed, train, test, metric)
        np.testing.assert_array_equal(x, x2)
        assert not np.allclose(z, z2)


def test_joint_selection_uses_smaller_C_on_tie():
    ids = list("abcdef")
    values = {key: np.zeros((1, 2, 2)) for key in ids}
    labels = dict(zip(ids, [0, 1, 0, 1, 0, 1], strict=True))
    fold = {"repeat": 0, "fold": 0, "train": ids[:4], "test": ids[4:],
            "inner": [{"train": ids[:2], "test": ids[2:4]}, {"train": ids[2:4], "test": ids[:2]}]}
    rows = evaluate_geometry({"LW": values, "0.05": values}, labels, [fold], [0.01, 1], 1, (0, 1), "Log-Euclidean")
    assert rows["selected"][0]["C"] == 0.01
    assert rows["selected"][0]["shrinkage"] == "LW"

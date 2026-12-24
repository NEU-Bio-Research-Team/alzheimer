import numpy as np

from scripts.report_fe_p2 import paired_ba
from scripts.run_fe_p2 import evaluate_branch, features, shrink


def test_difference_in_differences_uses_shared_subject_weights():
    base = {"repeat": 0, "fold": 0, "test_subjects": ["a", "b", "c", "d"], "y_true": [0, 0, 1, 1]}
    better = [{**base, "y_pred": [0, 0, 1, 1]}]
    worse = [{**base, "y_pred": [0, 1, 1, 0]}]
    identical = paired_ba((better, worse, better, worse), (1, -1, -1, 1), base["test_subjects"])
    assert identical["delta_ba"] == 0
    assert identical["interval_95"] == [0, 0]


def test_geometric_reference_and_scaler_use_train_only():
    values = {str(i): np.array([np.diag([i+1., i+2.])]) for i in range(4)}
    train, test = ["0", "1"], ["2", "3"]
    x, z = features(values, "airm", train, test)
    other = {key: value * (5 if key in test else 1) for key, value in values.items()}
    x2, z2 = features(other, "airm", train, test)
    np.testing.assert_array_equal(x, x2)
    assert not np.allclose(z, z2)


def test_selection_ties_choose_smallest_c():
    ids = list("abcdef")
    values = {key: np.zeros(2) for key in ids}
    labels = dict(zip(ids, [0, 1, 0, 1, 0, 1], strict=True))
    fold = {"repeat": 0, "fold": 0, "train": ids[:4], "test": ids[4:],
            "inner": [{"train": ids[:2], "test": ids[2:4]}, {"train": ids[2:4], "test": ids[:2]}]}
    result = evaluate_branch("static", values, labels, [fold], ("ba", "log_loss"))
    assert result["ba"][0]["C"] == result["log_loss"][0]["C"] == 1e-6


def test_shrinkage_identity_target_preserves_trace():
    values = np.array([np.diag([0.01, 0.1, 1.0])])
    regularized = shrink(values, 0.5)
    np.testing.assert_allclose(np.trace(values, axis1=-2, axis2=-1),
                               np.trace(regularized, axis1=-2, axis2=-1))
    assert np.linalg.eigvalsh(regularized).min() > np.linalg.eigvalsh(values).min()

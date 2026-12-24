import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.report_p2_5 import bootstrap_auc
from scripts.run_p2_5 import pack, split_manifest


def test_weighted_auc_matches_reference_with_ties():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([[.1, .5, .5, .8], [.4, .3, .9, .2]])
    weights = np.array([[1., 1., 1., 1.], [3., .5, 2., 10.]])
    expected = [np.mean([roc_auc_score(labels, p, sample_weight=w) for p in scores]) for w in weights]
    np.testing.assert_allclose(bootstrap_auc(labels, scores, weights), expected, rtol=0, atol=1e-15)


def test_packs_predictions_in_locked_subject_order():
    folds, labels, _ = split_manifest()
    split = folds[0]
    scores = {key: (.8 if labels[key] else .2) for key in reversed(split["test"])}
    row = pack(split, labels, scores)
    assert row["test_subjects"] == split["test"]
    assert row["y_pred"] == row["y_true"]

import numpy as np
import pandas as pd

from lal2024.evaluation import (
    aggregate_subject_probabilities,
    make_subject_split,
    subject_cv_splits,
    summarize_metrics,
)


def synthetic_windows():
    subjects = np.repeat([f"sub-{i:03d}" for i in range(40)], 3)
    labels_by_subject = np.asarray([0] * 20 + [1] * 20)
    labels = np.repeat(labels_by_subject, 3)
    return subjects, labels


def test_train_test_is_stratified_and_subject_disjoint() -> None:
    subjects, labels = synthetic_windows()
    split = make_subject_split(subjects, labels, seed=11, test_size=0.2)
    assert not (set(split.train_subjects) & set(split.test_subjects))
    assert len(split.train_subjects) == 32
    test_mask = np.isin(subjects, split.test_subjects)
    _, test_labels = np.unique(subjects[test_mask], return_index=True)
    # Four subjects from each class in the held-out set.
    selected_labels = labels[test_mask][test_labels]
    assert np.bincount(selected_labels).tolist() == [4, 4]


def test_cv_uses_requested_15_folds_when_possible() -> None:
    subjects, labels = synthetic_windows()
    split = make_subject_split(subjects, labels, seed=11, test_size=0.2)
    folds, iterator = subject_cv_splits(split.train_subjects, subjects, labels, 15, 11)
    assert folds == 15
    train_subject_array = np.asarray(split.train_subjects)
    for train_idx, valid_idx in iterator:
        assert not (set(train_subject_array[train_idx]) & set(train_subject_array[valid_idx]))


def test_cv_reduces_folds_to_minority_subject_count() -> None:
    subjects = np.repeat([f"s{i}" for i in range(12)], 2)
    labels = np.repeat([0] * 8 + [1] * 4, 2)
    folds, _ = subject_cv_splits(tuple(np.unique(subjects)), subjects, labels, 15, 1)
    assert folds == 4


def test_subject_probability_is_mean_of_windows() -> None:
    frame = aggregate_subject_probabilities(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.3, 0.7, 0.9]),
        np.asarray(["a", "a", "b", "b"]),
    )
    assert frame.p_ftd.tolist() == [0.2, 0.8]
    assert frame.n_windows.tolist() == [2, 2]


def test_summary_reports_mean_and_sample_sd() -> None:
    rows = []
    for seed, accuracy in enumerate([0.6, 0.7, 0.8, 0.9, 1.0]):
        rows.append(
            {
                "seed": seed,
                "overlap": 0.5,
                "feature": "svd_entropy",
                "classifier": "knn",
                "stage": "test",
                "level": "subject",
                "accuracy": accuracy,
                "precision": accuracy,
                "recall_sensitivity": accuracy,
                "f1": accuracy,
                "roc_auc": accuracy,
            }
        )
    summary = summarize_metrics(pd.DataFrame(rows))
    assert summary.loc[0, "accuracy_mean"] == 0.8
    assert "±" in summary.loc[0, "accuracy_mean_sd"]


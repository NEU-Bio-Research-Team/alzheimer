"""Repeated nested stratification over distinct PD subject IDs."""

import numpy as np
from sklearn.model_selection import StratifiedKFold


def make_splits(labels, *, seed, repeats, outer_folds, inner_folds):
    subjects = np.asarray(sorted(labels))
    y = np.asarray([labels[subject] for subject in subjects])
    folds = []
    for repeat in range(repeats):
        outer = StratifiedKFold(outer_folds, shuffle=True, random_state=seed + repeat)
        for fold, (train, test) in enumerate(outer.split(subjects, y)):
            inner = StratifiedKFold(inner_folds, shuffle=True,
                                    random_state=seed + repeats + repeat * outer_folds + fold)
            folds.append({
                "repeat": repeat, "fold": fold,
                "train": subjects[train].tolist(), "test": subjects[test].tolist(),
                "inner": [
                    {"train": subjects[train[a]].tolist(), "test": subjects[train[b]].tolist()}
                    for a, b in inner.split(subjects[train], y[train])
                ],
            })
    return folds

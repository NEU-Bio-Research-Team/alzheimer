import numpy as np

from scripts.run_phase3_eeg import build_features, clean_folds, regression_splits
from scripts.run_phase3_spectral import spectral


def test_covariate_scaling_and_quadratic_are_train_only():
    mapping = {"a": np.array([40., 0.]), "b": np.array([60., 1.]), "t": np.array([80., 1.])}
    branches = {"A": ["demo"], "Q": ["quadratic"]}
    first = build_features({}, mapping, {}, ["a","b"], ["t"], branches)
    changed = build_features({}, {**mapping,"t": np.array([130.,0.])}, {}, ["a","b"], ["t"], branches)
    for name in branches:
        np.testing.assert_array_equal(first[name][0], changed[name][0])
    assert first["Q"][1][0,-1] == 800


def test_regression_subject_coverage_and_inner_disjointness():
    ids = set(f"s{i}" for i in range(31))
    folds = regression_splits(ids)
    assert folds == regression_splits(ids)
    for repeat in range(5):
        held = []
        for fold in [f for f in folds if f["repeat"] == repeat]:
            train, test = set(fold["train"]), set(fold["test"])
            assert not train & test and train | test == ids
            held.extend(test)
            for sub in fold["inner"]:
                assert set(sub["train"]) | set(sub["test"]) == train
                assert not set(sub["train"]) & set(sub["test"])
        assert len(held) == len(ids) and set(held) == ids


def test_spectral_fixed_exponent_and_missing_peaks():
    freq=np.arange(.5,45.25,.25)
    base, extra, quality=spectral(freq,np.broadcast_to(freq**-2,(19,len(freq))))
    assert base.shape==(4,)
    np.testing.assert_allclose(extra[1],2.,atol=1e-6)
    assert extra[2:].tolist()==[0]*6
    assert quality>.9999


def test_complete_case_filter_does_not_change_subject_roles():
    folds=[dict(repeat=0,fold=0,train=["a","b"],test=["c"],inner=[dict(train=["a"],test=["b"])])]
    output=clean_folds(folds,{"a","c"})
    assert output[0]["train"]==["a"] and output[0]["test"]==["c"]
    assert output[0]["inner"][0]=={"train":["a"],"test":[]}
    assert folds[0]["train"]==["a","b"]

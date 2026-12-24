from pathlib import Path

import numpy as np
from imblearn.over_sampling import SMOTE

from cai2026.config import load_config
from cai2026.ml import _classifier, _lasso_transform, _pca_transform, loocv_manifest
from cai2026.statistics import electrode_adjacency, mixed_anova


ROOT = Path(__file__).resolve().parents[1]


def test_loocv_manifest_has_one_disjoint_test_subject_per_fold() -> None:
    ids = np.asarray([f"s{index}" for index in range(8)])
    labels = np.asarray([0] * 4 + [1] * 4)
    manifest = loocv_manifest(ids, labels)
    assert manifest.fold.nunique() == 8
    assert (manifest.groupby("fold").apply(lambda frame: (frame.role == "test").sum()) == 1).all()


def test_mixed_anova_detects_large_group_effect() -> None:
    rng = np.random.default_rng(8)
    labels = np.repeat([0, 1, 2], 6)
    values = rng.normal(scale=0.1, size=(18, 5)) + labels[:, None] * 2
    result = mixed_anova(values, labels)
    assert result["p_group"] < 1e-6


def test_config_records_unreported_snapshot_and_positive_class() -> None:
    config = load_config(ROOT / "config.yaml")
    assert config["dataset"]["local_version"] == "1.0.9"
    assert config["machine_learning"]["positive_class"] == "FTD"
    assert config["machine_learning"]["lasso_penalty"] == "l1"


def test_train_only_transforms_and_all_classifiers_are_compatible() -> None:
    config = load_config(ROOT / "config.yaml")
    rng = np.random.default_rng(23)
    train = rng.normal(size=(40, 12))
    test = rng.normal(size=(3, 12))
    labels = np.repeat([0, 1], 20)
    smote_train, smote_labels = SMOTE(random_state=23, k_neighbors=5).fit_resample(
        np.vstack([train[:20], train[20:32]]), np.asarray([0] * 20 + [1] * 12)
    )
    assert np.bincount(smote_labels).tolist() == [20, 20]
    assert smote_train.shape == (40, 12)
    lasso_train, lasso_test, mask, _ = _lasso_transform(train, test, labels, config, 23)
    pca_train, pca_test, _, details = _pca_transform(train, test, config, 23)
    assert lasso_train.shape[1] == mask.sum() and lasso_test.shape[1] == mask.sum()
    assert pca_train.shape[1] == details["pca_components"] == pca_test.shape[1]
    for name in ("gnb", "svm_rbf", "xgboost"):
        model = _classifier(name, config, 23).fit(lasso_train, labels)
        probabilities = model.predict_proba(lasso_test)
        assert probabilities.shape == (3, 2)
        assert np.isfinite(probabilities).all()


def test_canonical_electrodes_have_delaunay_adjacency() -> None:
    config = load_config(ROOT / "config.yaml")
    channels = np.asarray(config["signal"]["channels"])
    adjacency = electrode_adjacency(channels)
    assert adjacency.shape == (19, 19)
    assert np.array_equal(adjacency, adjacency.T)
    assert (adjacency.sum(axis=1) >= 2).all()


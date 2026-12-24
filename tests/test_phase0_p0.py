import hashlib
import json
from collections import Counter

import numpy as np
import pytest

from scripts import reproduce_caches
from src.phase0_b0 import fit_features, tangent_features
from src.phase0_cov import check_covariances, filter_bank
from src.phase0_io import GateError, LABELS
from src.phase0_preproc import order_channels, reference_project, zero_sum_basis
from src.phase0_qc import epoch_rows, evenly_spaced
from src.phase0_splits import make_splits


def test_parkinson_label_map():
    assert LABELS == {"HC": 0, "PD": 1}
    assert LABELS["HC"] != {"AD": 0, "FTD": 1, "HC": 2}["HC"]


@pytest.mark.parametrize("has_pz", [False, True])
def test_canonical_order_and_pz(has_pz):
    names = ["Cz", "T7"] + (["Pz"] if has_pz else [])
    data = np.arange(1, len(names) + 1)[:, None] * np.ones((1, 3))
    ordered, added = order_channels(data, names, ["T3", "Pz", "Cz"], "Pz")
    assert added == (not has_pz)
    np.testing.assert_array_equal(ordered[:, 0], [2, 3 if has_pz else 0, 1])
    with pytest.raises(GateError, match="reference"):
        order_channels(data, names, ["T3", "Pz", "Cz"], "unknown")


def test_zero_sum_rank():
    basis = zero_sum_basis()
    np.testing.assert_allclose(basis.T @ basis, np.eye(18), atol=1e-14)
    referenced, projected = reference_project(np.random.default_rng(2).normal(size=(19, 100)), basis)
    np.testing.assert_allclose(referenced.sum(axis=0), 0, atol=1e-14)
    assert np.linalg.matrix_rank(projected) == 18


def test_filter_bank_spd_and_deterministic_cache(tmp_path):
    projected = np.random.default_rng(2).normal(size=(18, 4000)) * 1e-6
    config = {"bands": {"beta": (13, 30)}, "min_eig_tol": 1e-10}
    digest = hashlib.sha256(json.dumps(config).encode()).hexdigest()
    for name in ("first", "second"):
        covs, shrinkage, conditions = filter_bank(projected, 250, 1000, [0, 3], **{
            "bands": config["bands"], "tolerance": config["min_eig_tol"],
        })
        assert covs.shape == (1, 2, 18, 18)
        assert np.all(conditions >= 1)
        np.savez(tmp_path / name, covs=covs, shrinkage=shrinkage, config_hash=digest)
    assert (tmp_path / "first.npz").read_bytes() == (tmp_path / "second.npz").read_bytes()
    with pytest.raises(GateError, match="SPD"):
        check_covariances(np.zeros((1, 18, 18)), 1e-10)


def test_qc():
    block = np.tile([0., 30e-6, 1e-6, 170e-6, 0., 0.], (19, 1))
    rows = list(epoch_rows("sub-001", block, 2, 2, 2.0, 150, 1))
    assert [row["start_s"] for row in rows] == [2., 3., 4.]
    assert [row["reason"] for row in rows] == ["", "high peak-to-peak", "flat"]
    np.testing.assert_array_equal(evenly_spaced([0, 2, 7, 10, 12], 3), [0, 7, 12])


def test_nested_subject_split_coverage():
    labels = {f"sub-{index:03}": index % 2 for index in range(30)}
    folds = make_splits(labels, seed=3, repeats=2, outer_folds=5, inner_folds=3)
    for repeat in range(2):
        coverage = Counter()
        for fold in (fold for fold in folds if fold["repeat"] == repeat):
            train, test = set(fold["train"]), set(fold["test"])
            assert not train & test
            assert train | test == set(labels)
            coverage.update(test)
            for inner in fold["inner"]:
                a, b = set(inner["train"]), set(inner["test"])
                assert a | b == train
                assert not a & b
        assert coverage == Counter(labels.keys())


def test_reference_and_scaler_ignore_test_covariances():
    train = np.stack([np.stack([np.eye(18) * factor] * 4) for factor in (1, 2, 3)])
    test = train[:1] * 10
    first, scaler = fit_features(train)
    mapped = scaler.transform(tangent_features(test, first))
    second, second_scaler = fit_features(train)
    modified = second_scaler.transform(tangent_features(test * 300, second))
    assert mapped.shape == (1, 684)
    assert not np.allclose(mapped, modified)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(scaler.mean_, second_scaler.mean_)
    np.testing.assert_array_equal(scaler.scale_, second_scaler.scale_)


def test_pd_lock_detects_same_size_raw_mutation(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    root.mkdir()
    path = root / "example.fdt"
    path.write_bytes(b"abcd")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({
        "file_count": 1, "total_bytes": 4, "files": reproduce_caches.pd_inventory(root),
    }))
    monkeypatch.setattr(reproduce_caches, "pd_paths", lambda: (root, lock))
    assert reproduce_caches.verify_pd() == 0
    path.write_bytes(b"abce")
    assert reproduce_caches.verify_pd() == 1
    path.write_bytes(b"abcd")
    (root / "extra.txt").touch()
    assert reproduce_caches.verify_pd() == 1


def test_revised_g1_infers_only_canonical_types_and_keeps_original_fields():
    import pandas as pd
    from src.phase0_io import inspect_montage, verify_pz_reference

    names = ["Cz", "T7", "aux1"]
    types = ["[]", "[]", "[]"]
    table = pd.DataFrame({"name": names, "type": ["n/a", "n/a", "n/a"]})
    reference = verify_pz_reference("Pz", "common", ["[]", "", ""])
    selected, added, provenance = inspect_montage(names, types, table, ["T3", "Cz", "Pz"], reference)
    assert selected == ["Cz", "T7"]
    assert added
    assert [row["canonical_name"] for row in provenance] == ["T3", "Cz"]
    assert all(row["inferred"] for row in provenance)
    assert provenance[0]["header_type"] == "[]"
    assert provenance[0]["channels_tsv_type"] == "n/a"
    assert table.type.tolist() == ["n/a", "n/a", "n/a"]


@pytest.mark.parametrize("sidecar,header,channel", [
    ("Pz", "average", ""), ("Pz", "common", "Cz"), (None, "common", ""),
])
def test_revised_g1_rejects_unresolved_reference(sidecar, header, channel):
    from src.phase0_io import verify_pz_reference

    with pytest.raises(GateError, match="[Rr]eference"):
        verify_pz_reference(sidecar, header, [channel])


@pytest.mark.parametrize("names,canonical,match", [
    (["Cz", "T7", "T3"], ["Cz", "T3", "Pz"], "Duplicate mapping"),
    (["Cz", "T7"], ["Cz", "T3", "Fz", "Pz"], "Missing canonical"),
])
def test_revised_g1_stops_on_duplicate_or_missing_electrodes(names, canonical, match):
    import pandas as pd
    from src.phase0_io import inspect_montage

    table = pd.DataFrame({"name": names, "type": ["n/a"] * len(names)})
    with pytest.raises(GateError, match=match):
        inspect_montage(names, ["[]"] * len(names), table, canonical, "Pz")


def test_revised_g1_requires_canonical_name_in_both_original_sources():
    import pandas as pd
    from src.phase0_io import inspect_montage

    table = pd.DataFrame({"name": ["Cz", "Pz", "aux"], "type": ["EEG", "EEG", "n/a"]})
    with pytest.raises(GateError, match="Unresolved canonical electrode"):
        inspect_montage(["Cz", "aux"], ["EEG", ""], table, ["Cz", "Pz"], "Pz")
    names, add_pz, provenance = inspect_montage(
        ["Cz", "Pz", "aux"], ["EEG", "EEG", ""], table, ["Cz", "Pz"], "Pz"
    )
    assert names == ["Cz", "Pz"]
    assert not add_pz
    assert not any(item["inferred"] for item in provenance)


def test_audit_describe_accepts_covariance_condition_numbers():
    from scripts.run_phase0_p0 import describe

    assert describe([1.0, 2.0, 3.0]) == "2.00 ± 1.00 [1.00, 3.00]"


def test_b0_outer_holdout_cannot_change_inner_scores_or_fitted_parameters():
    from src.phase0_b0 import evaluate

    labels = {f"s{index}": index % 2 for index in range(18)}
    rng = np.random.default_rng(14)
    means = {}
    for subject in labels:
        factors = rng.normal(size=(2, 3, 3))
        means[subject] = factors @ factors.swapaxes(-2, -1) + np.eye(3) * 3
    fold = make_splits(labels, seed=2, repeats=1, outer_folds=3, inner_folds=2)[0]
    baseline = evaluate(means, labels, [fold], [0.1, 1.0], 2, diagnostics=True)[0]
    changed_means = {**means, **{key: means[key] * 5 for key in fold["test"]}}
    changed_labels = {**labels, **{key: 1 - labels[key] for key in fold["test"]}}
    changed = evaluate(changed_means, changed_labels, [fold], [0.1, 1.0], 2, diagnostics=True)[0]
    for key in ("C", "inner_mean_ba", "fit_sha256"):
        assert changed[key] == baseline[key]
    assert changed["pd_probability"] != baseline["pd_probability"]


def test_p1_split_validation_rejects_outer_test_subject_in_inner_training():
    from scripts.run_phase1_pd_b0 import validate_folds

    settings = {"repeats": 1, "outer_folds": 3, "inner_folds": 2}
    labels = {f"s{index}": index % 2 for index in range(24)}
    folds = make_splits(labels, seed=2, **settings)
    validate_folds(folds, labels, settings)
    folds[0]["inner"][0]["train"].append(folds[0]["test"][0])
    with pytest.raises(GateError, match="Invalid fold membership"):
        validate_folds(folds, labels, settings)


def test_b0_mean_removes_roundoff_but_rejects_material_asymmetry(monkeypatch):
    from src import phase0_b0

    triangular = np.eye(3)
    triangular[0, 1] = 1e-16
    monkeypatch.setattr(phase0_b0, "mean_riemann", lambda _: triangular)
    symmetric = phase0_b0.subject_means(np.ones((1, 1, 3, 3)))[0]
    np.testing.assert_array_equal(symmetric, symmetric.T)
    triangular[0, 1] = 1e-5
    with pytest.raises(FloatingPointError, match="symmetry"):
        phase0_b0.subject_means(np.ones((1, 1, 3, 3)))

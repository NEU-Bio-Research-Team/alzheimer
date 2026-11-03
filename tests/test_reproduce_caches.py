import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_SPEC = importlib.util.spec_from_file_location(
    "reproduce_caches",
    Path(__file__).resolve().parents[1] / "scripts/reproduce_caches.py",
)
reproduce_caches = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(reproduce_caches)


def _arrays():
    diagnostics = pd.DataFrame({"participant_id": ["sub-001", "sub-002"], "std": [1.5, 2.25]})
    return {
        "packed": np.arange(1, 25, dtype=np.float64).reshape(2, 3, 4),
        "participant_ids": np.asarray(["sub-001", "sub-002"]),
        "diagnostics_json": np.asarray(diagnostics.to_json(orient="records")),
    }


def _record(tmp_path, monkeypatch, name, arrays):
    monkeypatch.setattr(reproduce_caches, "PROJECT_ROOT", tmp_path)
    np.savez_compressed(tmp_path / name, **arrays)
    return reproduce_caches._artifact_record(name)


def test_npz_fingerprint_ignores_compression(tmp_path):
    np.savez_compressed(tmp_path / "compressed.npz", **_arrays())
    np.savez(tmp_path / "uncompressed.npz", **_arrays())
    reference = reproduce_caches._npz_arrays(tmp_path / "compressed.npz")
    assert reference == reproduce_caches._npz_arrays(tmp_path / "uncompressed.npz")
    assert reference["packed"]["shape"] == [2, 3, 4]


def test_rounding_differences_are_close_but_real_changes_fail(tmp_path, monkeypatch):
    expected = _record(tmp_path, monkeypatch, "cache.npz", _arrays())
    assert reproduce_caches._compare("cache.npz", expected) == ("exact", "")

    rounded = _arrays()
    rounded["packed"] = np.nextafter(rounded["packed"], np.inf)
    np.savez_compressed(tmp_path / "cache.npz", **rounded)
    assert reproduce_caches._compare("cache.npz", expected)[0] == "close"

    changed = _arrays()
    changed["packed"][0, 0, 0] += 1e-3
    np.savez_compressed(tmp_path / "cache.npz", **changed)
    assert reproduce_caches._compare("cache.npz", expected) == (
        "fail",
        "packed: values differ",
    )


def test_compare_reports_missing_and_mismatching_arrays(tmp_path, monkeypatch):
    expected = _record(tmp_path, monkeypatch, "cache.npz", _arrays())
    assert reproduce_caches._compare("absent.npz", expected) == ("fail", "missing")

    np.savez(tmp_path / "cache.npz", packed=_arrays()["packed"][:1])
    status, problem = reproduce_caches._compare("cache.npz", expected)
    assert status == "fail"
    assert "participant_ids: missing array" in problem
    assert "packed: <f8[1, 3, 4] != <f8[2, 3, 4]" in problem


def test_csv_float_columns_tolerate_rounding_only(tmp_path, monkeypatch):
    monkeypatch.setattr(reproduce_caches, "PROJECT_ROOT", tmp_path)
    frame = pd.DataFrame({"participant_id": ["sub-001", "sub-002"], "std": [0.1, 0.2]})
    frame.to_csv(tmp_path / "diagnostics.csv", index=False)
    expected = reproduce_caches._artifact_record("diagnostics.csv")

    frame["std"] = np.nextafter(frame["std"].to_numpy(), 1.0)
    frame.to_csv(tmp_path / "diagnostics.csv", index=False)
    assert reproduce_caches._compare("diagnostics.csv", expected)[0] == "close"

    frame.loc[0, "participant_id"] = "sub-003"
    frame.to_csv(tmp_path / "diagnostics.csv", index=False)
    assert reproduce_caches._compare("diagnostics.csv", expected) == (
        "fail",
        "column participant_id differs",
    )

#!/usr/bin/env python3
"""Fetch raw data, then rebuild and verify the subject manifests and feature caches.

``data/`` and ``results/`` are ignored by Git, so a fresh checkout has neither
the raw EEG nor the archives that ``--reuse-cache``/``--reuse-features`` need.

* ``fetch`` downloads the exact raw files the pipelines read from the public
  OpenNeuro bucket and checks each one against the SHA-256 in the lock file.
* ``build`` regenerates every missing or mismatching artifact in dependency
  order, then runs ``verify``.
* ``verify`` compares ``results/`` with the lock file.
* ``lock`` rewrites the lock file from the current ``data/`` and ``results/``.

Compressed ``.npz`` bytes depend on zip metadata and library versions, so
archives are locked per array. Each array has an exact hash over dtype, shape,
and bytes; floating-point arrays and CSV columns also carry block sums, so a
rebuild that differs only by rounding (another NumPy/SciPy/BLAS build) is
reported as numerically equivalent instead of failing.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
from io import StringIO
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any
import urllib.request
import zipfile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase5_parkinson import create_split_manifest, load_config


LOCK_PATH = PROJECT_ROOT / "manifests/cache_lock.json"
OPENNEURO_URL = "https://s3.amazonaws.com/openneuro.org"
RAW_DATASETS = {"ds004504": "eyesclosed", "ds007526": "rest"}
RAW_TOP_LEVEL = ("dataset_description.json", "participants.json", "participants.tsv")
CNN_MODES = ("noqc", "qc")
FLOAT_BLOCKS = 64
RELATIVE_TOLERANCE = 1e-6

STEPS: dict[str, dict[str, Any]] = {
    "phase5_split": {
        "description": "PD development/test subject split (seed 42)",
        "artifacts": ["results/05_parkinson_subject_split.csv"],
    },
    "phase5_features": {
        "description": "Phase 5 subject-level band covariances and PSD",
        # Also rewrites results/05_parkinson_run_metadata.json.
        "command": ["scripts/run_phase5_parkinson.py", "--prepare-only"],
        "artifacts": [
            "results/05_parkinson_subject_features.npz",
            "results/05_parkinson_preprocessing_diagnostics.csv",
        ],
    },
    "e2": {
        "description": "E2 subject manifest and Ledoit-Wolf epoch covariances",
        "command": ["scripts/run_e2_epoch_aggregation.py", "--prepare-only"],
        "artifacts": [
            "results/E2_subject_split_manifest.csv",
            *[f"results/E2_{dataset}_epoch_covariances.npz" for dataset in RAW_DATASETS],
            *[
                f"results/E2_{dataset}_preprocessing_diagnostics.csv"
                for dataset in RAW_DATASETS
            ],
        ],
    },
    "compact_cnn": {
        "description": "Compact-CNN EEG window archives with and without QC",
        "command": ["scripts/run_compact_cnn.py", "--prepare-only"],
        "artifacts": [
            f"results/compact_cnn_{dataset}_{mode}{suffix}"
            for dataset in RAW_DATASETS
            for mode in CNN_MODES
            for suffix in (".npz", "_diagnostics.csv", "_metadata.csv")
        ],
    },
    "compact_cnn_manifest": {
        "description": "Portable compact-CNN cache manifest",
        "command": ["scripts/create_compact_cnn_cache_manifest.py"],
        # Contains file-level archive hashes and the Git revision, so it is
        # regenerated after every cache build rather than locked.
        "artifacts": [],
    },
}

# Files whose content determines the cached arrays; a mismatch explains a
# failed verification but is not itself an error.
SOURCE_FILES = (
    "config/phase5_parkinson.yaml",
    "config/e2_epoch_aggregation.yaml",
    "config/compact_cnn.yaml",
    "src/phase5_parkinson.py",
    "src/e2_epoch_aggregation.py",
    "src/compact_cnn.py",
    "scripts/run_phase5_parkinson.py",
    "scripts/run_e2_epoch_aggregation.py",
    "scripts/run_compact_cnn.py",
)
PACKAGES = ("numpy", "scipy", "mne", "pandas", "scikit-learn", "pyriemann", "torch", "PyYAML")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float_stats(values: np.ndarray) -> list[float]:
    values = values.astype(np.float64, copy=False)
    finite = values[np.isfinite(values)]
    return [
        float(finite.sum()),
        float(np.abs(finite).sum()),
        float(np.square(finite).sum()),
        int(values.size - finite.size),
    ]


def _table_record(frame: pd.DataFrame) -> dict[str, Any]:
    columns = {}
    for name in frame.columns:
        column = frame[name]
        if pd.api.types.is_float_dtype(column):
            columns[str(name)] = {"float_stats": _float_stats(column.to_numpy())}
        else:
            text = "\x1f".join(column.astype(str).tolist())
            columns[str(name)] = {"sha256": hashlib.sha256(text.encode()).hexdigest()}
    return {"rows": len(frame), "columns": columns}


def _json_records_table(text: str) -> pd.DataFrame | None:
    if not text.startswith("[{"):
        return None
    return pd.read_json(StringIO(text), orient="records")


def _npz_arrays(path: Path) -> dict[str, dict[str, Any]]:
    """Fingerprint every array of an ``.npz`` file without loading it whole."""
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for info in sorted(archive.infolist(), key=lambda item: item.filename):
            with archive.open(info) as member:
                version = np.lib.format.read_magic(member)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
                else:
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(member)
                digest = hashlib.sha256(f"{dtype.str}|{fortran}|{shape}".encode())
                record: dict[str, Any] = {"dtype": dtype.str, "shape": list(shape)}
                if dtype.kind == "f" and shape and not fortran:
                    row_bytes = dtype.itemsize * math.prod(shape[1:])
                    rows_per_block = math.ceil(shape[0] / FLOAT_BLOCKS) or 1
                    blocks = []
                    for _ in range(math.ceil(shape[0] / rows_per_block)):
                        payload = member.read(rows_per_block * row_bytes)
                        digest.update(payload)
                        blocks.append(_float_stats(np.frombuffer(payload, dtype=dtype)))
                    record["float_blocks"] = blocks
                    payload = b""
                elif dtype.kind == "U" and not shape:
                    payload = member.read()
                    table = _json_records_table(
                        np.frombuffer(payload, dtype=dtype).item()
                    )
                    if table is not None:
                        record["table"] = _table_record(table)
                else:
                    payload = b""
                    for block in iter(lambda: member.read(16 * 1024 * 1024), b""):
                        digest.update(block)
                digest.update(payload)
                record["sha256"] = digest.hexdigest()
            arrays[info.filename.removesuffix(".npy")] = record
    return arrays


def _artifact_record(relative: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative
    if path.suffix == ".npz":
        return {"kind": "npz", "bytes": path.stat().st_size, "arrays": _npz_arrays(path)}
    record = {"kind": "file", "bytes": path.stat().st_size, "sha256": _sha256(path)}
    if path.suffix == ".csv":
        record["table"] = _table_record(pd.read_csv(path))
    return record


def _stats_deviation(actual: list[float], expected: list[float]) -> float:
    """Largest relative deviation of block sums; ``inf`` if non-finite counts differ."""
    if actual[3] != expected[3]:
        return math.inf
    scale = max(expected[1], 1e-300)
    return max(
        abs(actual[0] - expected[0]) / scale,
        abs(actual[1] - expected[1]) / scale,
        abs(actual[2] - expected[2]) / max(expected[2], 1e-300),
    )


def _table_problems(actual: dict, expected: dict) -> tuple[list[str], float]:
    if actual["rows"] != expected["rows"]:
        return [f"{actual['rows']} rows != {expected['rows']}"], 0.0
    if list(actual["columns"]) != list(expected["columns"]):
        return ["column names or order differ"], 0.0
    problems, deviation = [], 0.0
    for name, column in expected["columns"].items():
        other = actual["columns"][name]
        if "float_stats" in column and "float_stats" in other:
            value = _stats_deviation(other["float_stats"], column["float_stats"])
            deviation = max(deviation, value)
            if value > RELATIVE_TOLERANCE:
                problems.append(f"column {name} values differ")
        elif column != other:
            problems.append(f"column {name} differs")
    return problems, deviation


def _array_problems(name: str, actual: dict, expected: dict) -> tuple[list[str], float]:
    if actual["sha256"] == expected["sha256"]:
        return [], 0.0
    if actual["dtype"] != expected["dtype"] or actual["shape"] != expected["shape"]:
        return [
            f"{name}: {actual['dtype']}{actual['shape']} != {expected['dtype']}{expected['shape']}"
        ], 0.0
    if "float_blocks" in expected and len(actual["float_blocks"]) == len(expected["float_blocks"]):
        deviation = max(
            _stats_deviation(a, e)
            for a, e in zip(actual["float_blocks"], expected["float_blocks"])
        )
        problems = [f"{name}: values differ"] if deviation > RELATIVE_TOLERANCE else []
        return problems, deviation
    if "table" in expected and "table" in actual:
        problems, deviation = _table_problems(actual["table"], expected["table"])
        return [f"{name}: {problem}" for problem in problems], deviation
    return [f"{name}: values differ"], 0.0


def _compare(relative: str, expected: dict[str, Any]) -> tuple[str, str]:
    """Return ``(status, detail)`` with status ``exact``, ``close`` or ``fail``."""
    path = PROJECT_ROOT / relative
    if not path.is_file():
        return "fail", "missing"
    if expected["kind"] == "file":
        if _sha256(path) == expected["sha256"]:
            return "exact", ""
        if "table" not in expected:
            return "fail", "content differs"
        try:
            problems, deviation = _table_problems(
                _table_record(pd.read_csv(path)), expected["table"]
            )
        except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as error:
            return "fail", f"unreadable CSV ({error})"
    else:
        try:
            actual = _npz_arrays(path)
        except (zipfile.BadZipFile, ValueError, EOFError) as error:
            return "fail", f"unreadable archive ({error})"
        problems, deviation = [], 0.0
        for name in sorted(set(expected["arrays"]) | set(actual)):
            if name not in actual:
                problems.append(f"{name}: missing array")
            elif name not in expected["arrays"]:
                problems.append(f"{name}: unexpected array")
            else:
                found, value = _array_problems(name, actual[name], expected["arrays"][name])
                problems.extend(found)
                deviation = max(deviation, value)
        if not problems and deviation == 0.0:
            return "exact", ""
    if problems:
        return "fail", "; ".join(problems)
    return "close", f"max relative deviation {deviation:.1e}"


def _raw_files(dataset: str) -> list[str]:
    root = PROJECT_ROOT / "data/01_raw" / dataset
    task = RAW_DATASETS[dataset]
    files = [name for name in RAW_TOP_LEVEL if (root / name).is_file()]
    files += sorted(
        path.relative_to(root).as_posix()
        for path in root.glob(f"sub-*/eeg/sub-*_task-{task}_*")
        if path.is_file()
    )
    return files


def _raw_inputs() -> dict[str, dict[str, Any]]:
    inputs = {}
    for dataset in RAW_DATASETS:
        root = PROJECT_ROOT / "data/01_raw" / dataset
        description = json.loads((root / "dataset_description.json").read_text())
        inputs[dataset] = {
            "path": root.relative_to(PROJECT_ROOT).as_posix(),
            "dataset_doi": description.get("DatasetDOI"),
            "source_url": f"{OPENNEURO_URL}/{dataset}",
            "files": {
                relative: {"bytes": (root / relative).stat().st_size, "sha256": _sha256(root / relative)}
                for relative in _raw_files(dataset)
            },
        }
    return inputs


def _environment() -> dict[str, Any]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def _git_revision() -> str | None:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _load_lock() -> dict[str, Any]:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Lock file is missing: {LOCK_PATH}")
    return json.loads(LOCK_PATH.read_text())


def _raw_problems(lock: dict[str, Any], full_hash: bool, metadata_only: bool = False) -> list[str]:
    problems = []
    for dataset, expected in lock["raw_inputs"].items():
        root = PROJECT_ROOT / expected["path"]
        for relative, record in expected["files"].items():
            if metadata_only and "/" in relative:
                continue
            path = root / relative
            if not path.is_file():
                problems.append(f"{dataset}/{relative}: missing")
            elif path.stat().st_size != record["bytes"]:
                problems.append(f"{dataset}/{relative}: size differs")
            elif (full_hash or relative == "participants.tsv") and _sha256(path) != record["sha256"]:
                problems.append(f"{dataset}/{relative}: content differs")
    return problems


def _environment_warnings(lock: dict[str, Any]) -> list[str]:
    warnings = []
    for relative, expected in lock["source_files_sha256"].items():
        path = PROJECT_ROOT / relative
        if not path.is_file() or _sha256(path) != expected:
            warnings.append(f"{relative} changed since the lock was written")
    current = _environment()["packages"]
    for name, version in lock["environment"]["packages"].items():
        if current.get(name) != version:
            warnings.append(f"{name} {current.get(name)} differs from locked {version}")
    return warnings


def _download(url: str, path: Path, expected: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    for attempt in range(3):
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as file:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(block)
                    file.write(block)
        except OSError:
            if attempt == 2:
                raise
            continue
        if digest.hexdigest() != expected["sha256"]:
            partial.unlink()
            raise ValueError(
                f"{url} does not match the locked snapshot. OpenNeuro may have "
                "published a newer version; check out the locked tag with DataLad "
                "(see README) instead."
            )
        partial.replace(path)
        return


def fetch(metadata_only: bool) -> int:
    lock = _load_lock()
    jobs = []
    for dataset, expected in lock["raw_inputs"].items():
        root = PROJECT_ROOT / expected["path"]
        for relative, record in expected["files"].items():
            if metadata_only and "/" in relative:
                continue
            path = root / relative
            if path.is_file() and path.stat().st_size == record["bytes"] and _sha256(path) == record["sha256"]:
                continue
            jobs.append((f"{expected['source_url']}/{relative}", path, record))
    required = sum(record["bytes"] for _, _, record in jobs)
    print(f"{len(jobs)} raw files to download ({required / 1e9:.2f} GB)")
    if not jobs:
        return 0
    target = PROJECT_ROOT / "data"
    target.mkdir(exist_ok=True)
    if required > shutil.disk_usage(target).free:
        raise OSError(f"Not enough disk space for {required / 1e9:.1f} GB of raw data")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for done, _ in enumerate(pool.map(lambda job: _download(*job), jobs), start=1):
            if done % 50 == 0 or done == len(jobs):
                print(f"downloaded {done}/{len(jobs)}", flush=True)
    return 0


def _step_failures(step: str, lock: dict[str, Any]) -> dict[str, str]:
    failures = {}
    for relative in STEPS[step]["artifacts"]:
        status, detail = _compare(relative, lock["artifacts"][relative])
        if status == "fail":
            failures[relative] = detail
    return failures


def _write_phase5_split() -> None:
    config = load_config(PROJECT_ROOT / "config/phase5_parkinson.yaml")
    dataset = config["dataset"]
    evaluation = config["evaluation"]
    participants = pd.read_csv(
        PROJECT_ROOT / dataset["raw_dir"] / "participants.tsv", sep="\t"
    )
    create_split_manifest(
        participants,
        PROJECT_ROOT / "results/05_parkinson_subject_split.csv",
        {str(key): int(value) for key, value in dataset["label_map"].items()},
        float(evaluation["test_fraction"]),
        int(evaluation["split_seed"]),
    )


def _required_bytes(step: str, lock: dict[str, Any]) -> int:
    return sum(
        lock["artifacts"][relative]["bytes"]
        - (
            (PROJECT_ROOT / relative).stat().st_size
            if (PROJECT_ROOT / relative).is_file()
            else 0
        )
        for relative in STEPS[step]["artifacts"]
    )


def build(force: bool) -> int:
    lock = _load_lock()
    problems = _raw_problems(lock, full_hash=False)
    if problems:
        raise FileNotFoundError(
            f"{len(problems)} raw files are missing or differ (first: {problems[0]}). "
            "Run `python scripts/reproduce_caches.py fetch` first."
        )
    for warning in _environment_warnings(lock):
        print(f"warning: {warning}")
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    rebuilt_cnn = False
    for step, spec in STEPS.items():
        if step == "compact_cnn_manifest":
            manifest = PROJECT_ROOT / "results/compact_cnn_cache_manifest.json"
            if not (force or rebuilt_cnn or not manifest.is_file()):
                print(f"[skip] {step}: present")
                continue
        elif not force and not _step_failures(step, lock):
            print(f"[skip] {step}: all artifacts match the lock")
            continue
        required = _required_bytes(step, lock) if spec["artifacts"] else 0
        free = shutil.disk_usage(PROJECT_ROOT / "results").free
        if required > free:
            raise OSError(
                f"{step} needs about {required / 1e9:.1f} GB more disk space; "
                f"only {free / 1e9:.1f} GB is free"
            )
        print(f"[build] {step}: {spec['description']}", flush=True)
        if step == "phase5_split":
            _write_phase5_split()
        else:
            subprocess.run(
                [sys.executable, *spec["command"]], cwd=PROJECT_ROOT, check=True
            )
        rebuilt_cnn = rebuilt_cnn or step == "compact_cnn"
    return verify(raw=False)


def verify(raw: bool) -> int:
    lock = _load_lock()
    labels = {"exact": " ok ", "close": "~ok ", "fail": "FAIL"}
    failures = 0
    if raw:
        problems = _raw_problems(lock, full_hash=True)
        for problem in problems:
            print(f"[FAIL] data/01_raw/{problem}")
        count = sum(len(entry["files"]) for entry in lock["raw_inputs"].values())
        print(f"Raw inputs: {count - len(problems)} of {count} files match")
        failures += len(problems)
    for relative, expected in lock["artifacts"].items():
        status, detail = _compare(relative, expected)
        failures += status == "fail"
        print(f"[{labels[status]}] {relative}" + (f": {detail}" if detail else ""))
    lock_name = LOCK_PATH.relative_to(PROJECT_ROOT)
    if failures:
        for warning in _environment_warnings(lock):
            print(f"warning: {warning}")
        print(f"{failures} checks do not match {lock_name}")
        return 1
    print(f"All {len(lock['artifacts'])} artifacts match {lock_name} "
          f"(~ok = equal within relative tolerance {RELATIVE_TOLERANCE:g})")
    return 0


def write_lock() -> int:
    artifacts = {
        relative: _artifact_record(relative)
        for spec in STEPS.values()
        for relative in spec["artifacts"]
    }
    lock = {
        "schema_version": 2,
        "created_by": "scripts/reproduce_caches.py lock",
        "git_revision": _git_revision(),
        "hash_policy": (
            "Plain files are locked by file SHA-256. NPZ archives are locked per "
            "array by SHA-256 over dtype, memory order, shape, and raw bytes, "
            "because compressed zip bytes are not portable across library versions. "
            f"Float arrays (in {FLOAT_BLOCKS} row blocks) and float CSV columns "
            "also store [sum, absolute sum, sum of squares, non-finite count] so "
            f"rounding-level differences up to {RELATIVE_TOLERANCE:g} relative "
            "verify as numerically equivalent."
        ),
        "environment": _environment(),
        "raw_inputs": _raw_inputs(),
        "source_files_sha256": {
            relative: _sha256(PROJECT_ROOT / relative) for relative in SOURCE_FILES
        },
        "steps": {
            step: {
                "description": spec["description"],
                "command": " ".join(["python", *spec.get("command", ["scripts/reproduce_caches.py", "build"])]),
                "artifacts": spec["artifacts"],
            }
            for step, spec in STEPS.items()
        },
        "artifacts": artifacts,
    }
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps(lock, indent=1) + "\n")
    print(LOCK_PATH)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser(
        "fetch", help="Download the locked raw OpenNeuro files into data/01_raw/"
    )
    fetch_parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Only download participants and dataset descriptions (enough for --reuse-cache)",
    )
    build_parser = commands.add_parser(
        "build", help="Regenerate missing or mismatching artifacts, then verify"
    )
    build_parser.add_argument(
        "--force", action="store_true", help="Rebuild every step even if it verifies"
    )
    verify_parser = commands.add_parser("verify", help="Check results/ against the lock file")
    verify_parser.add_argument(
        "--raw", action="store_true", help="Also hash every locked raw input file"
    )
    commands.add_parser("lock", help="Rewrite the lock file from data/ and results/")
    args = parser.parse_args()
    if args.command == "fetch":
        raise SystemExit(fetch(args.metadata_only))
    if args.command == "build":
        raise SystemExit(build(args.force))
    if args.command == "verify":
        raise SystemExit(verify(args.raw))
    raise SystemExit(write_lock())


if __name__ == "__main__":
    main()

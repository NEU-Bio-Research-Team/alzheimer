#!/usr/bin/env python3
"""Create a portable manifest for the compact-CNN EEG window archives."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SPECS = {
    "ds004504_noqc": ("ds004504", "noqc"),
    "ds004504_qc": ("ds004504", "qc"),
    "ds007526_noqc": ("ds007526", "noqc"),
    "ds007526_qc": ("ds007526", "qc"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _package_versions() -> dict[str, str | None]:
    names = ("numpy", "pandas", "scipy", "scikit-learn", "mne", "PyYAML", "torch")
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _archive_record(
    dataset: str,
    mode: str,
    archive_path: Path,
    canonical_channels: list[str],
    samples_per_window: int,
) -> dict[str, Any]:
    diagnostics_path = archive_path.with_name(archive_path.stem + "_diagnostics.csv")
    metadata_path = archive_path.with_name(archive_path.stem + "_metadata.csv")
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    if not diagnostics_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Archive sidecars are missing for {archive_path.name}"
        )

    with np.load(archive_path, allow_pickle=False) as archive:
        participant_ids = archive["participant_ids"].astype(str)
        labels = archive["labels"].astype(int)
        offsets = archive["offsets"].astype(int)
        fingerprint = str(archive["fingerprint"].item())

    diagnostics = pd.read_csv(diagnostics_path)
    metadata = pd.read_csv(metadata_path, dtype={"participant_id": str})
    if len(participant_ids) != len(labels) or len(participant_ids) != len(offsets) - 1:
        raise ValueError(f"Archive index arrays disagree: {archive_path}")
    if not np.array_equal(participant_ids, metadata["participant_id"].to_numpy()):
        raise ValueError(f"Archive metadata disagrees: {archive_path}")

    subject_records = []
    for index, participant_id in enumerate(participant_ids):
        diagnostic = diagnostics.iloc[index].to_dict()
        subject_records.append(
            {
                "participant_id": participant_id,
                "label": int(labels[index]),
                "n_windows": int(offsets[index + 1] - offsets[index]),
                "n_windows_input": int(diagnostic["n_windows_input"]),
                "n_windows_rejected": int(diagnostic["n_windows_rejected"]),
                "n_windows_retained": int(diagnostic["n_windows_retained"]),
            }
        )

    relative = archive_path.relative_to(PROJECT_ROOT).as_posix()
    return {
        "dataset": dataset,
        "mode": mode,
        "archive": relative,
        "archive_sha256": _sha256(archive_path),
        "archive_fingerprint": fingerprint,
        "diagnostics": diagnostics_path.relative_to(PROJECT_ROOT).as_posix(),
        "diagnostics_sha256": _sha256(diagnostics_path),
        "metadata": metadata_path.relative_to(PROJECT_ROOT).as_posix(),
        "metadata_sha256": _sha256(metadata_path),
        "dtype": "float32",
        "window_shape": [
            int(offsets[-1]),
            len(canonical_channels),
            samples_per_window,
        ],
        "n_subjects": len(participant_ids),
        "subjects": subject_records,
    }


def create_manifest(config_path: Path, output_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text())
    preprocessing = config["preprocessing"]
    canonical_channels = list(preprocessing["channel_mapping"]["canonical"])
    samples_per_window = round(
        float(preprocessing["sampling_rate_hz"])
        * float(preprocessing["epoch_duration_seconds"])
    )
    split_path = PROJECT_ROOT / "results/E2_subject_split_manifest.csv"
    split = pd.read_csv(split_path, dtype={"participant_id": str})
    if split.duplicated(["dataset", "participant_id"]).any():
        raise ValueError("The subject split manifest contains duplicate subjects")

    archives = [
        _archive_record(
            dataset,
            mode,
            PROJECT_ROOT / f"results/compact_cnn_{dataset}_{mode}.npz",
            canonical_channels,
            samples_per_window,
        )
        for dataset, mode in ARCHIVE_SPECS.values()
    ]
    archive_subjects = {
        (record["dataset"], subject["participant_id"])
        for record in archives
        for subject in record["subjects"]
    }
    split_subjects = set(
        split.loc[
            split["partition"].isin(["development", "development_cv"]),
            ["dataset", "participant_id"],
        ].itertuples(index=False, name=None)
    )
    if archive_subjects != split_subjects:
        raise ValueError("Archives do not match the development subject manifest")

    manifest = {
        "schema_version": 1,
        "created_by": "scripts/create_compact_cnn_cache_manifest.py",
        "repository": "NEU-Bio-Research-Team/alzheimer",
        "git_revision": _git_revision(),
        "config": {
            "path": config_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": _sha256(config_path),
            "sampling_rate_hz": preprocessing["sampling_rate_hz"],
            "filter_hz": preprocessing["filter_hz"],
            "epoch_duration_seconds": preprocessing["epoch_duration_seconds"],
            "settling_seconds": preprocessing["settling_seconds"],
            "canonical_channels": canonical_channels,
            "qc": config["qc"],
        },
        "dataset_provenance": {
            "ds004504": {
                "dataset_version": "doi:10.18112/openneuro.ds004504.v1.0.9",
                "partition": "development_cv",
                "label_map": {"A": 0, "F": 1, "C": 2},
            },
            "ds007526": {
                "dataset_version": "doi:10.18112/openneuro.ds007526.v1.0.2",
                "partition": "development",
                "label_map": {"HC": 0, "PD": 1},
            },
        },
        "split_manifest": {
            "path": split_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": _sha256(split_path),
            "policy": "development subjects only; PD holdout subjects are excluded",
            "n_subjects": int(len(split_subjects)),
        },
        "archives": archives,
        "runtime": {
            "execution": "CPU",
            "torch_device": "cpu",
            "recommended_num_threads": 1,
            "cache_reuse": "--reuse-cache",
            "package_versions_at_creation": _package_versions(),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "config/compact_cnn.yaml"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results/compact_cnn_cache_manifest.json",
    )
    args = parser.parse_args()
    create_manifest(args.config.resolve(), args.output.resolve())
    print(args.output.resolve())


if __name__ == "__main__":
    main()

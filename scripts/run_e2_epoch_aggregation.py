#!/usr/bin/env python3
"""Prepare harmonized epoch covariances and run the E2 aggregation ablation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.e2_epoch_aggregation import (
    load_epoch_archive,
    prepare_task_data,
    run_task_cv,
    save_comparison_figures,
    save_epoch_archive,
)


TASKS = {
    "AD_FTD_HC": {
        "dataset": "ds004504",
        "raw_dir": "data/01_raw/ds004504",
        "task": "eyesclosed",
        "label_column": "Group",
        "label_map": {"A": 0, "F": 1, "C": 2},
    },
    "PD_HC": {
        "dataset": "ds007526",
        "raw_dir": "data/01_raw/ds007526",
        "task": "rest",
        "label_column": "group",
        "label_map": {"HC": 0, "PD": 1},
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision(path: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _dataset_provenance(raw_root: Path) -> dict[str, str | None]:
    description_path = raw_root / "dataset_description.json"
    description = json.loads(description_path.read_text(encoding="utf-8"))
    top_level = subprocess.run(
        ["git", "-C", str(raw_root), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
    )
    repository_root = (
        Path(top_level.stdout.strip()).resolve()
        if top_level.returncode == 0
        else None
    )
    revision = (
        _git_revision(raw_root)
        if repository_root is not None and repository_root != PROJECT_ROOT.resolve()
        else None
    )
    doi = str(description.get("DatasetDOI", ""))
    version = doi.rsplit(".v", maxsplit=1)[-1] if ".v" in doi else None
    return {
        "dataset_doi": doi or None,
        "dataset_version": version,
        "dataset_git_commit": revision,
    }


def _write_split_manifest(output_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    ad_participants = pd.read_csv(
        PROJECT_ROOT / "data/01_raw/ds004504/participants.tsv", sep="\t"
    )
    ad = ad_participants[["participant_id", "Group"]].copy()
    ad["dataset"] = "ds004504"
    ad["label"] = ad["Group"].map({"A": 0, "F": 1, "C": 2}).astype(int)
    ad["partition"] = "development_cv"
    ad["split_seed"] = 42
    ad["manifest_source"] = "no prior ds004504 subject manifest in checkout; all subjects used in nested CV"

    pd_root = PROJECT_ROOT / "data/01_raw/ds007526"
    pd_participants = pd.read_csv(pd_root / "participants.tsv", sep="\t")
    pd_manifest = pd.read_csv(PROJECT_ROOT / "results/05_parkinson_subject_split.csv")
    pd_manifest = pd_manifest[["participant_id", "label", "partition", "split_seed"]]
    pd_frame = pd_participants[["participant_id", "group"]].merge(
        pd_manifest, on="participant_id", how="inner", validate="one_to_one"
    )
    if len(pd_frame) != len(pd_participants):
        raise ValueError("Phase 5 split manifest does not cover all ds007526 participants")
    pd_frame["dataset"] = "ds007526"
    pd_frame["manifest_source"] = "results/05_parkinson_subject_split.csv"
    manifest = pd.concat(
        [
            ad.rename(columns={"Group": "group"}),
            pd_frame[["participant_id", "group", "dataset", "label", "partition", "split_seed", "manifest_source"]],
        ],
        ignore_index=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_path, index=False)
    ad_development = ad["participant_id"].astype(str).to_numpy()
    pd_development = pd_frame.loc[
        pd_frame["partition"] == "development", "participant_id"
    ].astype(str).to_numpy()
    return manifest, pd.DataFrame(
        [
            {"task": "AD_FTD_HC", "n_development": len(ad_development)},
            {"task": "PD_HC", "n_development": len(pd_development)},
        ]
    )


def _load_or_prepare(
    task: str,
    task_config: dict,
    preprocessing: dict,
    split_manifest: pd.DataFrame,
    reuse_cache: bool,
) -> tuple[object, Path]:
    dataset = task_config["dataset"]
    archive_path = PROJECT_ROOT / f"results/E2_{dataset}_epoch_covariances.npz"
    diagnostic_path = PROJECT_ROOT / f"results/E2_{dataset}_preprocessing_diagnostics.csv"
    raw_root = PROJECT_ROOT / task_config["raw_dir"]
    participants = pd.read_csv(raw_root / "participants.tsv", sep="\t")
    participant_ids = None
    if task == "PD_HC":
        participant_ids = split_manifest.loc[
            (split_manifest["dataset"] == dataset)
            & (split_manifest["partition"] == "development"),
            "participant_id",
        ].astype(str).tolist()
    if reuse_cache:
        if not archive_path.is_file():
            raise FileNotFoundError(f"Requested E2 cache is missing: {archive_path}")
        data = load_epoch_archive(archive_path)
        expected_ids = (
            participants["participant_id"].astype(str).tolist()
            if participant_ids is None
            else participant_ids
        )
        if data.participant_ids.tolist() != expected_ids:
            raise ValueError(f"{archive_path} subject order differs from the E2 manifest")
        if data.band_names != tuple(preprocessing["bands_hz"]):
            raise ValueError(f"{archive_path} frequency bands differ from the E2 configuration")
        if data.channel_names != tuple(preprocessing["channel_mapping"]["canonical"]):
            raise ValueError(f"{archive_path} channel order differs from the E2 configuration")
        return data, archive_path

    data = prepare_task_data(
        dataset,
        raw_root,
        participants,
        preprocessing,
        task_config,
        participant_ids=participant_ids,
    )
    save_epoch_archive(data, archive_path)
    data.diagnostics.to_csv(diagnostic_path, index=False)
    return data, archive_path


def _write_metadata(
    config: dict,
    config_path: Path,
    split_path: Path,
    archive_metadata: dict,
) -> None:
    source_files = (
        config_path,
        PROJECT_ROOT / "src/e2_epoch_aggregation.py",
        PROJECT_ROOT / "scripts/run_e2_epoch_aggregation.py",
    )
    status = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    metadata = {
        "config": config,
        "config_sha256": _sha256(config_path),
        "repository_revision": _git_revision(PROJECT_ROOT),
        "repository_worktree_dirty": bool(status.stdout.strip()),
        "source_files_sha256": {
            str(path.relative_to(PROJECT_ROOT)): _sha256(path) for path in source_files
        },
        "split_manifest": str(split_path.relative_to(PROJECT_ROOT)),
        "split_manifest_sha256": _sha256(split_path),
        "tasks": archive_metadata,
        "runtime_versions": {
            package: importlib.metadata.version(package)
            for package in ("mne", "numpy", "scipy", "scikit-learn", "pyriemann", "pandas")
        },
        "evaluation_policy": (
            "Nested subject-level repeated stratified CV. PD test subjects from the "
            "Phase 5 manifest are not loaded. All geometry references, scalers, "
            "classifier fits, subject-level calibration, and PD thresholds are "
            "derived from the corresponding outer training subjects."
        ),
    }
    (PROJECT_ROOT / "results/E2_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config/e2_epoch_aggregation.yaml",
    )
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Use the E2 epoch covariance archives after checking IDs and feature order",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Preprocess and save epoch covariance archives without running CV",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Refresh provenance metadata from the existing validated archives",
    )
    args = parser.parse_args()
    if args.metadata_only and not args.reuse_cache:
        parser.error("--metadata-only requires --reuse-cache")
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["preprocessing"]["covariance_estimator"] != "ledoit_wolf_per_epoch":
        raise ValueError("E2 currently supports only Ledoit-Wolf per-epoch covariance")
    if config["evaluation"]["classifier"] != "logistic_regression":
        raise ValueError("E2 uses one frozen L2 logistic-regression classifier family")
    if config["evaluation"]["binary_threshold_metric"] != "balanced_accuracy":
        raise ValueError("E2 binary threshold selection is fixed to balanced accuracy")
    split_path = PROJECT_ROOT / "results/E2_subject_split_manifest.csv"
    split_manifest, _ = _write_split_manifest(split_path)

    result_frames = []
    prediction_frames = []
    archive_metadata = {}
    for task, task_config in TASKS.items():
        data, archive_path = _load_or_prepare(
            task,
            task_config,
            config["preprocessing"],
            split_manifest,
            args.reuse_cache,
        )
        archive_metadata[task] = {
            "dataset": task_config["dataset"],
            **_dataset_provenance(PROJECT_ROOT / task_config["raw_dir"]),
            "subjects": len(data.participant_ids),
            "label_counts": {
                str(int(label)): int((data.labels == label).sum())
                for label in sorted(set(data.labels.tolist()))
            },
            "epoch_count_min": int(data.diagnostics["n_epochs_retained"].min()),
            "epoch_count_max": int(data.diagnostics["n_epochs_retained"].max()),
            "archive": str(archive_path.relative_to(PROJECT_ROOT)),
            "archive_sha256": _sha256(archive_path),
        }
        if args.prepare_only:
            print(
                f"{task}: prepared {len(data.participant_ids)} subjects, "
                f"{sum(map(len, data.covariances))} epochs"
            )
            continue
        if args.metadata_only:
            continue
        results, predictions = run_task_cv(
            data,
            task,
            config["evaluation"],
            {
                "airm_tolerance": 1e-7,
                "airm_max_iterations": 50,
            },
        )
        result_frames.append(results)
        prediction_frames.append(predictions)

    if args.prepare_only:
        return
    if args.metadata_only:
        _write_metadata(config, config_path, split_path, archive_metadata)
        return
    results = pd.concat(result_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    results_dir = PROJECT_ROOT / "results"
    results.to_csv(results_dir / "E2_cv_results.csv", index=False)
    predictions.to_csv(results_dir / "E2_subject_predictions.csv", index=False)
    save_comparison_figures(results, PROJECT_ROOT / "figures")
    _write_metadata(config, config_path, split_path, archive_metadata)
    print(
        results.groupby(["task", "geometry", "aggregation"]).balanced_accuracy.agg(
            ["mean", "std"]
        ).round(3).to_string()
    )


if __name__ == "__main__":
    main()

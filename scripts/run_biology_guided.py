#!/usr/bin/env python3
"""Run the frozen regional spectral-connectivity EEG validation pipeline."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.biology_guided import (
    BiologyFeatures,
    _validate_regions,
    benchmark_summary,
    connectivity_gate,
    descriptive_associations,
    load_feature_archive,
    prepare_task,
    run_benchmark,
    save_descriptive_figures,
    save_feature_archive,
)
from src.e2_epoch_aggregation import load_epoch_archive


TASKS: dict[str, dict[str, Any]] = {
    "AD_FTD_HC": {
        "dataset": "ds004504",
        "raw_dir": "data/01_raw/ds004504",
        "task": "eyesclosed",
        "label_column": "Group",
        "label_map": {"A": 0, "F": 1, "C": 2},
        "class_names": {0: "AD", 1: "FTD", 2: "HC"},
    },
    "PD_HC": {
        "dataset": "ds007526",
        "raw_dir": "data/01_raw/ds007526",
        "task": "rest",
        "label_column": "group",
        "label_map": {"HC": 0, "PD": 1},
        "class_names": {0: "HC", 1: "PD"},
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_output(directory: Path, *arguments: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(directory), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _dataset_provenance(raw_root: Path) -> dict[str, Any]:
    description_path = raw_root / "dataset_description.json"
    description = json.loads(description_path.read_text(encoding="utf-8"))
    doi = str(description.get("DatasetDOI", ""))
    sample_subject = "sub-001"
    task = "eyesclosed" if raw_root.name == "ds004504" else "rest"
    candidate_paths = {
        "raw_sample": raw_root
        / sample_subject
        / "eeg"
        / f"{sample_subject}_task-{task}_eeg.set"
    }
    if raw_root.name == "ds004504":
        candidate_paths["derivative_sample"] = (
            raw_root
            / "derivatives"
            / sample_subject
            / "eeg"
            / f"{sample_subject}_task-{task}_eeg.set"
        )
    file_identity = {}
    for label, path in candidate_paths.items():
        file_identity[label] = (
            {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            if path.is_file()
            else None
        )
    readme_path = raw_root / "README"
    if not readme_path.is_file():
        readme_path = raw_root / "README.md"
    return {
        "name": description.get("Name"),
        "dataset_doi": doi or None,
        "dataset_version": doi.rsplit(".v", maxsplit=1)[-1] if ".v" in doi else None,
        "license": description.get("License"),
        "dataset_git_revision": _git_output(raw_root, "rev-parse", "HEAD"),
        "sample_recording_identity": file_identity,
        "dataset_readme_sha256": _sha256(readme_path) if readme_path.is_file() else None,
        "selected_input_tree": (
            "BIDS raw EEG recordings (.set); raw data are used because E2 used this tree."
        ),
        "derivatives_policy": (
            "ds004504 derivatives are present but not read. The dataset README describes "
            "0.5-45 Hz Butterworth filtering, A1-A2 rereferencing, ASR, and ICA/ICLabel "
            "eye/jaw component rejection. No separate derivatives dataset_description "
            "or README was present. The matched BIDS raw recordings are the input to "
            "the frozen E2-compatible pipeline."
        ),
    }


def _read_manifest() -> pd.DataFrame:
    path = PROJECT_ROOT / "results/E2_subject_split_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required persistent E2 split manifest is missing: {path}")
    manifest = pd.read_csv(path, dtype={"participant_id": str, "dataset": str})
    required = {"participant_id", "dataset", "label", "partition", "split_seed"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Split manifest lacks required columns: {sorted(required)}")
    if manifest.duplicated(["dataset", "participant_id"]).any():
        raise ValueError("Split manifest contains duplicate dataset/subject rows")
    return manifest


def _task_subjects(
    task: str, task_config: dict[str, Any], manifest: pd.DataFrame
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    dataset = task_config["dataset"]
    raw_root = PROJECT_ROOT / task_config["raw_dir"]
    participants = pd.read_csv(raw_root / "participants.tsv", sep="\t")
    participants["participant_id"] = participants["participant_id"].astype(str)
    task_manifest = manifest.loc[manifest["dataset"] == dataset].copy()
    if task == "PD_HC":
        eligible = task_manifest.loc[task_manifest["partition"] == "development"].copy()
    else:
        eligible = task_manifest.loc[
            task_manifest["partition"] == "development_cv"
        ].copy()
    if eligible.empty:
        raise ValueError(f"No development subjects in the persistent manifest for {task}")
    joined = eligible[["participant_id", "label", "partition"]].merge(
        participants,
        on="participant_id",
        how="left",
        validate="one_to_one",
    )
    if joined[task_config["label_column"]].isna().any():
        raise ValueError(f"Participant metadata are missing for {task}")
    expected_labels = joined[task_config["label_column"]].map(task_config["label_map"])
    if expected_labels.isna().any() or not np.array_equal(
        expected_labels.to_numpy(dtype=int), joined["label"].to_numpy(dtype=int)
    ):
        raise ValueError(f"Manifest labels disagree with participant labels for {task}")
    participant_ids = joined["participant_id"].astype(str).tolist()
    if task == "PD_HC":
        excluded = task_manifest.loc[task_manifest["partition"] != "development"]
        if set(participant_ids).intersection(excluded["participant_id"].astype(str)):
            raise ValueError("A held-out PD subject entered the development feature set")
    labels = joined["label"].to_numpy(dtype=int)
    if set(np.unique(labels)) != set(task_config["label_map"].values()):
        raise ValueError(f"All configured classes are not represented in {task}")
    return participants, participant_ids, eligible


def _cache_digest(
    config_path: Path, source_path: Path, task: str, participant_ids: list[str]
) -> str:
    digest = hashlib.sha256()
    for path in (config_path, source_path):
        digest.update(path.read_bytes())
    digest.update(task.encode())
    digest.update("\n".join(participant_ids).encode())
    return digest.hexdigest()


def _load_or_prepare(
    task: str,
    task_config: dict[str, Any],
    preprocessing: dict[str, Any],
    participant_ids: list[str],
    config_path: Path,
    reuse_cache: bool,
) -> tuple[BiologyFeatures, Path]:
    dataset = task_config["dataset"]
    raw_root = PROJECT_ROOT / task_config["raw_dir"]
    participants = pd.read_csv(raw_root / "participants.tsv", sep="\t")
    cache_path = PROJECT_ROOT / f"results/biology_guided_{dataset}_features.npz"
    expected_digest = _cache_digest(
        config_path,
        PROJECT_ROOT / "src/biology_guided.py",
        task,
        participant_ids,
    )
    if reuse_cache:
        data = load_feature_archive(cache_path, expected_digest)
        if data.participant_ids.tolist() != participant_ids:
            raise ValueError(f"Feature cache subject order differs from manifest: {cache_path}")
    else:
        data = prepare_task(
            dataset,
            raw_root,
            participants,
            task_config,
            preprocessing,
            participant_ids=participant_ids,
        )
        save_feature_archive(data, cache_path, expected_digest)
    participant_labels = (
        participants.assign(participant_id=lambda frame: frame["participant_id"].astype(str))
        .set_index("participant_id")[task_config["label_column"]]
        .map(task_config["label_map"])
    )
    expected_labels = participant_labels.loc[participant_ids].to_numpy(dtype=int)
    if not np.array_equal(data.labels, expected_labels):
        raise ValueError(f"Feature cache labels disagree with dataset metadata for {task}")
    return data, cache_path


def _audit_channel_locations(
    preprocessing: dict[str, Any], task_configs: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    canonical = tuple(preprocessing["channel_mapping"]["canonical"])
    regions = preprocessing["regions"]
    region_indices = _validate_regions(canonical, regions)
    channel_regions = {
        canonical[index]: region
        for region, indices in region_indices.items()
        for index in indices
    }
    audit = []
    for task_config in task_configs.values():
        dataset = task_config["dataset"]
        raw_root = PROJECT_ROOT / task_config["raw_dir"]
        subject = "sub-001"
        eeg_dir = raw_root / subject / "eeg"
        mapping = preprocessing["channel_mapping"][dataset]
        required_names = [mapping.get(channel, channel) for channel in canonical]
        if dataset == "ds007526":
            coords_path = eeg_dir / f"{subject}_space-CapTrak_electrodes.tsv"
            coords = pd.read_csv(coords_path, sep="\t", encoding="utf-8-sig")
            available = set(coords["name"].astype(str))
            coordinate_valid = {
                name: bool(
                    np.isfinite(
                        coords.loc[coords["name"].astype(str) == mapping.get(name, name), ["x", "y", "z"]]
                        .to_numpy(dtype=float)
                    ).all()
                )
                for name in canonical
            }
            if not all(name in available for name in required_names) or not all(
                coordinate_valid.values()
            ):
                raise ValueError("The configured ds007526 channels lack CapTrak coordinates")
            evidence = "sub-001 CapTrak electrode coordinates (x/y/z in BIDS sidecar)"
        else:
            channels_path = eeg_dir / f"{subject}_task-eyesclosed_channels.tsv"
            channels = pd.read_csv(channels_path, sep="\t", encoding="utf-8-sig")
            available = set(channels["name"].astype(str))
            if not set(required_names).issubset(available):
                raise ValueError("The configured ds004504 channels are absent from channels.tsv")
            coordinate_valid = {name: None for name in canonical}
            evidence = "10-20 placement metadata and channels.tsv; no electrode coordinates"
        for name in canonical:
            audit.append(
                {
                    "dataset": dataset,
                    "canonical_channel": name,
                    "source_channel": mapping.get(name, name),
                    "region": channel_regions[name],
                    "coordinate_verified": coordinate_valid[name],
                    "evidence": evidence,
                }
            )
    return {"channels": audit, "regions": regions}


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = [str(column) for column in frame.columns]
    rows = [
        [
            str(value).replace("|", "\\|").replace("\n", " ")
            if not pd.isna(value)
            else ""
            for value in row
        ]
        for row in frame.itertuples(index=False, name=None)
    ]
    widths = [
        max(len(columns[index]), *(len(row[index]) for row in rows))
        for index in range(len(columns))
    ]
    header = "| " + " | ".join(
        columns[index].ljust(widths[index]) for index in range(len(columns))
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _write_stage1_report(
    data_by_task: dict[str, BiologyFeatures],
    gate_pass: bool,
    gate_frame: pd.DataFrame,
    location_audit: dict[str, Any],
    association_frame: pd.DataFrame,
    config: dict[str, Any],
    provenance: dict[str, Any],
) -> None:
    regions = location_audit["regions"]
    membership = pd.DataFrame(
        [
            {"region": region, "channels": ", ".join(channels)}
            for region, channels in regions.items()
        ]
    )
    selected_provenance = pd.DataFrame(
        [
            {
                "task": task,
                "dataset": TASKS[task]["dataset"],
                "DOI/version": provenance[task]["dataset_doi"],
                "input tree": provenance[task]["selected_input_tree"],
                "subjects": len(data.participant_ids),
                "class counts": json.dumps(
                    {
                        TASKS[task]["class_names"][int(label)]: int(
                            np.sum(data.labels == label)
                        )
                        for label in sorted(np.unique(data.labels))
                    },
                    sort_keys=True,
                ),
            }
            for task, data in data_by_task.items()
        ]
    )
    metadata_features = association_frame.loc[
        association_frame["feature_type"] == "connectivity"
    ]
    median_associations = (
        metadata_features.groupby("covariate")["spearman_rho"]
        .agg(["count", "median"])
        .reset_index()
        if not metadata_features.empty
        else pd.DataFrame(columns=["covariate", "count", "median"])
    )
    diagnostic_summary = []
    for task, data in data_by_task.items():
        diagnostic_summary.append(
            {
                "task": task,
                "n_channels": int(data.diagnostics["n_channels"].iloc[0]),
                "retained_epochs_median": float(
                    data.diagnostics["n_epochs_retained"].median()
                ),
                "retained_epochs_min": int(data.diagnostics["n_epochs_retained"].min()),
                "retained_epochs_max": int(data.diagnostics["n_epochs_retained"].max()),
                "rejected_epochs": int(data.diagnostics["n_epochs_rejected"].sum()),
                "measurable_alpha_peak_fraction": float(
                    data.diagnostics["posterior_alpha_peak_measurable"].mean()
                ),
                "spectral_feature_dimension": data.spectral.shape[1],
                "connectivity_feature_dimension": data.connectivity.shape[1],
                "feature_matrix_memory_mb": (
                    data.spectral.nbytes + data.connectivity.nbytes
                )
                / (1024**2),
            }
        )
    status = "PASS" if gate_pass else "FAIL"
    report = f"""# Regional Feature Validation

## Status

**Connectivity reliability gate: {status}.** Stage 2 model benchmarking is {"" if gate_pass else "not "}permitted by the frozen gate. These are development-cohort descriptive results only.

## Dataset, provenance and input choice

{_markdown_table(selected_provenance)}

The pipeline reads BIDS raw EEGLAB `.set` files. For ds004504, both raw and derivative recordings are present; the raw tree is selected because the preceding E2 pipeline used it, and derivatives are not mixed into this analysis. The dataset README describes derivative processing as 0.5–45 Hz Butterworth filtering, A1–A2 rereferencing, ASR, and ICA/ICLabel eye/jaw component rejection; no derivative-specific dataset description or README is present in this checkout. Sample raw/derivative `.set` hashes, dataset README hash, and dataset Git revisions are recorded in the provenance metadata. The AD raw metadata reports 500 Hz, 19 channels, continuous eyes-closed recording and a 10-20 placement. The PD raw metadata reports 250 Hz, 65 EEG channels, continuous resting-state recording; sample-subject CapTrak coordinates verify the configured locations. Signal values are read by MNE in SI units (V), resampled to 250 Hz if required, and channel names/order are explicitly checked.

## Canonical regions and channel harmonization

{_markdown_table(membership)}

The frozen canonical channel order has {len(config["preprocessing"]["channel_mapping"]["canonical"])} electrodes. The only task adapter is channel naming: ds007526 T7/T8/P7/P8 map to canonical T3/T4/T5/T6. All 18 channels must exist; no channel is silently dropped or substituted. Each channel appears in exactly one region. ds007526 electrode coordinates are verified against `sub-001_space-CapTrak_electrodes.tsv`; ds004504 uses the dataset's 10-20 placement metadata and channel sidecar, with no measured coordinate sidecar asserted.

## Frozen feature definitions

- Shared preprocessing: {config["preprocessing"]["sampling_rate_hz"]} Hz; {config["preprocessing"]["filter_hz"][0]}–{config["preprocessing"]["filter_hz"][1]} Hz; {config["preprocessing"]["epoch_duration_seconds"]}-second non-overlapping epochs; four fixed bands ({", ".join(config["preprocessing"]["bands_hz"])}).
- B1 spectral features: region-wise log relative band power; within-band pairwise regional log-power contrasts; posterior alpha peak frequency and its measurable flag.
- B2 connectivity features: region-pair mean debiased squared wPLI (`dwPLI2_debiased`) from epoch-level imaginary cross-spectra after DPSS multitaper averaging; each band and each of the 15 within-/between-region pairs is represented.
- Connectivity estimator: per frequency, `((sum(Im CSD))^2 - sum((Im CSD)^2)) / ((sum(|Im CSD|))^2 - sum((Im CSD)^2))`; band and regional values are arithmetic means. The estimator can be negative after debiasing and is not interpreted as a conventional nonnegative edge weight.
- The debiased estimator follows Vinck et al. (2011), DOI [10.1016/j.neuroimage.2011.01.055](https://doi.org/10.1016/j.neuroimage.2011.01.055). Synthetic unit tests verify non-zero phase-lag response and near-zero response for zero-lag signals.

## Epoch and feature diagnostics

{_markdown_table(pd.DataFrame(diagnostic_summary).round(3))}

No artifact-based epoch rejection is applied in this frozen pipeline; `n_epochs_rejected=0` means none were removed by a rejection rule. Incomplete trailing samples are recorded separately. Alpha peak measurability uses the configured prominence-ratio screen and is descriptive, not a clinical biomarker.

## Reliability gate

Frozen criteria: median split-half Spearman at least {config["connectivity_gate"]["minimum_median_split_half_spearman"]}; at least {config["connectivity_gate"]["minimum_fraction_positive_reliability"]:.0%} positive subject reliabilities; all subject reliabilities finite and missing connectivity fraction at most {config["connectivity_gate"]["maximum_missing_feature_fraction"]:.0%}.

{_markdown_table(gate_frame.round(3))}

If any task fails, all Stage 2 comparisons stop. Gate results are not used to optimize features or thresholds.

## Descriptive covariate checks

Median feature-wise Spearman associations for connectivity features are summarized below. These are exploratory associations within development subjects, not confounder adjustment or causal estimates.

{_markdown_table(median_associations.round(3))}

Full per-subject diagnostics and feature/covariate correlations are saved under `results/`.
"""
    report_path = PROJECT_ROOT / "reports/regional_feature_validation.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")


def _write_benchmark_reports(
    results: pd.DataFrame,
    predictions: pd.DataFrame,
    paired: pd.DataFrame,
    b3_decision: dict[str, Any],
    gate_pass: bool,
) -> str:
    if results.empty or predictions.empty:
        decision = (
            "C — connectivity was not retained: the Stage 1 reliability gate failed, "
            "so predictive contribution is inconclusive rather than evidence of no value."
        )
        summary = pd.DataFrame()
        paired = pd.DataFrame()
    else:
        grouped = (
            results.groupby(["task", "branch"])[
                [
                    "balanced_accuracy",
                    "macro_f1",
                    "auroc",
                    "auprc",
                    "multiclass_auroc_macro_ovr",
                    "brier_score",
                    "feature_dimension",
                    "fit_runtime_seconds",
                ]
            ]
            .agg(["mean", "std"])
            .reset_index()
        )
        grouped.columns = [
            "_".join(str(part) for part in column if str(part))
            if isinstance(column, tuple)
            else str(column)
            for column in grouped.columns
        ]
        summary = grouped.round(3)
        recall_rows = []
        for task, task_config in TASKS.items():
            task_results = results.loc[results["task"] == task]
            for label, class_name in task_config["class_names"].items():
                column = f"recall_class_{label}"
                for branch, branch_results in task_results.groupby("branch"):
                    recall_rows.append(
                        {
                            "task": task,
                            "branch": branch,
                            "class": class_name,
                            "recall_mean": float(branch_results[column].mean()),
                            "recall_std": float(branch_results[column].std()),
                        }
                    )
        classwise_summary = pd.DataFrame(recall_rows).round(3)
        b2 = paired.loc[
            paired["comparison"] == "B2_spectral_connectivity_minus_B1_spectral"
        ]
        if len(b2) == 2 and (b2["subject_bootstrap_95ci_lower"] > 0).all():
            decision = "A — regional connectivity adds consistent development-CV value on both tasks."
        elif len(b2) == 2 and (
            b2["mean_subject_correctness_difference"] > 0
        ).any():
            decision = "B — connectivity effects are task-dependent or uncertain across tasks."
        else:
            decision = "C — no reliable cross-task contribution was demonstrated for connectivity."
        selected_splits = sum(b3_decision["shared_outer_training_gate"])
        if selected_splits:
            decision += (
                f" The fold-local inner-CV policy selected the optional SPD branch "
                f"on {selected_splits} shared outer splits and fell back to B2 otherwise."
            )
        else:
            decision += " The fold-local inner-CV policy selected no SPD branch."
    if results.empty or predictions.empty:
        classwise_summary = pd.DataFrame(
            columns=["task", "branch", "class", "recall_mean", "recall_std"]
        )
    (PROJECT_ROOT / "results/biology_guided_benchmark.csv").parent.mkdir(
        parents=True, exist_ok=True
    )
    results.to_csv(PROJECT_ROOT / "results/biology_guided_benchmark.csv", index=False)
    predictions.to_csv(
        PROJECT_ROOT / "results/biology_guided_subject_predictions.csv", index=False
    )
    if predictions.empty:
        paired_predictions = pd.DataFrame(
            columns=[
                "task",
                "participant_id",
                "true_label",
                "repeat",
                "fold",
                "probability_class_order",
            ]
        )
    else:
        if predictions.empty:
            paired_predictions = pd.DataFrame(
                columns=[
                    "task",
                    "participant_id",
                    "true_label",
                    "repeat",
                    "fold",
                    "probability_class_order",
                ]
            )
        else:
            paired_predictions = predictions.pivot_table(
                index=[
                    "task",
                    "participant_id",
                    "true_label",
                    "repeat",
                    "fold",
                    "probability_class_order",
                ],
                columns="branch",
                values=["predicted_label", "probabilities"],
                aggfunc="first",
            )
            paired_predictions.columns = [
                f"{branch}_{value}" for value, branch in paired_predictions.columns
            ]
            paired_predictions = paired_predictions.reset_index()
    paired_predictions.to_csv(
        PROJECT_ROOT / "results/paired_subject_predictions.csv", index=False
    )
    paired.to_csv(PROJECT_ROOT / "results/biology_guided_paired_summary.csv", index=False)
    (PROJECT_ROOT / "results/biology_guided_b3_gate.json").write_text(
        json.dumps(b3_decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    report = f"""# Biology-Guided EEG Benchmark

## Status and decision

**Stage 1 connectivity gate:** {"PASS" if gate_pass else "FAIL"}.  
**Research decision:** {decision}

Development-CV results only; neither task's outcomes establish clinical utility or independent-cohort generalization. The ds007526 holdout subjects were not loaded or evaluated.

## Protocol

B1 (regional spectral features) and B2 (the identical spectral features plus regional debiased squared wPLI) use the same repeated stratified subject-level outer folds, inner-CV logistic-regression C selection, branch-local imputation/scaling, and subject-level outputs. PD thresholds are selected from outer-training cross-fitted predictions only; AD/FTD/HC uses argmax. All feature branch scalers and the optional SPD Log-Euclidean reference are fitted on each training partition only.

Probability vectors are ordered by ascending integer label: AD/FTD/HC `[0, 1, 2]` = AD/FTD/HC; PD/HC `[0, 1]` = HC/PD. Three-class AUROC is macro one-vs-rest; binary AUROC/AUPRC treat PD (label 1) as positive.

The optional SPD branch gate uses only inner out-of-fold B1/B2 predictions within each outer training split. It requires the configured number of improved inner folds, positive mean balanced-accuracy change, and no excessive disease-recall loss. Each outer split independently selects B3 or falls back to B2; no split borrows gate evidence from another outer split and no outer-held-out labels are used for architecture selection.

## Fold-level results

{_markdown_table(summary)}

## Class-wise recall

{_markdown_table(classwise_summary)}

## Paired subject-level results

Bootstrap intervals resample subjects, averaging each subject's repeated-fold correctness before resampling.

{_markdown_table(paired.round(3) if not paired.empty else paired)}

## Optional B3 gate

`results/biology_guided_b3_gate.json` records fold-local selection evidence. The reported `B2_or_B3_inner_gated` policy uses B3 only on outer splits whose training-only gate passes and uses B2 otherwise. The policy therefore retains every outer test fold without selecting an architecture based on outer outcomes.

## Interpretation limits

These are nested development-CV estimates on harmonized datasets. Repeated folds are not independent replicates. Descriptive covariate correlations are not causal evidence. Any retained architecture requires a separately frozen evaluation on an independent cohort.

Fold-level resource fields report feature dimension and classifier fit time. The Stage 1 table reports in-memory spectral/connectivity feature matrix size. Actual dependency versions and any differences from pinned requirements are in `results/biology_guided_metadata.json`.
"""
    report_path = PROJECT_ROOT / "reports/biology_guided_benchmark.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return decision


def _write_design_reports(
    decision: str, gate_pass: bool, metadata_path: Path
) -> None:
    citation = (
        "Vinck, M. et al. (2011). An improved index of phase-synchronization for "
        "electrophysiological data in the presence of volume-conduction, noise and "
        "sample-size bias. NeuroImage 55(4), 1548–1565. "
        "https://doi.org/10.1016/j.neuroimage.2011.01.055"
    )
    design = f"""# Biology-Guided Unified EEG Design

## Frozen shared architecture

The same five-region, 18-channel mapping and preprocessing are used for ds004504 and ds007526. Dataset adapters only handle source channel aliases and task labels. B1 comprises regional log-relative band power, prespecified regional spectral contrasts, and a screened posterior alpha peak. B2 appends band-specific regional debiased squared wPLI. The primary classifier is L2 logistic regression with branch-local training-fold imputation and standardization, selected over the frozen C grid in inner subject-level CV. Binary PD/HC thresholds are selected from inner out-of-fold predictions; three-class AD/FTD/HC uses argmax.

The evaluation is repeated nested subject-level stratified CV. Subject IDs from `results/E2_subject_split_manifest.csv` are the source of truth. AD/FTD/HC uses development-CV subjects only; PD/HC uses only subjects in the existing `development` partition. The pre-existing PD test partition is excluded from feature extraction, threshold selection and model selection.

## Staged decisions

1. Channel mapping and data provenance are checked before feature extraction.
2. The prespecified split-half connectivity reliability gate controls whether model comparisons proceed.
3. B1 and B2 use identical outer/inner splits and metrics. Subject-level paired predictions and uncertainty are retained.
4. The optional Log-Euclidean SPD branch is only fitted with training-subject covariance references. Each outer split selects B3 only when its own training-only inner-CV gate passes; otherwise the same evaluation policy falls back to B2.

**Current implementation status:** {"connectivity reliability passed" if gate_pass else "connectivity reliability failed; the predictive architecture gate did not open"}.  
**Current decision:** {decision}

## Research basis and limits

The debiased squared wPLI estimator is based on:

> {citation}

The predeclared regional groupings are a coarse scalp-topography organization, not source localization or proof of anatomical connectivity. The estimator is sensor-level functional connectivity and does not establish causal or directed neural interactions. No component is described as clinically diagnostic. Development-CV findings require independent-cohort validation.

## Reproducibility

Configuration, manifest, input dataset version/provenance, repository revision, dependency versions and input/cache hashes are recorded in `{metadata_path.relative_to(PROJECT_ROOT)}`. Feature caches, subject diagnostics, fold metrics, paired predictions and figures are stored separately from the historical E2/Phase 6 outputs.
"""
    path = PROJECT_ROOT / "reports/biology_guided_design.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(design, encoding="utf-8")

    contribution = f"""# Contribution Assessment

## Decision

{decision}

## Evidence and gate

- Stage 1 connectivity reliability gate: {"PASS" if gate_pass else "FAIL"}.
- Connectivity feature maps and subject-level diagnostics are descriptive only.
- Stage 2 paired outer-fold results, if available, are in `results/biology_guided_benchmark.csv` and `results/paired_subject_predictions.csv`.
- Optional SPD inclusion is controlled by inner-CV evidence only; its full gate trace is in `results/biology_guided_b3_gate.json`.
- No independent test set was accessed. The historical ds007526 holdout is not evidence in this report.

## Contribution limits

An unpassed reliability gate prevents the conclusion that connectivity lacks predictive information; the result is inconclusive and the added branch is not retained. If the gate passes, task-specific and fold-wise changes are reported without attributing causal meaning to age, sex, artifact, or signal-quality subgroups. No accuracy or recall result alone establishes clinical utility.
"""
    (PROJECT_ROOT / "reports/contribution_assessment.md").write_text(
        contribution, encoding="utf-8"
    )


def _write_metadata(
    config_path: Path,
    manifest_path: Path,
    data_by_task: dict[str, BiologyFeatures],
    cache_paths: dict[str, Path],
    provenance: dict[str, Any],
    gate_pass: bool,
    gate_frame: pd.DataFrame,
) -> Path:
    status = _git_output(PROJECT_ROOT, "status", "--porcelain")
    metadata = {
        "config": yaml.safe_load(config_path.read_text(encoding="utf-8")),
        "config_sha256": _sha256(config_path),
        "repository_revision": _git_output(PROJECT_ROOT, "rev-parse", "HEAD"),
        "repository_worktree_dirty": bool(status),
        "source_sha256": {
            "src/biology_guided.py": _sha256(PROJECT_ROOT / "src/biology_guided.py"),
            "scripts/run_biology_guided.py": _sha256(Path(__file__)),
        },
        "split_manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
        "split_manifest_sha256": _sha256(manifest_path),
        "datasets": {
            task: {
                **provenance[task],
                "class_mapping": {
                    str(label): name
                    for label, name in TASKS[task]["class_names"].items()
                },
                "class_mapping": {
                    str(label): name
                    for label, name in TASKS[task]["class_names"].items()
                },
                "subjects": len(data.participant_ids),
                "labels": {
                    TASKS[task]["class_names"][int(label)]: int(np.sum(data.labels == label))
                    for label in sorted(np.unique(data.labels))
                },
                "cache": str(cache_paths[task].relative_to(PROJECT_ROOT)),
                "cache_sha256": _sha256(cache_paths[task]),
            }
            for task, data in data_by_task.items()
        },
        "connectivity_gate_pass": gate_pass,
        "connectivity_gate": gate_frame.to_dict(orient="records"),
        "runtime_versions": {
            package: importlib.metadata.version(package)
            for package in (
                "mne",
                "numpy",
                "scipy",
                "scikit-learn",
                "pandas",
                "matplotlib",
                "PyYAML",
            )
        },
        "heldout_policy": (
            "Only participants assigned to development partitions by the persistent "
            "E2 subject manifest enter feature extraction. No ds007526 test subject is loaded."
        ),
    }
    path = PROJECT_ROOT / "results/biology_guided_metadata.json"
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _write_skipped_results(reason: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_rows = [
        {"task": task, "branch": branch, "status": "NOT_RUN", "reason": reason}
        for task in TASKS
        for branch in ("B1_spectral", "B2_spectral_connectivity", "B3_spectral_connectivity_spd")
    ]
    prediction_columns = [
        "task",
        "branch",
        "participant_id",
        "true_label",
        "predicted_label",
        "probabilities",
        "status",
    ]
    return pd.DataFrame(result_rows), pd.DataFrame(columns=prediction_columns)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config/biology_guided.yaml",
    )
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Load feature archives only after checking config/source hashes and subject IDs",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Extract and save features/diagnostics without the reliability gate or CV",
    )
    parser.add_argument(
        "--smoke-subjects",
        type=int,
        default=0,
        help="Prepare only the first N development subjects per task and save smoke outputs separately",
    )
    args = parser.parse_args()
    if args.smoke_subjects < 0:
        parser.error("--smoke-subjects must be non-negative")
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    preprocessing = config["preprocessing"]
    manifest = _read_manifest()
    manifest_path = PROJECT_ROOT / "results/biology_guided_subject_split_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    task_ids = {}
    task_participants = {}
    for task, task_config in TASKS.items():
        participants, ids, _ = _task_subjects(task, task_config, manifest)
        if args.smoke_subjects:
            ids = ids[: args.smoke_subjects]
        task_participants[task] = participants
        task_ids[task] = ids

    if args.smoke_subjects:
        smoke_data = {}
        for task, task_config in TASKS.items():
            smoke_data[task] = prepare_task(
                task_config["dataset"],
                PROJECT_ROOT / task_config["raw_dir"],
                task_participants[task],
                task_config,
                preprocessing,
                participant_ids=task_ids[task],
            )
            path = PROJECT_ROOT / (
                f"results/biology_guided_smoke_{task_config['dataset']}_features.npz"
            )
            save_feature_archive(
                smoke_data[task],
                path,
                _cache_digest(
                    config_path,
                    PROJECT_ROOT / "src/biology_guided.py",
                    task,
                    task_ids[task],
                ),
            )
        gate_pass, gate_frame = connectivity_gate(
            smoke_data, config["connectivity_gate"]
        )
        gate_frame.to_csv(
            PROJECT_ROOT / "results/biology_guided_smoke_gate.csv", index=False
        )
        (PROJECT_ROOT / "results/biology_guided_smoke.json").write_text(
            json.dumps(
                {
                    "warning": "Smoke-subset reliability is not the full Stage 1 gate.",
                    "subjects_per_task": args.smoke_subjects,
                    "gate": gate_frame.to_dict(orient="records"),
                    "gate_pass_on_smoke_subset": gate_pass,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return

    if args.prepare_only:
        for task, task_config in TASKS.items():
            data = prepare_task(
                task_config["dataset"],
                PROJECT_ROOT / task_config["raw_dir"],
                task_participants[task],
                task_config,
                preprocessing,
                participant_ids=task_ids[task],
            )
            path = PROJECT_ROOT / f"results/biology_guided_{task_config['dataset']}_features.npz"
            save_feature_archive(
                data,
                path,
                _cache_digest(
                    config_path,
                    PROJECT_ROOT / "src/biology_guided.py",
                    task,
                    task_ids[task],
                ),
            )
            print(f"{task}: saved features for {len(data.participant_ids)} subjects")
        return

    data_by_task: dict[str, BiologyFeatures] = {}
    cache_paths: dict[str, Path] = {}
    for task, task_config in TASKS.items():
        data, path = _load_or_prepare(
            task,
            task_config,
            preprocessing,
            task_ids[task],
            config_path,
            args.reuse_cache,
        )
        data_by_task[task] = data
        cache_paths[task] = path

    for task, data in data_by_task.items():
        expected = set(task_ids[task])
        if set(data.participant_ids) != expected:
            raise ValueError(f"Feature subject IDs differ from manifest for {task}")
        data.diagnostics.to_csv(
            PROJECT_ROOT
            / f"results/biology_guided_{TASKS[task]['dataset']}_diagnostics.csv",
            index=False,
        )

    gate_pass, gate_frame = connectivity_gate(
        data_by_task, config["connectivity_gate"]
    )
    gate_frame.to_csv(
        PROJECT_ROOT / "results/biology_guided_connectivity_gate.csv", index=False
    )
    location_audit = _audit_channel_locations(preprocessing, TASKS)
    (PROJECT_ROOT / "results/biology_guided_channel_audit.json").write_text(
        json.dumps(location_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    association_frame = descriptive_associations(data_by_task)
    association_frame.to_csv(
        PROJECT_ROOT / "results/biology_guided_descriptive_associations.csv",
        index=False,
    )
    save_descriptive_figures(data_by_task, PROJECT_ROOT / "figures")
    provenance = {
        task: _dataset_provenance(PROJECT_ROOT / task_config["raw_dir"])
        for task, task_config in TASKS.items()
    }
    _write_stage1_report(
        data_by_task,
        gate_pass,
        gate_frame,
        location_audit,
        association_frame,
        config,
        provenance,
    )
    metadata_path = _write_metadata(
        config_path,
        manifest_path,
        data_by_task,
        cache_paths,
        provenance,
        gate_pass,
        gate_frame,
    )

    if gate_pass:
        covariance_by_task = {}
        for task, task_config in TASKS.items():
            archive = load_epoch_archive(
                PROJECT_ROOT
                / f"results/E2_{task_config['dataset']}_epoch_covariances.npz"
            )
            if archive.participant_ids.tolist() != data_by_task[task].participant_ids.tolist():
                raise ValueError(f"E2 covariance archive IDs do not align for {task}")
            covariance_by_task[task] = archive
        results, predictions, b3_decision = run_benchmark(
            data_by_task,
            config["evaluation"],
            config["evaluation"]["b3_gate"],
            covariance_by_task,
        )
        results, paired = benchmark_summary(
            results,
            predictions,
            int(config["evaluation"]["paired_bootstrap_iterations"]),
            int(config["evaluation"]["paired_bootstrap_seed"]),
        )
        for task, task_config in TASKS.items():
            task_mask = predictions["task"] == task
            predictions.loc[task_mask, "probability_class_order"] = json.dumps(
                [
                    task_config["class_names"][label]
                    for label in sorted(task_config["class_names"])
                ]
            )
            result_mask = results["task"] == task
            results.loc[result_mask, "class_label_mapping"] = json.dumps(
                task_config["class_names"], sort_keys=True
            )
        for task, task_config in TASKS.items():
            task_mask = predictions["task"] == task
            predictions.loc[task_mask, "probability_class_order"] = json.dumps(
                [
                    task_config["class_names"][label]
                    for label in sorted(task_config["class_names"])
                ]
            )
            result_mask = results["task"] == task
            results.loc[result_mask, "class_label_mapping"] = json.dumps(
                task_config["class_names"], sort_keys=True
            )
    else:
        reason = "Stage 1 connectivity reliability gate failed; model comparisons stopped."
        results, predictions = _write_skipped_results(reason)
        paired = pd.DataFrame()
        b3_decision = {
            "run_b3": False,
            "data_gate_pass": False,
            "reason": reason,
            "selection_data_policy": "No model-selection data were used.",
        }

    decision = _write_benchmark_reports(
        results, predictions, paired, b3_decision, gate_pass
    )
    _write_design_reports(decision, gate_pass, metadata_path)
    print(gate_frame.to_string(index=False))
    print(decision)


if __name__ == "__main__":
    main()

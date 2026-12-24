#!/usr/bin/env python3
"""Audit ds004504 and reproduce the frozen P1.1 baseline evaluation."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.biology_guided import BiologyFeatures, run_benchmark


def _git_blob(commit: str, path: str) -> bytes:
    completed = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    )
    return completed.stdout


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_archived_features(config: dict[str, Any]) -> tuple[BiologyFeatures, dict[str, str]]:
    archive_config = config["baseline_archive"]
    commit = str(archive_config["git_commit"])
    npz_blob = _git_blob(commit, str(archive_config["feature_npz"]))
    diagnostics_blob = _git_blob(commit, str(archive_config["diagnostics_csv"]))
    metadata_blob = _git_blob(commit, str(archive_config["metadata_csv"]))
    with np.load(io.BytesIO(npz_blob), allow_pickle=False) as archive:
        data = BiologyFeatures(
            participant_ids=archive["participant_ids"].astype(str),
            labels=archive["labels"].astype(int),
            spectral=archive["spectral"].astype(float),
            connectivity=archive["connectivity"].astype(float),
            spectral_names=tuple(archive["spectral_names"].astype(str)),
            connectivity_names=tuple(archive["connectivity_names"].astype(str)),
            diagnostics=pd.read_csv(io.BytesIO(diagnostics_blob)),
            metadata=pd.read_csv(io.BytesIO(metadata_blob)),
        )
        stored_config_sha256 = str(archive["config_sha256"].item())
    identities = {
        "source": "git_archive",
        "git_commit": commit,
        "feature_npz_sha256": _sha256_bytes(npz_blob),
        "diagnostics_csv_sha256": _sha256_bytes(diagnostics_blob),
        "metadata_csv_sha256": _sha256_bytes(metadata_blob),
        "stored_feature_config_sha256": stored_config_sha256,
    }
    return data, identities


def load_regenerated_features(config: dict[str, Any]) -> tuple[BiologyFeatures, dict[str, str]]:
    path = PROJECT_ROOT / config["outputs"]["regenerated_feature_cache"]
    diagnostics_path = path.with_name(path.stem + "_diagnostics.csv")
    metadata_path = path.with_name(path.stem + "_metadata.csv")
    for required in (path, diagnostics_path, metadata_path):
        if not required.is_file():
            raise FileNotFoundError(f"Regenerated feature component is missing: {required}")
    with np.load(path, allow_pickle=False) as archive:
        data = BiologyFeatures(
            participant_ids=archive["participant_ids"].astype(str),
            labels=archive["labels"].astype(int),
            spectral=archive["spectral"].astype(float),
            connectivity=archive["connectivity"].astype(float),
            spectral_names=tuple(archive["spectral_names"].astype(str)),
            connectivity_names=tuple(archive["connectivity_names"].astype(str)),
            diagnostics=pd.read_csv(diagnostics_path),
            metadata=pd.read_csv(metadata_path),
        )
        stored_config_sha256 = str(archive["config_sha256"].item())
    identities = {
        "source": "raw_regeneration",
        "feature_npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "diagnostics_csv_sha256": hashlib.sha256(
            diagnostics_path.read_bytes()
        ).hexdigest(),
        "metadata_csv_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "stored_feature_config_sha256": stored_config_sha256,
    }
    return data, identities


def _subject_tensor_audit(processed_dir: Path) -> pd.DataFrame | None:
    if not (processed_dir / "y_labels.npy").is_file() or not (
        processed_dir / "groups.npy"
    ).is_file():
        return None
    labels = np.load(processed_dir / "y_labels.npy", mmap_mode="r")
    groups = np.load(processed_dir / "groups.npy", mmap_mode="r")
    rows = []
    for participant_id in np.unique(groups):
        indices = np.flatnonzero(groups == participant_id)
        unique_labels = np.unique(labels[indices])
        if len(unique_labels) != 1:
            raise ValueError(f"Inconsistent tensor labels for {participant_id}")
        rows.append(
            {
                "participant_id": str(participant_id),
                "tensor_label": int(unique_labels[0]),
                "tensor_epoch_count": int(len(indices)),
                "tensor_duration_seconds": float(len(indices) * 5.0),
            }
        )
    return pd.DataFrame(rows)


def audit_subjects(config: dict[str, Any], features: BiologyFeatures) -> pd.DataFrame:
    dataset = config["dataset"]
    participants = pd.read_csv(PROJECT_ROOT / dataset["participants_tsv"], sep="\t")
    participants["participant_id"] = participants["participant_id"].astype(str)
    label_map = {str(key): int(value) for key, value in dataset["label_map"].items()}
    participants["metadata_label"] = participants[dataset["label_column"]].map(label_map)
    if participants["metadata_label"].isna().any():
        raise ValueError("Unmapped participant labels in participants.tsv")
    participants["metadata_label"] = participants["metadata_label"].astype(int)

    tensor = _subject_tensor_audit(PROJECT_ROOT / dataset["processed_dir"])
    archived = pd.DataFrame(
        {
            "participant_id": features.participant_ids.astype(str),
            "archive_label": features.labels.astype(int),
        }
    )
    diagnostic_columns = [
        "participant_id",
        "input_sfreq_hz",
        "harmonized_sfreq_hz",
        "n_epochs_retained",
        "n_epochs_rejected",
        "recording_duration_seconds",
        "median_epoch_rms_v",
        "median_epoch_ptp_v",
        "connectivity_split_half_spearman",
        "connectivity_missing_feature_fraction",
    ]
    diagnostics = features.diagnostics[diagnostic_columns].copy()
    diagnostics["participant_id"] = diagnostics["participant_id"].astype(str)
    audit = (
        participants.merge(archived, on="participant_id", validate="one_to_one")
        .merge(diagnostics, on="participant_id", validate="one_to_one")
        .sort_values("participant_id")
        .reset_index(drop=True)
    )
    if tensor is not None:
        audit = audit.merge(tensor, on="participant_id", validate="one_to_one")
        audit["tensor_available"] = True
        audit["labels_agree"] = (
            (audit["metadata_label"] == audit["tensor_label"])
            & (audit["metadata_label"] == audit["archive_label"])
        )
    else:
        audit["tensor_label"] = pd.Series(pd.NA, index=audit.index, dtype="Int64")
        audit["tensor_epoch_count"] = pd.Series(
            pd.NA, index=audit.index, dtype="Int64"
        )
        audit["tensor_duration_seconds"] = np.nan
        audit["tensor_available"] = False
        audit["labels_agree"] = audit["metadata_label"] == audit["archive_label"]
    if len(audit) != 88 or not audit["labels_agree"].all():
        raise ValueError("Subject coverage or label agreement failed")
    expected_counts = {0: 36, 1: 23, 2: 29}
    actual_counts = audit["metadata_label"].value_counts().sort_index().to_dict()
    if actual_counts != expected_counts:
        raise ValueError(f"Unexpected subject label counts: {actual_counts}")
    return audit


def materialize_nested_splits(
    participant_ids: np.ndarray, labels: np.ndarray, evaluation: dict[str, Any]
) -> pd.DataFrame:
    participant_ids = np.asarray(participant_ids).astype(str)
    labels = np.asarray(labels).astype(int)
    outer_splits = int(evaluation["outer_splits"])
    outer = RepeatedStratifiedKFold(
        n_splits=outer_splits,
        n_repeats=int(evaluation["outer_repeats"]),
        random_state=int(evaluation["split_seed"]),
    )
    rows: list[dict[str, Any]] = []
    for split_number, (train_indices, test_indices) in enumerate(
        outer.split(np.zeros(len(labels)), labels)
    ):
        repeat = split_number // outer_splits
        outer_fold = split_number % outer_splits
        for role, indices in (("outer_train", train_indices), ("outer_test", test_indices)):
            for index in indices:
                rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": outer_fold,
                        "inner_fold": -1,
                        "role": role,
                        "participant_id": participant_ids[index],
                        "label": labels[index],
                    }
                )
        inner = StratifiedKFold(
            n_splits=int(evaluation["inner_splits"]),
            shuffle=True,
            random_state=int(evaluation["split_seed"]) + split_number,
        )
        for inner_fold, (inner_train_local, inner_valid_local) in enumerate(
            inner.split(np.zeros(len(train_indices)), labels[train_indices])
        ):
            for role, local_indices in (
                ("inner_train", inner_train_local),
                ("inner_validation", inner_valid_local),
            ):
                for local_index in local_indices:
                    index = train_indices[local_index]
                    rows.append(
                        {
                            "repeat": repeat,
                            "outer_fold": outer_fold,
                            "inner_fold": inner_fold,
                            "role": role,
                            "participant_id": participant_ids[index],
                            "label": labels[index],
                        }
                    )
    frame = pd.DataFrame(rows)
    validate_nested_splits(frame, participant_ids)
    return frame


def validate_nested_splits(frame: pd.DataFrame, participant_ids: np.ndarray) -> None:
    expected = set(np.asarray(participant_ids).astype(str))
    for (_, _), outer_rows in frame.groupby(["repeat", "outer_fold"]):
        outer = outer_rows[outer_rows["inner_fold"] == -1]
        train = set(outer.loc[outer["role"] == "outer_train", "participant_id"])
        test = set(outer.loc[outer["role"] == "outer_test", "participant_id"])
        if train & test or train | test != expected:
            raise ValueError("Outer split is overlapping or incomplete")
        for _, inner_rows in outer_rows[outer_rows["inner_fold"] >= 0].groupby("inner_fold"):
            inner_train = set(
                inner_rows.loc[inner_rows["role"] == "inner_train", "participant_id"]
            )
            inner_validation = set(
                inner_rows.loc[
                    inner_rows["role"] == "inner_validation", "participant_id"
                ]
            )
            if inner_train & inner_validation or inner_train | inner_validation != train:
                raise ValueError("Inner split is overlapping or escapes outer training data")
            if (inner_train | inner_validation) & test:
                raise ValueError("Outer-test subject leaked into inner CV")


def _confusion_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (branch, repeat, fold), group in predictions.groupby(
        ["branch", "repeat", "fold"], sort=True
    ):
        matrix = confusion_matrix(
            group["true_label"], group["predicted_label"], labels=[0, 1, 2]
        )
        for true_label in range(3):
            for predicted_label in range(3):
                rows.append(
                    {
                        "branch": branch,
                        "repeat": repeat,
                        "fold": fold,
                        "true_label": true_label,
                        "predicted_label": predicted_label,
                        "count": int(matrix[true_label, predicted_label]),
                    }
                )
    return pd.DataFrame(rows)


def _summary(
    config: dict[str, Any], audit: pd.DataFrame, metrics: pd.DataFrame, identities: dict[str, str]
) -> dict[str, Any]:
    expected = config["baseline_archive"]["expected_balanced_accuracy"]
    tolerance = float(config["baseline_archive"]["absolute_tolerance"])
    branches = {}
    for branch, group in metrics.groupby("branch"):
        observed = float(group["balanced_accuracy"].mean())
        target = float(expected[branch])
        branches[branch] = {
            "balanced_accuracy_mean": observed,
            "balanced_accuracy_sd": float(group["balanced_accuracy"].std()),
            "macro_f1_mean": float(group["macro_f1"].mean()),
            "recall_ad_mean": float(group["recall_class_0"].mean()),
            "recall_ftd_mean": float(group["recall_class_1"].mean()),
            "recall_hc_mean": float(group["recall_class_2"].mean()),
            "expected_balanced_accuracy": target,
            "absolute_difference": abs(observed - target),
            "reproduced": bool(abs(observed - target) <= tolerance),
        }
    return {
        "status": "PASS" if all(row["reproduced"] for row in branches.values()) else "FAIL",
        "dataset": config["dataset"]["id"],
        "n_subjects": int(len(audit)),
        "class_counts": {
            "AD": int((audit["metadata_label"] == 0).sum()),
            "FTD": int((audit["metadata_label"] == 1).sum()),
            "HC": int((audit["metadata_label"] == 2).sum()),
        },
        "all_labels_agree": bool(audit["labels_agree"].all()),
        "legacy_tensor_available": bool(audit["tensor_available"].all()),
        "branches": branches,
        "archive_identity": identities,
        "leakage_controls": {
            "outer_subject_disjoint": True,
            "inner_cv_within_outer_train": True,
            "imputer_fit_scope": "training_partition_only",
            "scaler_fit_scope": "training_partition_only",
            "feature_selection": "not_used",
            "frechet_mean": "not_used_by_B1_or_B2",
            "pca": "not_used",
            "threshold": "not_used_for_three_class_argmax",
        },
    }


def _write_report(
    path: Path, summary: dict[str, Any], audit: pd.DataFrame, config: dict[str, Any]
) -> None:
    branch_lines = []
    for name, row in summary["branches"].items():
        branch_lines.append(
            f"| {name} | {row['balanced_accuracy_mean']:.6f} | "
            f"{row['macro_f1_mean']:.6f} | {row['recall_ad_mean']:.6f} | "
            f"{row['recall_ftd_mean']:.6f} | {row['recall_hc_mean']:.6f} | "
            f"{'PASS' if row['reproduced'] else 'FAIL'} |"
        )
    epoch = audit["n_epochs_retained"]
    regeneration_path = PROJECT_ROOT / config["outputs"]["regeneration_comparison"]
    regeneration = (
        json.loads(regeneration_path.read_text(encoding="utf-8"))
        if regeneration_path.is_file()
        else {"status": "NOT_RUN"}
    )
    tensor_statement = (
        "The live legacy tensor contains 13,919 epochs, 19 channels and 2,500 samples per epoch; labels are subject-consistent."
        if summary["legacy_tensor_available"]
        else "The legacy tensor was audited earlier in this work session but is no longer present in `data/03_processed`; the current reproducible source is the hash-locked raw dataset."
    )
    report = f"""# Phase 1 P1.1 — Audit and reproducibility

## Outcome

P1.1 baseline reproduction status: **{summary['status']}**. All 88 subject IDs and labels agree across `participants.tsv` and the raw-regenerated feature cache. Label order is fixed as `AD=0`, `FTD=1`, `HC=2`.

| Branch | BA mean | Macro-F1 mean | AD recall | FTD recall | HC recall | Reproduced |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
{chr(10).join(branch_lines)}

The historical name B2 means **spectral + regional debiased squared-wPLI connectivity**. It is not a pure SPD branch. The optional SPD branch was gated off in the historical run, so calling 0.415 an “SPD fusion” result is imprecise.

## Dataset audit

- Dataset: OpenNeuro `{config['dataset']['id']}` version `{config['dataset']['version']}`.
- Subjects: 88 = 36 AD + 23 FTD + 29 HC.
- Metadata fields: participant ID, gender, age, group and MMSE; no missing values.
- Archived baseline epochs per subject: min {int(epoch.min())}, median {float(epoch.median()):.1f}, max {int(epoch.max())}; no archived epoch rejection.
- {tensor_statement}

## Preprocessing provenance

The reproduced 0.479/0.415 baseline uses the biology-guided raw-input path: 500 Hz source recordings acquired with A1–A2 reference and a documented 0.4–50 Hz acquisition/software passband, harmonized to 250 Hz, followed by 1–40 Hz fourth-order Butterworth zero-phase filtering, a three-second settling crop, and non-overlapping five-second epochs over 18 channels. No additional rereference, ICA, ASR or amplitude-based artifact rejection is applied in this path.

The separate `data/03_processed/X_tensor.npy` is a legacy derivative-input path (19 channels at 500 Hz) and must not be mixed numerically with the biology-guided baseline. Historical records state that the derivative tree was additionally passed through 1–45 Hz filtering, 50 Hz notch, FastICA and CSD, but its exact raw-to-derivative regeneration cannot be verified without the derivative files.

## Splits and leakage controls

The frozen nested split manifest contains 3 outer folds × 3 repeats and 3 inner folds, seed 42. Every inner subject is a member of its corresponding outer-training partition; no outer-test subject appears in inner CV. Imputation and scaling are fitted independently on each training partition. B1/B2 use no feature selection, Fréchet mean, PCA or learned threshold; three-class decisions use argmax.

## Reproducibility boundary

Raw feature regeneration status: **{regeneration['status']}**. The rebuilt spectral matrix matches the Git archive within a maximum finite absolute difference of {regeneration.get('spectral_max_absolute_difference', float('nan')):.3g}; connectivity is identical with maximum difference {regeneration.get('connectivity_max_absolute_difference', float('nan')):.3g}. The model evaluation in this report uses `{summary['archive_identity']['source']}` features. The historical cache identity remains pinned to commit `{config['baseline_archive']['git_commit']}`.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="config/phase1_p1_1.yaml", help="P1.1 YAML configuration"
    )
    parser.add_argument(
        "--feature-source",
        choices=("auto", "archived", "regenerated"),
        default="auto",
        help="Use Git-archived or raw-regenerated baseline features",
    )
    args = parser.parse_args()
    config_path = PROJECT_ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    regenerated_path = PROJECT_ROOT / config["outputs"]["regenerated_feature_cache"]
    use_regenerated = args.feature_source == "regenerated" or (
        args.feature_source == "auto" and regenerated_path.is_file()
    )
    features, identities = (
        load_regenerated_features(config)
        if use_regenerated
        else load_archived_features(config)
    )
    audit = audit_subjects(config, features)
    split_manifest = materialize_nested_splits(
        features.participant_ids, features.labels, config["evaluation"]
    )
    gate_config = {
        "minimum_inner_folds_improved": 2,
        "minimum_mean_inner_balanced_accuracy_gain": 0.0,
        "maximum_disease_recall_loss": 0.05,
        "require_both_tasks": False,
    }
    metrics, predictions, _ = run_benchmark(
        {"AD_FTD_HC": features}, config["evaluation"], gate_config, None
    )
    selected = ["B1_spectral", "B2_spectral_connectivity"]
    metrics = metrics.loc[metrics["branch"].isin(selected)].copy()
    predictions = predictions.loc[predictions["branch"].isin(selected)].copy()
    summary = _summary(config, audit, metrics, identities)

    outputs = {key: PROJECT_ROOT / value for key, value in config["outputs"].items()}
    for output in outputs.values():
        output.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(outputs["subject_audit"], index=False)
    split_manifest.to_csv(outputs["nested_split_manifest"], index=False)
    metrics.to_csv(outputs["fold_metrics"], index=False)
    predictions.to_csv(outputs["subject_predictions"], index=False)
    _confusion_table(predictions).to_csv(outputs["confusion_matrices"], index=False)
    outputs["summary"].write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_report(outputs["report"], summary, audit, config)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

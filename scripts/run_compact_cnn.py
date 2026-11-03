#!/usr/bin/env python3
"""Evaluate one shared compact CNN with matched fixed-threshold EEG QC."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.biology_guided import _spectral_features, _validate_regions
from src.compact_cnn import (
    WindowTaskData,
    evaluate_cnn,
    load_window_archive,
    prepare_window_task,
    save_window_archive,
)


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


def _manifest() -> pd.DataFrame:
    path = PROJECT_ROOT / "results/E2_subject_split_manifest.csv"
    manifest = pd.read_csv(path, dtype={"participant_id": str})
    if manifest.duplicated(["dataset", "participant_id"]).any():
        raise ValueError("The persistent subject manifest contains duplicate subjects")
    return manifest


def _participants(task: str, spec: dict[str, Any], manifest: pd.DataFrame):
    root = PROJECT_ROOT / spec["raw_dir"]
    participants = pd.read_csv(root / "participants.tsv", sep="\t")
    participants["participant_id"] = participants["participant_id"].astype(str)
    partition = "development_cv" if task == "AD_FTD_HC" else "development"
    selected = manifest.loc[
        (manifest["dataset"] == spec["dataset"]) & (manifest["partition"] == partition)
    ].copy()
    joined = selected[["participant_id", "label"]].merge(
        participants, on="participant_id", how="left", validate="one_to_one"
    )
    expected = joined[spec["label_column"]].map(spec["label_map"]).to_numpy(dtype=int)
    if not np.array_equal(expected, joined["label"].to_numpy(dtype=int)):
        raise ValueError(f"Manifest labels disagree with metadata for {task}")
    return participants, joined["participant_id"].astype(str).tolist()


def _fingerprint(config_path: Path, mode: str, task: str, ids: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(config_path.read_bytes())
    digest.update((PROJECT_ROOT / "src/compact_cnn.py").read_bytes())
    digest.update(f"{mode}:{task}:{','.join(ids)}".encode())
    return digest.hexdigest()


def _load_or_prepare(
    task: str,
    spec: dict[str, Any],
    preprocessing: dict[str, Any],
    ids: list[str],
    config_path: Path,
    mode: str,
    qc: dict[str, Any] | None,
    reuse_cache: bool,
) -> tuple[WindowTaskData, Path]:
    path = PROJECT_ROOT / f"results/compact_cnn_{spec['dataset']}_{mode}.npz"
    fingerprint = _fingerprint(config_path, mode, task, ids)
    if reuse_cache:
        return load_window_archive(path, fingerprint), path
    data = prepare_window_task(
        spec["dataset"],
        PROJECT_ROOT / spec["raw_dir"],
        pd.read_csv(PROJECT_ROOT / spec["raw_dir"] / "participants.tsv", sep="\t"),
        spec,
        preprocessing,
        ids,
        qc,
    )
    save_window_archive(data, path, fingerprint)
    return data, path


def _spectral_task(
    data: WindowTaskData,
    task: str,
    config: dict[str, Any],
    participants: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    regions = _validate_regions(
        config["channel_mapping"]["canonical"], config["regions"]
    )
    spectral_config = config
    features = []
    for windows in data.windows:
        feature, _, _ = _spectral_features(
            windows,
            float(config["sampling_rate_hz"]),
            spectral_config,
            regions,
        )
        features.append(feature)
    return np.asarray(features), data.labels


def _common_subject_data(
    no_qc: WindowTaskData, qc: WindowTaskData
) -> tuple[WindowTaskData, WindowTaskData]:
    usable = np.asarray(
        [len(windows) >= 2 for windows in qc.windows], dtype=bool
    )
    if usable.all():
        return no_qc, qc
    if not usable.any():
        raise ValueError("QC removed every subject from a task")

    def subset(data: WindowTaskData) -> WindowTaskData:
        return WindowTaskData(
            participant_ids=data.participant_ids[usable],
            labels=data.labels[usable],
            windows=[windows for windows, keep in zip(data.windows, usable) if keep],
            diagnostics=data.diagnostics.loc[usable].reset_index(drop=True),
            metadata=data.metadata.loc[usable].reset_index(drop=True),
        )

    return subset(no_qc), subset(qc)


def _spectral_cv(
    features: np.ndarray,
    labels: np.ndarray,
    task: str,
    seed: int,
    model_name: str,
) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from src.compact_cnn import _metrics

    classes = np.unique(labels)
    rows = []
    for fold, (train, test) in enumerate(
        __import__("sklearn.model_selection", fromlist=["StratifiedKFold"])
        .StratifiedKFold(3, shuffle=True, random_state=seed).split(features, labels)
    ):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000),
        )
        model.fit(features[train], labels[train])
        probabilities = model.predict_proba(features[test])
        predictions = classes[np.argmax(probabilities, axis=1)]
        rows.append(
            {
                "task": task,
                "model": model_name,
                "fold": fold,
                "seed": seed,
                "feature_dimension": features.shape[1],
                **_metrics(labels[test], predictions, probabilities, classes),
            }
        )
    return pd.DataFrame(rows)


def _write_reports(
    config: dict[str, Any],
    data: dict[tuple[str, str], WindowTaskData],
    cnn_results: pd.DataFrame,
    cnn_predictions: pd.DataFrame,
    spectral_results: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    qc_rows = []
    for (task, mode), value in data.items():
        diagnostics = value.diagnostics
        qc_rows.append(
            {
                "task": task,
                "mode": mode,
                "subjects": len(value.participant_ids),
                "windows_input": int(diagnostics["n_windows_input"].sum()),
                "windows_rejected": int(diagnostics["n_windows_rejected"].sum()),
                "windows_retained": int(diagnostics["n_windows_retained"].sum()),
                "retention_fraction": float(
                    diagnostics["n_windows_retained"].sum()
                    / diagnostics["n_windows_input"].sum()
                ),
                "subjects_with_rejection": int(
                    (diagnostics["n_windows_rejected"] > 0).sum()
                ),
            }
        )
    qc_table = pd.DataFrame(qc_rows)
    qc_table.to_csv(PROJECT_ROOT / "results/shared_qc_retention.csv", index=False)
    qc_report = f"""# Shared QC Validation

## Frozen QC

Both tasks use the same 18-channel montage, 250 Hz sampling, 1–40 Hz filter and 5-second windows. QC rejects a complete window if any channel has standard deviation below {config['qc']['flat_channel_std_min_uv']} µV, RMS above {config['qc']['channel_rms_max_uv']} µV, or peak-to-peak amplitude above {config['qc']['channel_ptp_max_uv']} µV. The no-QC archive uses the identical windows and retains all complete windows.

## Retention

{qc_table.to_markdown(index=False)}

QC is a fixed signal-quality screen, not a label-dependent optimization. Rejected windows and channels are recorded per subject in the archive diagnostics. The decision gate is reliability: QC must not remove most subjects or one task class disproportionately before CNN comparisons are interpreted.

## Limits

No artifact annotations or paper-specific QC rules were available from the missing read-only paper snapshot. Therefore this is a repository-defined, auditable QC sensitivity analysis, not a claim of exact NeuroAtten-PD preprocessing reproduction.
"""
    (PROJECT_ROOT / "reports/shared_qc_validation.md").write_text(qc_report)

    paper_report = """# Paper Method Comparison

The user-supplied paper snapshot was not available at the referenced attachment path in this checkout, so its exact preprocessing, channel handling, architecture and participant-level evaluation could not be independently verified. No paper-specific details are inferred.

This implementation preserves the repository's validated common 18-channel montage, 250 Hz sampling and 5-second resting-state windows. It uses subject-separated evaluation, subject-balanced window sampling, validation-based early stopping, and subject-level mean probability aggregation. Results are compared only between the two repository datasets and are not compared with any rest-plus-walking score from the paper.
"""
    (PROJECT_ROOT / "reports/paper_method_comparison.md").write_text(paper_report)

    def table(frame: pd.DataFrame) -> str:
        return frame.to_markdown(index=False) if not frame.empty else "_No rows._"

    benchmark = pd.concat([spectral_results, cnn_results], ignore_index=True)
    benchmark.to_csv(PROJECT_ROOT / "results/compact_cnn_benchmark.csv", index=False)
    (PROJECT_ROOT / "reports/compact_cnn_benchmark.md").write_text(
        f"""# Compact CNN Benchmark

## Evaluation

The CNN uses one ShallowConvNet-Lite architecture for both tasks. Window-level training is subject-balanced with a fixed maximum number of training windows per subject. Each outer training partition is split into disjoint training and validation subjects. Early stopping and model selection use validation loss only. Test windows are never used for stopping or selection; their probabilities are averaged per subject.

The SE ablation changes only the addition of one squeeze-and-excitation block. Model parameter counts, epochs and device are saved with each fold.

## Results

{table(benchmark.round(3))}

## Interpretation

These are development-cohort estimates. Class-wise recall, subject predictions and fold variability must be considered separately from aggregate balanced accuracy. The previously exposed PD holdout is excluded.
"""
    )
    if cnn_results.empty:
        decision = "INCONCLUSIVE — CNN evaluation was not run."
    else:
        summary = cnn_results.groupby(["task", "model"]).balanced_accuracy.mean()
        spectral = spectral_results.groupby("task").balanced_accuracy.mean()
        cnn_gain = [
            float(summary[(task, "ShallowConvNet-Lite")] - spectral[task])
            for task in summary.index.levels[0]
            if (task, "ShallowConvNet-Lite") in summary.index
        ]
        if len(cnn_gain) == 2 and all(g > 0 for g in cnn_gain):
            decision = "A — compact CNN improves both tasks in development CV."
        elif any(g > 0 for g in cnn_gain):
            decision = "B — compact CNN improvement is task-dependent."
        else:
            decision = "C — compact CNN does not outperform the spectral baseline."
    (PROJECT_ROOT / "reports/architecture_contribution_decision.md").write_text(
        f"""# Architecture Contribution Decision

**Decision:** {decision}

The comparison separates preprocessing from architecture: no-QC and QC archives are matched window sets, while CNN versus CNN+SE uses identical subject folds and seeds. The spectral reference is the regional spectral classifier under the same subject-level development policy.

This is not a claim of novelty, clinical utility, or independent-cohort generalization. FTD recall, HC specificity and PD sensitivity are reported in the benchmark CSV and subject prediction files.

Runtime provenance: `results/compact_cnn_metadata.json`.
"""
    )
    (PROJECT_ROOT / "results/compact_cnn_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/compact_cnn.yaml")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-subjects", type=int, default=0)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text())
    manifest = _manifest()
    all_data: dict[tuple[str, str], WindowTaskData] = {}
    cache_paths = {}
    for task, spec in TASKS.items():
        participants, ids = _participants(task, spec, manifest)
        if args.smoke_subjects:
            ids = ids[: args.smoke_subjects]
        for mode, qc in (("noqc", None), ("qc", config["qc"])):
            started = time.perf_counter()
            value, path = _load_or_prepare(
                task, spec, config["preprocessing"], ids, config_path, mode, qc, args.reuse_cache
            )
            value.diagnostics["extraction_runtime_seconds"] = time.perf_counter() - started
            all_data[(task, mode)] = value
            cache_paths[(task, mode)] = path
            print(task, mode, len(value.participant_ids), value.diagnostics["n_windows_retained"].sum())
        all_data[(task, "noqc")], all_data[(task, "qc")] = _common_subject_data(
            all_data[(task, "noqc")], all_data[(task, "qc")]
        )
    if args.smoke_subjects or args.prepare_only:
        return

    metadata = {
        "config_sha256": _sha256(config_path),
        "source_sha256": _sha256(PROJECT_ROOT / "src/compact_cnn.py"),
        "manifest_sha256": _sha256(PROJECT_ROOT / "results/E2_subject_split_manifest.csv"),
        "cache_paths": {f"{task}:{mode}": str(path.relative_to(PROJECT_ROOT)) for (task, mode), path in cache_paths.items()},
        "runtime": {"numpy": np.__version__, "pandas": pd.__version__},
        "test_policy": "PD holdout subjects are never loaded; only development subjects from the persistent manifest are extracted.",
        "paper_snapshot": "Unavailable at the referenced attachment path; exact paper reproduction is unverified.",
    }
    spectral_results = []
    for task, spec in TASKS.items():
        participants, _ = _participants(task, spec, manifest)
        for mode in ("noqc", "qc"):
            features, labels = _spectral_task(all_data[(task, mode)], task, config["preprocessing"], participants)
            spectral_results.append(
                _spectral_cv(features, labels, task, int(config["evaluation"]["split_seed"]), f"regional_spectral_{mode}")
            )
    spectral_results_frame = pd.concat(spectral_results, ignore_index=True)
    cnn_results = []
    cnn_predictions = []
    for task in TASKS:
        for mode in ("noqc", "qc"):
            for use_se in (False, True):
                result, prediction = evaluate_cnn(
                    all_data[(task, mode)],
                    config["evaluation"],
                    use_se,
                    seed_offset=1000 if mode == "qc" else 0,
                )
                result.insert(0, "task", task)
                result.insert(1, "preprocessing", mode)
                prediction.insert(0, "task", task)
                prediction.insert(1, "preprocessing", mode)
                cnn_results.append(result)
                cnn_predictions.append(prediction)
    cnn_results_frame = pd.concat(cnn_results, ignore_index=True)
    cnn_predictions_frame = pd.concat(cnn_predictions, ignore_index=True)
    cnn_predictions_frame.to_csv(
        PROJECT_ROOT / "results/compact_cnn_subject_predictions.csv", index=False
    )
    _write_reports(
        config,
        all_data,
        cnn_results_frame,
        cnn_predictions_frame,
        spectral_results_frame,
        metadata,
    )


if __name__ == "__main__":
    main()

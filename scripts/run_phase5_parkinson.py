#!/usr/bin/env python3
"""Run the ds007526 preprocessing smoke test or nested PD/HC benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase5_parkinson import (
    METHODS,
    create_split_manifest,
    evaluate_holdout,
    load_config,
    prepare_subject_features,
    run_metadata,
    run_nested_cv,
    save_confusion_figure,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    project_root = PROJECT_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=project_root / "config/phase5_parkinson.yaml")
    parser.add_argument("--smoke", action="store_true", help="Preprocess three HC and three PD subjects only")
    parser.add_argument("--prepare-only", action="store_true", help="Preprocess all subjects but do not train models")
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Create the confusion figure and final run metadata from completed result files",
    )
    parser.add_argument(
        "--reuse-features",
        action="store_true",
        help="Reuse validated subject features instead of preprocessing the raw recordings again",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    dataset_config = config["dataset"]
    preprocessing = config["preprocessing"]
    evaluation = config["evaluation"]
    results_dir = project_root / config["outputs"]["results_dir"]
    raw_root = project_root / dataset_config["raw_dir"]
    if args.finalize_only:
        test_predictions = pd.read_csv(
            results_dir / "05_parkinson_subject_predictions.csv"
        )
        if set(test_predictions["method"]) != set(METHODS):
            raise RuntimeError("Completed holdout predictions do not contain every method")
        save_confusion_figure(
            test_predictions,
            project_root / config["outputs"]["figure_dir"] / "05_parkinson_comparison.png",
        )
        _write_json(
            results_dir / "05_parkinson_run_metadata.json",
            run_metadata(project_root, raw_root, config_path, config),
        )
        print("Finalized the confusion figure and run metadata from saved results")
        return
    participants_path = raw_root / "participants.tsv"
    participants = pd.read_csv(participants_path, sep="\t")
    label_map = {str(key): int(value) for key, value in dataset_config["label_map"].items()}

    manifest_path = results_dir / "05_parkinson_subject_split.csv"
    manifest = create_split_manifest(
        participants,
        manifest_path,
        label_map,
        float(evaluation["test_fraction"]),
        int(evaluation["split_seed"]),
    )
    if args.smoke:
        sample = (
            participants.groupby("group", sort=True, group_keys=False)
            .head(3)["participant_id"]
            .astype(str)
            .tolist()
        )
        _, _, diagnostics, _ = prepare_subject_features(
            participants,
            raw_root,
            preprocessing,
            results_dir / "05_smoke_preprocessing_diagnostics.csv",
            results_dir / "05_smoke_subject_features.npz",
            subjects=sample,
        )
        if set(diagnostics["participant_id"]) != set(sample):
            raise RuntimeError("Preprocessing smoke test did not cover selected subjects")
        print(diagnostics.to_string(index=False))
        return

    feature_path = results_dir / "05_parkinson_subject_features.npz"
    diagnostics_path = results_dir / "05_parkinson_preprocessing_diagnostics.csv"
    if args.reuse_features:
        if not feature_path.is_file() or not diagnostics_path.is_file():
            raise FileNotFoundError("Precomputed feature archive or diagnostics file is missing")
        with np.load(feature_path, allow_pickle=False) as archive:
            subject_ids = archive["subject_ids"].astype(str).tolist()
            band_names = archive["band_names"].astype(str).tolist()
            if subject_ids != participants["participant_id"].astype(str).tolist():
                raise ValueError("Feature archive subject order differs from participants.tsv")
            if band_names != list(preprocessing["bands_hz"]):
                raise ValueError("Feature archive band order differs from the configuration")
            covariances = archive["covariances"].copy()
            psd = archive["psd"].copy()
            expected_covariance_shape = (
                len(participants),
                len(band_names),
                int(preprocessing["expected_scalp_channel_count"]),
                int(preprocessing["expected_scalp_channel_count"]),
            )
            expected_psd_shape = (
                len(participants),
                len(band_names),
                int(preprocessing["expected_scalp_channel_count"]),
            )
            if covariances.shape != expected_covariance_shape or psd.shape != expected_psd_shape:
                raise ValueError("Feature archive dimensions do not match preprocessing configuration")
            if not np.isfinite(covariances).all() or not np.isfinite(psd).all():
                raise ValueError("Feature archive contains non-finite values")
        diagnostics = pd.read_csv(diagnostics_path)
    else:
        covariances, psd, diagnostics, _ = prepare_subject_features(
            participants,
            raw_root,
            preprocessing,
            diagnostics_path,
            feature_path,
        )
    if args.prepare_only:
        print(
            f"Prepared {len(diagnostics)} subjects; "
            f"covariances={covariances.shape}, PSD={psd.shape}"
        )
        _write_json(
            results_dir / "05_parkinson_run_metadata.json",
            run_metadata(project_root, raw_root, config_path, config),
        )
        return

    subject_ids = participants["participant_id"].astype(str).tolist()
    if len(subject_ids) != len(covariances):
        raise RuntimeError("Feature row count does not match participant order")
    labels = participants["group"].map(label_map).to_numpy(dtype=int)
    manifest_labels = manifest.set_index("participant_id").loc[subject_ids, "label"].to_numpy(dtype=int)
    if not np.array_equal(labels, manifest_labels):
        raise RuntimeError("Feature labels do not align with the fixed split manifest")
    development_mask = (
        manifest.set_index("participant_id").loc[subject_ids, "partition"].to_numpy()
        == "development"
    )
    cv_results, cv_predictions = run_nested_cv(
        covariances[development_mask],
        psd[development_mask],
        labels[development_mask],
        METHODS,
        evaluation,
    )
    cv_results.to_csv(results_dir / "05_parkinson_cv_results.csv", index=False)
    cv_predictions["participant_id"] = np.asarray(subject_ids)[development_mask][
        cv_predictions["subject_index"].to_numpy(dtype=int)
    ]
    cv_predictions.to_csv(results_dir / "05_parkinson_cv_predictions.csv", index=False)
    band_cv_frames = []
    for band_index, band_name in enumerate(preprocessing["bands_hz"]):
        band_results, _ = run_nested_cv(
            covariances[development_mask],
            psd[development_mask],
            labels[development_mask],
            tuple(evaluation["bandwise_methods"]),
            evaluation,
            bands=[band_index],
        )
        band_results.insert(1, "band_name", band_name)
        band_cv_frames.append(band_results)
    pd.concat(band_cv_frames, ignore_index=True).to_csv(
        results_dir / "05_parkinson_band_cv_results.csv", index=False
    )

    test_results, test_predictions = evaluate_holdout(
        covariances,
        psd,
        labels,
        manifest,
        participants,
        evaluation,
    )
    test_results.to_csv(results_dir / "05_parkinson_test_metrics.csv", index=False)
    test_predictions.to_csv(
        results_dir / "05_parkinson_subject_predictions.csv", index=False
    )
    save_confusion_figure(
        test_predictions,
        project_root / config["outputs"]["figure_dir"] / "05_parkinson_comparison.png",
    )
    _write_json(
        results_dir / "05_parkinson_run_metadata.json",
        run_metadata(project_root, raw_root, config_path, config),
    )
    print("Nested CV summary:")
    print(
        cv_results.groupby("method")[
            ["balanced_accuracy", "macro_f1", "pd_recall", "hc_recall", "auroc_pd"]
        ].agg(["mean", "std"]).round(3)
    )
    print("\nUntouched fixed test split:")
    print(
        test_results[
            [
                "method",
                "balanced_accuracy",
                "macro_f1",
                "pd_recall",
                "hc_recall",
                "auroc_pd",
                "balanced_accuracy_ci_lower",
                "balanced_accuracy_ci_upper",
            ]
        ].round(3).to_string(index=False)
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run leakage-safe threshold and calibration analysis on ds007526 development subjects."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase5_parkinson import load_config
from src.phase6_threshold_calibration import run_threshold_cv, save_phase6_figures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config/phase5_parkinson.yaml",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    dataset = config["dataset"]
    outputs = config["outputs"]
    raw_root = PROJECT_ROOT / dataset["raw_dir"]
    results_dir = PROJECT_ROOT / outputs["results_dir"]
    participants = pd.read_csv(raw_root / "participants.tsv", sep="\t")
    manifest = pd.read_csv(results_dir / "05_parkinson_subject_split.csv")
    with np.load(results_dir / "05_parkinson_subject_features.npz", allow_pickle=False) as archive:
        archive_ids = archive["subject_ids"].astype(str).tolist()
        participant_ids = participants["participant_id"].astype(str).tolist()
        if archive_ids != participant_ids:
            raise ValueError("Feature archive order differs from participants.tsv")
        covariances = archive["covariances"].copy()
        psd = archive["psd"].copy()
    manifest = manifest.set_index("participant_id").loc[participant_ids]
    development_mask = manifest["partition"].to_numpy() == "development"
    labels = participants["group"].map(
        {str(key): int(value) for key, value in dataset["label_map"].items()}
    ).to_numpy(dtype=int)
    if np.any(labels[~development_mask] < 0):
        raise ValueError("Invalid labels in the fixed manifest")
    development_participants = participants.loc[development_mask].reset_index(drop=True)
    fold_rows, predictions, summary = run_threshold_cv(
        covariances[development_mask],
        psd[development_mask],
        labels[development_mask],
        development_participants,
        config["evaluation"],
    )
    fold_rows.to_csv(results_dir / "06_fold_thresholds.csv", index=False)
    predictions.to_csv(results_dir / "06_subject_predictions.csv", index=False)
    summary.to_csv(results_dir / "06_threshold_comparison.csv", index=False)
    save_phase6_figures(
        predictions,
        PROJECT_ROOT / outputs["figure_dir"],
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

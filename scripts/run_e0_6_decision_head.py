#!/usr/bin/env python3
"""Run the unified decision-head ablation without using historical holdouts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.e0_6_decision_head import save_comparison_figure, run_ablation
from src.phase5_parkinson import load_config


def _load_ad(config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    processed = PROJECT_ROOT / "data/03_processed"
    groups = np.load(processed / "groups.npy").astype(str)
    labels = np.load(processed / "y_labels.npy").astype(int)
    participants = pd.read_csv(PROJECT_ROOT / "data/01_raw/ds004504/participants.tsv", sep="\t")
    subject_ids = participants["participant_id"].astype(str).to_numpy()
    subject_order = participants["participant_id"].astype(str).tolist()
    subject_indices = {subject: i for i, subject in enumerate(subject_order)}
    if set(np.unique(labels)) != {0, 1, 2}:
        raise ValueError("ds004504 labels are not the expected AD/FTD/HC three-class labels")
    covariance_bands = []
    psd_bands = []
    for band in ("delta", "theta", "alpha", "beta"):
        covariance_bands.append(np.load(processed / f"covariances_phase3/{band}_covariances.npy"))
        psd_bands.append(np.load(processed / f"covariances_phase3/{band}_psd.npy"))
    unique_subjects = np.unique(groups)
    if set(unique_subjects) != set(subject_ids):
        raise ValueError("ds004504 epoch groups do not match participants.tsv")
    covariances = np.stack(
        [
            np.stack([band[groups == subject].mean(axis=0) for band in covariance_bands])
            for subject in subject_ids
        ]
    )
    psd = np.stack(
        [
            np.stack([band[groups == subject].mean(axis=0) for band in psd_bands])
            for subject in subject_ids
        ]
    )
    subject_labels = np.asarray(
        [labels[np.flatnonzero(groups == subject)[0]] for subject in subject_ids], dtype=int
    )
    if not np.isfinite(covariances).all() or not np.isfinite(psd).all():
        raise ValueError("ds004504 subject features contain non-finite values")
    return covariances, psd, subject_labels, participants


def _load_pd(config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    results = PROJECT_ROOT / "results"
    participants = pd.read_csv("data/01_raw/ds007526/participants.tsv", sep="\t")
    manifest = pd.read_csv(results / "05_parkinson_subject_split.csv").set_index("participant_id")
    with np.load(results / "05_parkinson_subject_features.npz", allow_pickle=False) as archive:
        ids = archive["subject_ids"].astype(str).tolist()
        covariances = archive["covariances"].copy()
        psd = archive["psd"].copy()
    participants = participants[participants["participant_id"].astype(str).isin(ids)].copy()
    participants["participant_id"] = participants["participant_id"].astype(str)
    participants = participants.set_index("participant_id").loc[ids].reset_index()
    development = manifest.loc[ids, "partition"].to_numpy() == "development"
    labels = participants["group"].map({"HC": 0, "PD": 1}).to_numpy(dtype=int)
    return covariances[development], psd[development], labels[development], participants.loc[development].reset_index(drop=True)


def main() -> None:
    config = load_config(PROJECT_ROOT / "config/phase5_parkinson.yaml")
    ad = _load_ad(config)
    pd_task = _load_pd(config)
    rows = []
    predictions = []
    for task, data in (("AD_FTD_HC", ad), ("PD_HC", pd_task)):
        result, prediction = run_ablation(*data[:3], data[3]["participant_id"].to_numpy(), task, config["evaluation"])
        rows.append(result)
        predictions.append(prediction)
    results = pd.concat(rows, ignore_index=True)
    prediction_frame = pd.concat(predictions, ignore_index=True)
    results.to_csv(PROJECT_ROOT / "results/E0_6_cv_results.csv", index=False)
    prediction_frame.to_csv(PROJECT_ROOT / "results/E0_6_subject_predictions.csv", index=False)
    save_comparison_figure(results, PROJECT_ROOT / "figures/E0_6_classification_comparison.png")
    metadata = {
        "tasks": ["AD_FTD_HC", "PD_HC"],
        "representations": ["psd", "airm", "logeuclidean"],
        "heads": ["rbf_svm", "linear_svm", "logistic_regression", "pca_linear_svm"],
        "ad_subjects": int(len(ad[2])),
        "pd_development_subjects": int(len(pd_task[2])),
        "holdout_policy": "historical exposed holdouts were not used for selection or evaluation",
    }
    (PROJECT_ROOT / "results/E0_6_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(results.groupby(["task", "representation", "head", "decision_policy"]).balanced_accuracy.agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run P1.2 regional spectral extraction and E0/E1 nested-CV ablation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.biology_guided import _make_epochs, _validate_regions
from src.phase1_spectral import (
    paired_e1_e0,
    extract_spectral_variants,
    nested_spectral_benchmark,
)


TASK = {
    "task": "eyesclosed",
    "label_column": "Group",
    "label_map": {"A": 0, "F": 1, "C": 2},
}


def prepare_features(config: dict, feature_config: dict) -> None:
    raw_root = PROJECT_ROOT / "data/01_raw/ds004504"
    participants = pd.read_csv(raw_root / "participants.tsv", sep="\t")
    preprocessing = feature_config["preprocessing"]
    regions = _validate_regions(
        tuple(preprocessing["channel_mapping"]["canonical"]),
        preprocessing["regions"],
    )
    source_mapping = {
        str(key): str(value)
        for key, value in preprocessing["channel_mapping"]["ds004504"].items()
    }
    ids, labels, diagnostics = [], [], []
    matrices = {
        (representation, experiment): []
        for representation in config["feature_extraction"]["representations"]
        for experiment in ("E0", "E1")
    }
    names = {}
    for index, row in enumerate(participants.itertuples(index=False), start=1):
        participant_id = str(row.participant_id)
        eeg_path = (
            raw_root
            / participant_id
            / "eeg"
            / f"{participant_id}_task-eyesclosed_eeg.set"
        )
        epochs, sfreq, diagnostic = _make_epochs(
            eeg_path, None, source_mapping, preprocessing
        )
        variants = extract_spectral_variants(epochs, sfreq, preprocessing, regions)
        for representation in config["feature_extraction"]["representations"]:
            matrices[(representation, "E0")].append(variants.e0[representation])
            matrices[(representation, "E1")].append(variants.e1[representation])
            names[(representation, "E0")] = variants.e0_names[representation]
            names[(representation, "E1")] = variants.e1_names[representation]
        ids.append(participant_id)
        labels.append(int(TASK["label_map"][str(getattr(row, TASK["label_column"]))]))
        diagnostics.append({"participant_id": participant_id, **diagnostic, **variants.diagnostics})
        print(f"spectral {index}/{len(participants)} {participant_id}", flush=True)
    output = PROJECT_ROOT / config["outputs"]["feature_cache"]
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"participant_ids": np.asarray(ids), "labels": np.asarray(labels)}
    for (representation, experiment), rows in matrices.items():
        key = f"{representation}_{experiment.lower()}"
        arrays[key] = np.vstack(rows)
        arrays[f"{key}_names"] = np.asarray(names[(representation, experiment)])
    np.savez_compressed(output, **arrays)
    pd.DataFrame(diagnostics).to_csv(
        PROJECT_ROOT / config["outputs"]["diagnostics"], index=False
    )


def load_features(config: dict):
    with np.load(PROJECT_ROOT / config["outputs"]["feature_cache"], allow_pickle=False) as archive:
        ids = archive["participant_ids"].astype(str)
        labels = archive["labels"].astype(int)
        features = {
            (representation, experiment): archive[
                f"{representation}_{experiment.lower()}"
            ].astype(float)
            for representation in config["feature_extraction"]["representations"]
            for experiment in ("E0", "E1")
        }
    return ids, labels, features


def write_report(metrics: pd.DataFrame, paired: pd.DataFrame, path: Path) -> None:
    summary = (
        metrics.groupby(["representation", "experiment", "model"])
        .agg(
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_sd=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            ftd_recall_mean=("recall_ftd", "mean"),
        )
        .reset_index()
        .sort_values("balanced_accuracy_mean", ascending=False)
    )
    best = summary.iloc[0]
    summary_table = summary.to_markdown(index=False, floatfmt=".4f")
    paired_table = paired.to_markdown(index=False, floatfmt=".4f")
    report = f"""# Phase 1 P1.2 — Spectral improvement

## Outcome

Best prespecified configuration: **{best.representation} / {best.experiment} / {best.model}**, mean balanced accuracy **{best.balanced_accuracy_mean:.4f}**, macro-F1 **{best.macro_f1_mean:.4f}**, FTD recall **{best.ftd_recall_mean:.4f}**.

E0 contains 20 regional band-power features (five regions × four bands). E1 adds five regional theta/alpha features, four frontal-minus-posterior band contrasts, posterior alpha peak frequency, a peak-measurable flag and the peak-prominence ratio. All comparisons use the frozen P1.1 outer/inner split policy; imputation and scaling are fitted on training partitions only.

## Nested-CV results

{summary_table}

## Paired E1 minus E0

{paired_table}

The bootstrap intervals resample the nine paired outer-fold values and are descriptive because repeated-CV folds are not independent. No configuration is promoted solely from these intervals; final selection remains an inner-CV/frozen-protocol decision.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/phase1_p1_2.yaml")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--reuse-features", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    feature_config = yaml.safe_load(
        (PROJECT_ROOT / config["feature_extraction"]["source_config"]).read_text(
            encoding="utf-8"
        )
    )
    if not args.reuse_features:
        prepare_features(config, feature_config)
    if args.prepare_only:
        return
    ids, labels, features = load_features(config)
    metrics, predictions = nested_spectral_benchmark(
        ids, labels, features, config["evaluation"]
    )
    paired = paired_e1_e0(metrics)
    metrics.to_csv(PROJECT_ROOT / config["outputs"]["fold_metrics"], index=False)
    predictions.to_csv(
        PROJECT_ROOT / config["outputs"]["subject_predictions"], index=False
    )
    paired.to_csv(PROJECT_ROOT / config["outputs"]["paired_ablation"], index=False)
    write_report(metrics, paired, PROJECT_ROOT / config["outputs"]["report"])
    print(
        metrics.groupby(["representation", "experiment", "model"])[
            ["balanced_accuracy", "macro_f1", "recall_ftd"]
        ]
        .mean()
        .sort_values("balanced_accuracy", ascending=False)
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()

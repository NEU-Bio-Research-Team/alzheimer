#!/usr/bin/env python3
"""Run frozen baseline, task/protocol alignment, and FTD diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reproduction_gap import ftd_error_table, run_alignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/reproduction_gap/unified_evaluation.yaml")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text())
    baseline = json.loads((ROOT / "results/phase1_p1_1_summary.json").read_text())
    if baseline["status"] != "PASS" or any(not row["reproduced"] for row in baseline["branches"].values()):
        raise RuntimeError("C0 frozen baseline verification failed; refusing C1/C2")
    with np.load(ROOT / config["feature_cache"], allow_pickle=False) as archive:
        ids = archive["participant_ids"].astype(str)
        labels = archive["labels"].astype(int)
        features = archive[config["feature_key"]].astype(float)
    if dict(zip(*np.unique(labels, return_counts=True))) != {0: 36, 1: 23, 2: 29}:
        raise ValueError("Canonical class mapping/counts changed")
    manifest = pd.read_csv(ROOT / config["split_manifest"])
    metrics, predictions, runtime = run_alignment(ids, labels, features, manifest, config["c_values"], int(config["seed"]))
    baseline_rows = []
    for branch, row in baseline["branches"].items():
        baseline_rows.append({"experiment":"C0", "task":"AD_vs_FTD_vs_HC", "protocol":"frozen_repeated_nested_subject_cv", "scope":"archived_mean", "repeat":-1, "fold":-1, "method":branch, "balanced_accuracy":row["balanced_accuracy_mean"], "macro_f1":row["macro_f1_mean"], "recall_ad":row["recall_ad_mean"], "recall_ftd":row["recall_ftd_mean"], "recall_hc":row["recall_hc_mean"]})
    metrics = pd.concat([pd.DataFrame(baseline_rows), metrics], ignore_index=True, sort=False)
    output = ROOT / "results/reproduction_gap"
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "subject_predictions.csv", index=False)
    runtime.to_csv(output / "runtime.csv", index=False)
    ftd = ftd_error_table(
        pd.read_csv(ROOT / "results/phase1_p1_4_subject_predictions.csv"),
        pd.read_csv(ROOT / "results/phase1_p1_1_subject_audit.csv"),
    )
    ftd.to_csv(output / "ftd_error_analysis.csv", index=False)
    aggregate = metrics[metrics.scope.isin(["protocol_aggregate", "pooled_repeats"])].copy()
    pivot = aggregate.pivot(index="task", columns="protocol", values="balanced_accuracy")
    comparisons = pivot.reset_index()
    if {"loso_subject_cv", "repeated_nested_subject_cv"}.issubset(comparisons.columns):
        comparisons["loso_minus_repeated_pooled_ba"] = comparisons.loso_subject_cv - comparisons.repeated_nested_subject_cv
    comparisons["comparison_type"] = "descriptive_protocol_contrast_not_paired"
    comparisons.to_csv(output / "paired_comparisons.csv", index=False)
    print(aggregate[["task", "protocol", "accuracy", "balanced_accuracy", "macro_f1", "roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()

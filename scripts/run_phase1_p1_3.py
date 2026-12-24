#!/usr/bin/env python3
"""Run P1.3 regional wPLI graph reliability and branch comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import signal
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.biology_guided import (
    _connectivity_from_fourier,
    _make_epochs,
    _validate_regions,
)
from src.phase1_graph import graph_features, split_half_reliability
from src.phase1_spectral import nested_spectral_benchmark


TASK_LABELS = {"A": 0, "F": 1, "C": 2}


def _connectivity_full_halves(epochs, sfreq, preprocessing, region_indices):
    centered = epochs - epochs.mean(axis=-1, keepdims=True)
    tapers = signal.windows.dpss(
        centered.shape[-1],
        NW=float(preprocessing["multitaper_time_bandwidth"]),
        Kmax=int(preprocessing["multitaper_count"]),
        sym=False,
    )
    fourier = np.fft.rfft(
        centered[:, None, :, :] * tapers[None, :, None, :], axis=-1
    )
    frequencies = np.fft.rfftfreq(centered.shape[-1], d=1.0 / sfreq)
    midpoint = len(centered) // 2
    outputs = []
    for indices in (
        np.arange(len(centered)),
        np.arange(midpoint),
        np.arange(midpoint, len(centered)),
    ):
        outputs.append(
            _connectivity_from_fourier(
                fourier, frequencies, preprocessing, region_indices, indices
            )
        )
    return outputs


def prepare_graph_features(config: dict, feature_config: dict) -> None:
    raw_root = PROJECT_ROOT / "data/01_raw/ds004504"
    participants = pd.read_csv(raw_root / "participants.tsv", sep="\t")
    preprocessing = feature_config["preprocessing"]
    region_indices = _validate_regions(
        tuple(preprocessing["channel_mapping"]["canonical"]),
        preprocessing["regions"],
    )
    source_mapping = {
        str(key): str(value)
        for key, value in preprocessing["channel_mapping"]["ds004504"].items()
    }
    ids, labels, graph_rows, diagnostic_rows = [], [], [], []
    graph_names = None
    for index, row in enumerate(participants.itertuples(index=False), start=1):
        participant_id = str(row.participant_id)
        eeg_path = (
            raw_root
            / participant_id
            / "eeg"
            / f"{participant_id}_task-eyesclosed_eeg.set"
        )
        epochs, sfreq, epoch_diagnostics = _make_epochs(
            eeg_path, None, source_mapping, preprocessing
        )
        connectivity_sets = _connectivity_full_halves(
            epochs, sfreq, preprocessing, region_indices
        )
        graph_sets = []
        graph_diagnostics = None
        for connectivity, names in connectivity_sets:
            values, current_names, current_diagnostics = graph_features(
                connectivity, names
            )
            graph_sets.append(values)
            graph_diagnostics = current_diagnostics
            if graph_names is None:
                graph_names = current_names
            elif graph_names != current_names:
                raise RuntimeError("Graph feature definitions changed")
        reliability = split_half_reliability(graph_sets[1], graph_sets[2])
        ids.append(participant_id)
        labels.append(int(TASK_LABELS[str(row.Group)]))
        graph_rows.append(graph_sets[0])
        diagnostic_rows.append(
            {
                "participant_id": participant_id,
                "graph_split_half_spearman": reliability,
                **graph_diagnostics,
                "n_epochs_retained": epoch_diagnostics["n_epochs_retained"],
            }
        )
        print(f"graph {index}/{len(participants)} {participant_id}", flush=True)
    output = PROJECT_ROOT / config["outputs"]["graph_cache"]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        participant_ids=np.asarray(ids),
        labels=np.asarray(labels),
        graph=np.vstack(graph_rows),
        graph_names=np.asarray(graph_names),
    )
    pd.DataFrame(diagnostic_rows).to_csv(
        PROJECT_ROOT / config["outputs"]["diagnostics"], index=False
    )


def _paired_branch_comparisons(metrics: pd.DataFrame) -> pd.DataFrame:
    spectral = metrics[metrics["branch"] == "Spectral_only"].set_index(
        ["repeat", "fold"]
    )
    rows = []
    rng = np.random.default_rng(42)
    for branch in ("Graph_only", "Spectral_Graph"):
        comparison = metrics[metrics["branch"] == branch].set_index(
            ["repeat", "fold"]
        )
        joined = comparison.join(
            spectral, lsuffix="_comparison", rsuffix="_spectral", validate="one_to_one"
        )
        for metric in ("balanced_accuracy", "macro_f1", "recall_ftd"):
            delta = (
                joined[f"{metric}_comparison"] - joined[f"{metric}_spectral"]
            ).to_numpy()
            bootstrap = np.asarray(
                [rng.choice(delta, len(delta), replace=True).mean() for _ in range(5000)]
            )
            rows.append(
                {
                    "comparison": f"{branch}_minus_Spectral_only",
                    "metric": metric,
                    "paired_delta_mean": float(delta.mean()),
                    "paired_delta_sd": float(delta.std(ddof=1)),
                    "bootstrap_ci_lower": float(np.quantile(bootstrap, 0.025)),
                    "bootstrap_ci_upper": float(np.quantile(bootstrap, 0.975)),
                    "n_paired_outer_folds": len(delta),
                }
            )
    return pd.DataFrame(rows)


def _decision(config: dict, diagnostics: pd.DataFrame, paired: pd.DataFrame) -> dict:
    reliability = diagnostics["graph_split_half_spearman"].to_numpy(float)
    finite = np.isfinite(reliability)
    gate = config["reliability_gate"]
    reliability_pass = bool(
        finite.mean() == 1.0
        and np.median(reliability[finite])
        >= float(gate["minimum_median_split_half_spearman"])
        and np.mean(reliability[finite] > 0)
        >= float(gate["minimum_fraction_positive_reliability"])
        and diagnostics["missing_graph_feature_fraction"].max()
        <= float(gate["maximum_missing_feature_fraction"])
    )
    fusion_ba = paired[
        (paired["comparison"] == "Spectral_Graph_minus_Spectral_only")
        & (paired["metric"] == "balanced_accuracy")
    ].iloc[0]
    keep = bool(
        reliability_pass
        and fusion_ba["paired_delta_mean"] > 0
        and fusion_ba["bootstrap_ci_lower"] > 0
    )
    return {
        "reliability_gate_pass": reliability_pass,
        "median_graph_split_half_spearman": float(np.median(reliability[finite])),
        "fraction_positive_graph_reliability": float(np.mean(reliability[finite] > 0)),
        "maximum_missing_graph_feature_fraction": float(
            diagnostics["missing_graph_feature_fraction"].max()
        ),
        "fusion_paired_balanced_accuracy_delta": float(fusion_ba["paired_delta_mean"]),
        "fusion_paired_balanced_accuracy_ci_lower": float(
            fusion_ba["bootstrap_ci_lower"]
        ),
        "fusion_paired_balanced_accuracy_ci_upper": float(
            fusion_ba["bootstrap_ci_upper"]
        ),
        "keep_graph_branch": keep,
        "decision": "KEEP" if keep else "DROP",
    }


def write_report(metrics, paired, decision, path):
    summary = (
        metrics.groupby("branch")
        .agg(
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_sd=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            ftd_recall_mean=("recall_ftd", "mean"),
        )
        .reset_index()
    )
    report = f"""# Phase 1 P1.3 — Graph connectivity

## Outcome

Graph branch decision: **{decision['decision']}**. Median split-half Spearman is {decision['median_graph_split_half_spearman']:.3f}; the fusion paired BA change is {decision['fusion_paired_balanced_accuracy_delta']:+.4f} (descriptive bootstrap CI {decision['fusion_paired_balanced_accuracy_ci_lower']:+.4f} to {decision['fusion_paired_balanced_accuracy_ci_upper']:+.4f}).

Regional graphs use five nodes and debiased squared-wPLI edges in delta/theta/alpha/beta. Negative finite-sample estimates are clipped to zero. Each band contributes weighted global efficiency, weighted clustering and five normalized regional node strengths.

## Branch comparison

{summary.to_markdown(index=False, floatfmt='.4f')}

## Paired comparison

{paired.to_markdown(index=False, floatfmt='.4f')}

The branch is retained only if the reliability gate passes, mean fusion ΔBA is positive and its paired-fold bootstrap lower bound is above zero. The repeated-fold bootstrap is descriptive; final claims require the frozen Phase 1 evaluation.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/phase1_p1_3.yaml")
    parser.add_argument("--reuse-features", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    feature_config = yaml.safe_load(
        (PROJECT_ROOT / config["feature_extraction"]["source_config"]).read_text(
            encoding="utf-8"
        )
    )
    if not args.reuse_features:
        prepare_graph_features(config, feature_config)
    if args.prepare_only:
        return
    with np.load(PROJECT_ROOT / config["outputs"]["graph_cache"], allow_pickle=False) as graph:
        ids = graph["participant_ids"].astype(str)
        labels = graph["labels"].astype(int)
        graph_features_matrix = graph["graph"].astype(float)
    with np.load(
        PROJECT_ROOT / config["feature_extraction"]["spectral_cache"], allow_pickle=False
    ) as spectral:
        if not np.array_equal(ids, spectral["participant_ids"].astype(str)):
            raise ValueError("Spectral and graph subject orders differ")
        spectral_matrix = spectral[config["feature_extraction"]["spectral_key"]].astype(float)
    branches = {
        ("branch", "Spectral_only"): spectral_matrix,
        ("branch", "Graph_only"): graph_features_matrix,
        ("branch", "Spectral_Graph"): np.column_stack(
            [spectral_matrix, graph_features_matrix]
        ),
    }
    metrics, predictions = nested_spectral_benchmark(
        ids, labels, branches, config["evaluation"]
    )
    metrics = metrics.rename(columns={"experiment": "branch"})
    predictions = predictions.rename(columns={"experiment": "branch"})
    paired = _paired_branch_comparisons(metrics)
    diagnostics = pd.read_csv(PROJECT_ROOT / config["outputs"]["diagnostics"])
    decision = _decision(config, diagnostics, paired)
    metrics.to_csv(PROJECT_ROOT / config["outputs"]["fold_metrics"], index=False)
    predictions.to_csv(
        PROJECT_ROOT / config["outputs"]["subject_predictions"], index=False
    )
    paired.to_csv(
        PROJECT_ROOT / config["outputs"]["paired_comparisons"], index=False
    )
    (PROJECT_ROOT / config["outputs"]["decision"]).write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_report(metrics, paired, decision, PROJECT_ROOT / config["outputs"]["report"])
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

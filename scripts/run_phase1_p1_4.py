#!/usr/bin/env python3
"""Run P1.4 regional/full Riemannian, hierarchical and late-fusion evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import mne
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.covariance import LedoitWolf
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_riemannian import (
    aligned_probabilities,
    fgmdm_probabilities,
    fit_flat_svm,
    hierarchical_probabilities,
    predictions_from_probabilities,
    score_probabilities,
    tangent_features,
    validate_covariance_blocks,
)


LABEL_MAP = {"A": 0, "F": 1, "C": 2}
CLASS_NAMES = {0: "AD", 1: "FTD", 2: "HC"}


def _fit_covariance(samples_by_channels: np.ndarray) -> np.ndarray:
    covariance = LedoitWolf().fit(samples_by_channels).covariance_
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues = np.linalg.eigvalsh(covariance)
    if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= 0:
        raise ValueError("Ledoit-Wolf produced a non-SPD covariance")
    return covariance


def prepare_covariances(config: dict) -> None:
    preprocessing = config["preprocessing"]
    raw_root = PROJECT_ROOT / preprocessing["raw_root"]
    participants = pd.read_csv(raw_root / "participants.tsv", sep="\t")
    channels = list(preprocessing["channels"])
    regions = {name: list(values) for name, values in preprocessing["regions"].items()}
    flattened = [channel for region in regions.values() for channel in region]
    if sorted(flattened) != sorted(channels) or len(flattened) != len(set(flattened)):
        raise ValueError("P1.4 regions must form a disjoint partition of all 19 channels")
    region_indices = {
        name: np.asarray([channels.index(channel) for channel in values], dtype=int)
        for name, values in regions.items()
    }
    ids, labels, full_rows = [], [], []
    regional_rows = {name: [] for name in regions}
    diagnostics = []
    target_sfreq = float(preprocessing["sampling_rate_hz"])
    for position, row in enumerate(participants.itertuples(index=False), start=1):
        participant_id = str(row.participant_id)
        eeg_path = raw_root / participant_id / "eeg" / f"{participant_id}_task-{preprocessing['task']}_eeg.set"
        raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
        if any(channel not in raw.ch_names for channel in channels):
            raise ValueError(f"Missing P1.4 channel in {participant_id}")
        raw.pick(channels)
        raw.reorder_channels(channels)
        input_sfreq = float(raw.info["sfreq"])
        if input_sfreq != target_sfreq:
            raw.resample(target_sfreq, npad="auto", verbose="ERROR")
        start = int(round(float(preprocessing["settling_seconds"]) * target_sfreq))
        data = raw.get_data()[:, start:]
        if data.shape[1] < int(target_sfreq * 20) or not np.isfinite(data).all():
            raise ValueError(f"Invalid usable EEG for {participant_id}")
        subject_full, subject_regions = [], {name: [] for name in regions}
        minimum_eigenvalue = np.inf
        maximum_condition = 0.0
        for bounds in preprocessing["bands_hz"].values():
            low, high = map(float, bounds)
            sos = signal.butter(4, (low, high), btype="bandpass", fs=target_sfreq, output="sos")
            filtered = signal.sosfiltfilt(sos, data, axis=-1)
            full = _fit_covariance(filtered.T)
            subject_full.append(full)
            eigenvalues = np.linalg.eigvalsh(full)
            minimum_eigenvalue = min(minimum_eigenvalue, float(eigenvalues[0]))
            maximum_condition = max(maximum_condition, float(eigenvalues[-1] / eigenvalues[0]))
            for name, indices in region_indices.items():
                subject_regions[name].append(_fit_covariance(filtered[indices].T))
        ids.append(participant_id)
        labels.append(int(LABEL_MAP[str(row.Group)]))
        full_rows.append(np.stack(subject_full))
        for name in regions:
            regional_rows[name].append(np.stack(subject_regions[name]))
        diagnostics.append(
            {
                "participant_id": participant_id,
                "input_sfreq_hz": input_sfreq,
                "analysis_sfreq_hz": target_sfreq,
                "usable_samples": data.shape[1],
                "usable_seconds": data.shape[1] / target_sfreq,
                "minimum_full_covariance_eigenvalue": minimum_eigenvalue,
                "maximum_full_covariance_condition": maximum_condition,
            }
        )
        print(f"covariance {position}/{len(participants)} {participant_id}", flush=True)
    output = PROJECT_ROOT / config["outputs"]["covariance_cache"]
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "participant_ids": np.asarray(ids),
        "labels": np.asarray(labels, dtype=int),
        "band_names": np.asarray(list(preprocessing["bands_hz"])),
        "channel_names": np.asarray(channels),
        "full": np.stack(full_rows),
    }
    payload.update({f"regional_{name}": np.stack(rows) for name, rows in regional_rows.items()})
    np.savez_compressed(output, **payload)
    pd.DataFrame(diagnostics).to_csv(PROJECT_ROOT / config["outputs"]["diagnostics"], index=False)


def _load_cache(config: dict) -> dict:
    with np.load(PROJECT_ROOT / config["outputs"]["covariance_cache"], allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    n_subjects = len(data["labels"])
    validate_covariance_blocks([data["full"][:, band] for band in range(data["full"].shape[1])], n_subjects)
    for name in config["preprocessing"]["regions"]:
        matrices = data[f"regional_{name}"]
        validate_covariance_blocks([matrices[:, band] for band in range(matrices.shape[1])], n_subjects)
    expected_full_dimension = len(config["preprocessing"]["bands_hz"]) * 19 * 20 // 2
    if expected_full_dimension != 760:
        raise RuntimeError("P1.4 full tangent representation is not 760D")
    return data


def _blocks(data: dict, representation: str, indices: np.ndarray, config: dict) -> list[np.ndarray]:
    if representation == "full":
        matrices = data["full"]
        return [matrices[indices, band] for band in range(matrices.shape[1])]
    output = []
    for name in config["preprocessing"]["regions"]:
        matrices = data[f"regional_{name}"]
        output.extend(matrices[indices, band] for band in range(matrices.shape[1]))
    return output


def _manifest_splits(data: dict, config: dict):
    manifest = pd.read_csv(PROJECT_ROOT / config["evaluation"]["split_manifest"])
    ids = data["participant_ids"].astype(str)
    lookup = {participant_id: index for index, participant_id in enumerate(ids)}
    if set(manifest.participant_id.astype(str)) != set(ids):
        raise ValueError("P1.4 covariance IDs do not match the frozen split manifest")
    for (repeat, fold), group in manifest.groupby(["repeat", "outer_fold"], sort=True):
        def indices(role, inner_fold=-1):
            rows = group[(group.role == role) & (group.inner_fold == inner_fold)]
            return np.asarray([lookup[str(value)] for value in rows.participant_id], dtype=int)
        train, test = indices("outer_train"), indices("outer_test")
        inner = [(indices("inner_train", value), indices("inner_validation", value)) for value in sorted(group.loc[group.inner_fold >= 0, "inner_fold"].unique())]
        yield int(repeat), int(fold), train, test, inner


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = predictions_from_probabilities(probabilities)
    result = {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": json.dumps(confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist()),
    }
    for label, name in CLASS_NAMES.items():
        result[f"recall_{name.lower()}"] = float(np.mean(predictions[labels == label] == label))
    return result


def _inner_scores(data, labels, inner_splits, config, seed):
    c_values = [float(value) for value in config["evaluation"]["c_values"]]
    scores, selected_c = {}, {}
    tangent_cache = {representation: [] for representation in ("full", "regional")}
    for representation in tangent_cache:
        for train, validation in inner_splits:
            x_train, x_validation = tangent_features(
                _blocks(data, representation, train, config),
                _blocks(data, representation, validation, config),
            )
            tangent_cache[representation].append((train, validation, x_train, x_validation))
        c_scores = {}
        for c_value in c_values:
            fold_scores = []
            for inner_index, (train, validation, x_train, x_validation) in enumerate(tangent_cache[representation]):
                model = fit_flat_svm(x_train, labels[train], c_value, seed + inner_index)
                probabilities = aligned_probabilities(model, x_validation)
                fold_scores.append(score_probabilities(labels[validation], probabilities))
            c_scores[c_value] = float(np.mean(fold_scores))
        best_c = max(c_scores, key=lambda value: (c_scores[value], -value))
        selected_c[representation] = best_c
        scores[f"{representation}_tangent_svm"] = c_scores[best_c]
        fgmdm_scores = []
        for train, validation in inner_splits:
            probabilities = fgmdm_probabilities(
                _blocks(data, representation, train, config), labels[train],
                _blocks(data, representation, validation, config),
            )
            fgmdm_scores.append(score_probabilities(labels[validation], probabilities))
        scores[f"{representation}_fgmdm"] = float(np.mean(fgmdm_scores))
    return scores, selected_c


def _paired_comparisons(metrics: pd.DataFrame) -> pd.DataFrame:
    comparisons = [
        ("regional_tangent_svm", "full_tangent_svm"),
        ("full_fgmdm", "full_tangent_svm"),
        ("regional_fgmdm", "regional_tangent_svm"),
        ("hierarchical_tangent", "flat_selected_tangent"),
        ("late_fusion", "flat_selected_tangent"),
    ]
    rows, rng = [], np.random.default_rng(42)
    for candidate, reference in comparisons:
        left = metrics[metrics.branch == candidate].set_index(["repeat", "fold"])
        right = metrics[metrics.branch == reference].set_index(["repeat", "fold"])
        joined = left.join(right, lsuffix="_candidate", rsuffix="_reference", validate="one_to_one")
        for metric in ("balanced_accuracy", "macro_f1", "recall_ftd"):
            delta = (joined[f"{metric}_candidate"] - joined[f"{metric}_reference"]).to_numpy()
            bootstrap = np.asarray([rng.choice(delta, len(delta), replace=True).mean() for _ in range(5000)])
            rows.append({
                "comparison": f"{candidate}_minus_{reference}", "metric": metric,
                "paired_delta_mean": float(delta.mean()),
                "bootstrap_ci_lower": float(np.quantile(bootstrap, 0.025)),
                "bootstrap_ci_upper": float(np.quantile(bootstrap, 0.975)),
                "n_outer_folds": len(delta),
            })
    return pd.DataFrame(rows)


def evaluate(data: dict, config: dict):
    labels = data["labels"].astype(int)
    ids = data["participant_ids"].astype(str)
    metric_rows, prediction_rows, selection_rows = [], [], []
    for split_number, (repeat, fold, train, test, inner) in enumerate(_manifest_splits(data, config)):
        started = time.perf_counter()
        seed = int(config["evaluation"]["split_seed"]) + split_number
        inner_scores, selected_c = _inner_scores(data, labels, inner, config, seed)
        candidate_probabilities = {}
        tangent_outer = {}
        for representation in ("full", "regional"):
            x_train, x_test = tangent_features(
                _blocks(data, representation, train, config),
                _blocks(data, representation, test, config),
            )
            tangent_outer[representation] = (x_train, x_test)
            model = fit_flat_svm(x_train, labels[train], selected_c[representation], seed)
            candidate_probabilities[f"{representation}_tangent_svm"] = aligned_probabilities(model, x_test)
            candidate_probabilities[f"{representation}_fgmdm"] = fgmdm_probabilities(
                _blocks(data, representation, train, config), labels[train],
                _blocks(data, representation, test, config),
            )
        best_tangent_representation = max(
            ("full", "regional"),
            key=lambda value: inner_scores[f"{value}_tangent_svm"],
        )
        best_tangent_name = f"{best_tangent_representation}_tangent_svm"
        flat_selected = candidate_probabilities[best_tangent_name]
        x_train, x_test = tangent_outer[best_tangent_representation]
        hierarchical = hierarchical_probabilities(
            x_train, labels[train], x_test,
            selected_c[best_tangent_representation], seed,
        )
        best_score = max(inner_scores.values())
        tolerance = float(config["evaluation"]["fusion_inner_tolerance_ba"])
        selected_branches = sorted(name for name, score in inner_scores.items() if score >= best_score - tolerance)
        late_fusion = np.mean([candidate_probabilities[name] for name in selected_branches], axis=0)
        branch_probabilities = {
            **candidate_probabilities,
            "flat_selected_tangent": flat_selected,
            "hierarchical_tangent": hierarchical,
            "late_fusion": late_fusion,
        }
        for name, score in inner_scores.items():
            selection_rows.append({
                "repeat": repeat, "fold": fold, "candidate": name,
                "inner_balanced_accuracy": score,
                "selected_for_fusion": name in selected_branches,
                "selected_c": selected_c.get(name.split("_tangent")[0], np.nan),
            })
        for branch, probabilities in branch_probabilities.items():
            row = {
                "repeat": repeat, "fold": fold, "branch": branch,
                "selected_tangent_representation": best_tangent_representation,
                "fusion_branches": "|".join(selected_branches),
                "runtime_seconds_outer_fold": time.perf_counter() - started,
                **_metrics(labels[test], probabilities),
            }
            if branch == "hierarchical_tangent":
                stage_one_predictions = (probabilities[:, 0] + probabilities[:, 1] >= 0.5).astype(int)
                row["stage1_hc_vs_disease_ba"] = float(balanced_accuracy_score((labels[test] != 2).astype(int), stage_one_predictions))
                disease_mask = labels[test] != 2
                conditional_predictions = np.argmax(probabilities[disease_mask, :2], axis=1)
                row["stage2_ad_vs_ftd_ba_true_disease"] = float(balanced_accuracy_score(labels[test][disease_mask], conditional_predictions))
                row["disease_to_hc_error_count"] = int(np.sum(disease_mask & (predictions_from_probabilities(probabilities) == 2)))
            metric_rows.append(row)
            predictions = predictions_from_probabilities(probabilities)
            for local, subject_index in enumerate(test):
                prediction_rows.append({
                    "repeat": repeat, "fold": fold, "branch": branch,
                    "participant_id": ids[subject_index], "true_label": labels[subject_index],
                    "predicted_label": int(predictions[local]),
                    "probability_ad": float(probabilities[local, 0]),
                    "probability_ftd": float(probabilities[local, 1]),
                    "probability_hc": float(probabilities[local, 2]),
                })
        print(f"P1.4 repeat={repeat} fold={fold} selected={selected_branches}", flush=True)
    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows), pd.DataFrame(selection_rows)


def write_report(metrics, paired, selection, summary, path):
    aggregate = metrics.groupby("branch").agg(
        balanced_accuracy=("balanced_accuracy", "mean"),
        macro_f1=("macro_f1", "mean"), ftd_recall=("recall_ftd", "mean"),
    ).sort_values("balanced_accuracy", ascending=False).reset_index()
    hierarchy = metrics[metrics.branch == "hierarchical_tangent"]
    report = f"""# Phase 1 P1.4 — Riemannian & hierarchical classification

## Outcome

All geometry references, scalers, SVM hyperparameters and fusion branches are fitted or selected using training subjects only. Full covariance uses 19 channels and four frequency bands, producing exactly 760 tangent-space dimensions. Regional covariance uses five disjoint anatomical regions with independent Ledoit–Wolf estimates and produces {summary['regional_tangent_dimensions']} dimensions.

{aggregate.to_markdown(index=False, floatfmt='.4f')}

## Hierarchical error propagation

- Mean HC-vs-Disease stage BA: {hierarchy.stage1_hc_vs_disease_ba.mean():.4f}
- Mean conditional AD-vs-FTD stage BA: {hierarchy.stage2_ad_vs_ftd_ba_true_disease.mean():.4f}
- Disease subjects propagated to HC across repeated folds: {int(hierarchy.disease_to_hc_error_count.sum())}

## Paired outer-fold comparisons

{paired.to_markdown(index=False, floatfmt='.4f')}

## Selection

Late fusion averages only candidates within {summary['fusion_inner_tolerance_ba']:.3f} BA of the best inner-CV candidate in each outer fold. Selection frequencies are recorded in `results/phase1_p1_4_branch_selection.csv`. Probabilities are exported for every subject and branch.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/phase1_p1_4.yaml")
    parser.add_argument("--reuse-covariances", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    if not args.reuse_covariances:
        prepare_covariances(config)
    if args.prepare_only:
        return
    data = _load_cache(config)
    metrics, predictions, selection = evaluate(data, config)
    paired = _paired_comparisons(metrics)
    outputs = config["outputs"]
    metrics.to_csv(PROJECT_ROOT / outputs["fold_metrics"], index=False)
    predictions.to_csv(PROJECT_ROOT / outputs["subject_predictions"], index=False)
    paired.to_csv(PROJECT_ROOT / outputs["paired_comparisons"], index=False)
    selection.to_csv(PROJECT_ROOT / outputs["selection"], index=False)
    best = metrics.groupby("branch").balanced_accuracy.mean().idxmax()
    regional_dimensions = len(config["preprocessing"]["bands_hz"]) * sum(
        len(channels) * (len(channels) + 1) // 2
        for channels in config["preprocessing"]["regions"].values()
    )
    summary = {
        "subjects": len(data["labels"]), "full_tangent_dimensions": 760,
        "regional_tangent_dimensions": regional_dimensions,
        "best_branch": str(best),
        "best_mean_balanced_accuracy": float(metrics.groupby("branch").balanced_accuracy.mean().max()),
        "fusion_inner_tolerance_ba": float(config["evaluation"]["fusion_inner_tolerance_ba"]),
    }
    (PROJECT_ROOT / outputs["summary"]).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_report(metrics, paired, selection, summary, PROJECT_ROOT / outputs["report"])
    print(metrics.groupby("branch")[["balanced_accuracy", "macro_f1", "recall_ftd"]].mean().sort_values("balanced_accuracy", ascending=False).to_string())


if __name__ == "__main__":
    main()

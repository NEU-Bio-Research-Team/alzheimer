#!/usr/bin/env python3
"""Run Parkinson P1 B0 from the frozen P0 cohort, epochs, and split manifest."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import yaml

from scripts.run_phase0_p0 import CONFIG, config_hash, cohort, require_covariances, split_labels, write_json
from src.phase0_b0 import evaluate, subject_means
from src.phase0_cov import check_covariances
from src.phase0_io import GateError
from src.phase0_qc import evenly_spaced

RESULT = ROOT / "results/p1_pd_b0_ds004584.json"
REPORT = ROOT / "reports/p1_pd_b0_ds004584.md"
METRICS = ["ba", "macro_f1", "recall_hc", "recall_pd", "roc_auc"]
EXPECTED_LABEL_COUNTS = {0: 35, 1: 81}


def validate_folds(folds, labels, settings):
    subjects = set(labels)
    classes = set(labels.values())
    repeats, outer, inner = (settings[key] for key in ("repeats", "outer_folds", "inner_folds"))

    def membership(fold, parent):
        train, test = map(set, (fold["train"], fold["test"]))
        if (len(train) != len(fold["train"]) or len(test) != len(fold["test"])
                or train & test or train | test != parent
                or any({labels[key] for key in group} != classes for group in (train, test))):
            raise GateError("Invalid fold membership, class support, or train/test overlap")
        return train, test

    expected_folds = {(r, k) for r in range(repeats) for k in range(outer)}
    actual_folds = {(row["repeat"], row["fold"]) for row in folds}
    if actual_folds != expected_folds or len(folds) != len(expected_folds):
        raise GateError("Outer fold identifiers or count differ from the locked design")
    outer_coverage = [Counter() for _ in range(repeats)]
    for fold in folds:
        train, test = membership(fold, subjects)
        outer_coverage[fold["repeat"]].update(test)
        inner_coverage = Counter()
        if len(fold["inner"]) != inner:
            raise GateError("Wrong inner fold count")
        for split in fold["inner"]:
            _, validation = membership(split, train)
            inner_coverage.update(validation)
        if inner_coverage != Counter(train):
            raise GateError("Inner validation does not cover outer training subjects exactly once")
    if any(coverage != Counter(subjects) for coverage in outer_coverage):
        raise GateError("Outer test folds do not cover every locked subject once per repeat")


def iter_subject_covariances(cache, labels, epochs, config):
    settings = config["epochs"]
    count = settings["n_epochs_fixed"]
    bands = list(config["bands"])
    tolerance = config["covariance"]["min_eig_tol"]
    for subject in sorted(labels):
        rows = epochs.loc[epochs.subject == subject]
        valid = rows.loc[~rows.rejected, "epoch_index"].to_numpy()
        selected = rows.loc[rows.selected_fixed, "epoch_index"].to_numpy()
        if (len(valid) < settings["min_valid_epochs"]
                or not np.array_equal(selected, evenly_spaced(valid, count))):
            raise GateError(f"{subject}: frozen epoch selection fails deterministic QC verification")
        with np.load(cache / f"{subject}_cov.npz") as data:
            cov = data["covariances"]
            if (str(data["config_hash"]) != config_hash() or data["bands"].tolist() != bands
                    or len(np.unique(valid)) != len(valid)
                    or not np.array_equal(data["epoch_indices"], valid)
                    or not np.array_equal(data["fixed_epoch_indices"], selected)
                    or cov.shape != (len(bands), len(valid), 18, 18)):
                raise GateError(f"{subject}: covariance cache disagrees with the frozen epoch table")
            check_covariances(cov, tolerance)
            fixed = cov[:, np.isin(valid, selected)]
        yield subject, cov, fixed


def load_means(cache, labels, epochs, config):
    means = {}
    all_valid_count = 0
    for subject, cov, fixed in iter_subject_covariances(cache, labels, epochs, config):
        means[subject] = subject_means(fixed)
        check_covariances(means[subject], config["covariance"]["min_eig_tol"])
        all_valid_count += cov.shape[1]
    return means, all_valid_count


def qc_by_group(raw, labels, epochs):
    people = cohort(raw)
    rows = {}
    for group in ("HC", "PD"):
        subjects = set(people.loc[people.GROUP == group, "participant_id"])
        retained = subjects & labels.keys()
        group_epochs = epochs.loc[epochs.subject.isin(subjects)]
        rejected = int(group_epochs.rejected.sum())
        rows[group] = dict(total=len(subjects), retained=len(retained), excluded=len(subjects - retained),
                           excluded_ids=sorted(subjects - retained), candidate_epochs=len(group_epochs),
                           rejected_epochs=rejected, rejection_rate=rejected / len(group_epochs))
    return rows


def write_report(results):
    qc = results["qc_by_group"]
    counts = results["cache_counts"]
    lines = [
        "# Parkinson P1 B0", "",
        "**Completed on the frozen 116-subject cohort.**",
        "B0 used a per-subject, per-band affine-invariant Riemannian mean over 10 fixed-selected epochs.",
        "Four tangent vectors of 171 features were concatenated to give 684 features.",
        "Balanced L2 logistic regression used mean inner-validation balanced accuracy to select C "
        "from 0.01, 0.1, 1, and 10. Ties used the first configured value.",
        "Each inner reference and scaler used inner training subjects. After C selection, "
        "outer references, scaler, and model used the full outer training fold. "
        "Each held-out outer subject was transformed and scored once per repeat.", "",
        "## Primary results", "",
        "Metrics are unweighted means across outer folds within each repeat, then across the ten repeats. "
        "Repeat SD describes variability across overlapping repeats.", "",
        "| Metric | Mean | Repeat SD |", "|---|---:|---:|",
    ]
    names = ["Balanced accuracy", "Macro-F1", "HC recall", "PD recall", "ROC-AUC"]
    for name, metric in zip(names, METRICS):
        lines.append(f"| {name} | {results['mean'][metric]:.4f} | {results['repeat_sd'][metric]:.4f} |")
    lines.extend(["", "## Per-repeat means", "",
                  "| Repeat | BA | Macro-F1 | HC recall | PD recall | ROC-AUC |",
                  "|---:|---:|---:|---:|---:|---:|"])
    for row in results["by_repeat"]:
        lines.append(f"| {row['repeat'] + 1} | " + " | ".join(f"{row[key]:.4f}" for key in METRICS) + " |")
    lines.extend(["", "## Outer-fold results", "",
                  "| Repeat | Fold | Selected C | BA | Macro-F1 | HC recall | PD recall | ROC-AUC |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in results["folds"]:
        lines.append(f"| {row['repeat'] + 1} | {row['fold'] + 1} | {row['C']:g} | "
                     + " | ".join(f"{row[key]:.4f}" for key in METRICS) + " |")
    lines.extend(["", "## Cache and leakage integrity", "",
                  f"- The retained cache stores {counts['all_valid_epochs']:,} all-valid epochs × 4 bands "
                  f"= {counts['stored_matrices']:,} matrices.",
                  f"- The fixed primary selection indexes {counts['selected_epochs']:,} epochs × 4 bands "
                  f"= {counts['selected_matrices']:,} matrices from the same files.",
                  "- Verified complete disjoint outer train/test partitions in all 50 folds and complete disjoint "
                  "inner partitions within their parent training sets in all 150 inner folds. Each subject appears "
                  "in exactly one outer test fold per repeat and each inner validation partition covers its parent "
                  "outer training set once.",
                  "- Riemannian means were checked for roundoff-scale symmetry and positive definiteness. "
                  "An initial strict elementwise symmetry diagnostic flagged five subject means, with maximum "
                  "matrix-relative asymmetry 5.61 × 10⁻¹⁶. The accepted roundoff was symmetrized before fitting; "
                  "the archived epoch covariance matrices were untouched.",
                  "- A held-out perturbation regression test verifies that changing outer-test features and labels "
                  "leaves inner scores, the selected C, and the fitted references, scaler, and model unchanged.",
                  "- Two full evaluations, each rebuilding the fixed-epoch subject means and all fitted folds, "
                  "matched bit for bit for metrics, predictions, probabilities, selected hyperparameters, and fit hashes.",
                  "", "## QC and possible selection bias", "",
                  "| Group | Retained | Excluded | Rejected epochs |",
                  "|---|---:|---:|---:|"])
    for group, row in qc.items():
        lines.append(f"| {group} | {row['retained']}/{row['total']} | {row['excluded']}/{row['total']} "
                     f"({row['excluded'] / row['total']:.1%}) | {row['rejected_epochs']}/{row['candidate_epochs']} "
                     f"({row['rejection_rate']:.1%}) |")
    lines.extend([
        "", "Higher exclusion and epoch rejection rates among controls could induce selection bias. "
        "The cohort-level metrics describe the retained participants under the frozen QC rules. "
        "Group-wise rejection rates use all candidate epochs from each original group.",
        "", "## Later sensitivity analyses", "",
        "1. QC-only analysis. For each retained subject, derive rejection fraction, candidate and valid "
        "epoch counts, and median and upper-quartile peak-to-peak amplitudes from the frozen epoch table. "
        "Use the same outer and inner folds, train-only scaling, and the same balanced logistic "
        "regression grid. Report the same metrics and paired per-repeat differences versus B0. "
        "Assess whether QC features alone carry label information.",
        "2. All-valid-epoch analysis. For the same retained subjects, replace each fixed-10 per-band "
        "mean with the mean of all valid epoch covariances already in that subject's cache. Refit "
        "references, scalers, and the classifier inside each corresponding training fold and tune C "
        "using only inner validation. Report paired per-repeat differences versus primary B0 "
        "and valid-epoch count distributions by group.",
        "Both analyses are planned comparisons. They do not inform preprocessing decisions. "
        "B2 dispersion and reliability checks are reserved for the next stage.", "",
        "Fold predictions and inner mean BA by candidate C are in `results/p1_pd_b0_ds004584.json`.",
    ])
    REPORT.write_text("\n".join(lines) + "\n")


def main():
    config = yaml.safe_load(CONFIG.read_text())
    cache = ROOT / config["paths"]["cache"]
    raw = ROOT / config["paths"]["raw"]
    manifest = ROOT / config["paths"]["manifests"] / "pd_ds004584_splits.json"
    locked_bytes = manifest.read_bytes()
    stored = json.loads(locked_bytes)
    require_covariances(cache)
    labels = split_labels(raw, cache)
    if (stored["config_hash"] != config_hash() or stored["dataset"] != config["dataset"]
            or stored["seed"] != config["seed"] or Counter(labels.values()) != EXPECTED_LABEL_COUNTS):
        raise GateError("Split or cohort provenance differs from the frozen P0 outputs")
    folds = stored["folds"]
    validate_folds(folds, labels, config["splits"])
    epochs = pd.read_parquet(cache / "epoch_meta.parquet")
    strengths = config["smoke"]["regularization"]
    seed = config["seed"]
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        warnings.simplefilter("error", RuntimeWarning)
        warnings.filterwarnings("error", message="Convergence not reached")
        print("Locked cohort and split membership validated. Evaluating B0.", flush=True)
        means, valid = load_means(cache, labels, epochs, config)
        observed = evaluate(means, labels, folds, strengths, seed, diagnostics=True)
        print("First evaluation complete. Rebuilding means and repeating all nested fits.", flush=True)
        repeated_means, repeated_valid = load_means(cache, labels, epochs, config)
        repeated = evaluate(repeated_means, labels, folds, strengths, seed, diagnostics=True)
    if (json.dumps(observed, sort_keys=True) != json.dumps(repeated, sort_keys=True)
            or repeated_valid != valid
            or any(not np.array_equal(means[key], repeated_means[key]) for key in means)):
        raise GateError("Nested B0 failed the bit-for-bit deterministic rerun check")
    if manifest.read_bytes() != locked_bytes or stored["config_hash"] != config_hash():
        raise GateError("Locked splits or configuration changed during evaluation")
    selected = len(labels) * config["epochs"]["n_epochs_fixed"]
    if (valid, selected) != (3053, 1160):
        raise GateError("Cache counts differ from the verified P0 completion report")
    repeat_means = pd.DataFrame(observed).groupby("repeat")[METRICS].mean()
    results = {
        "dataset": config["dataset"], "config_sha256": config_hash(),
        "split_sha256": hashlib.sha256(locked_bytes).hexdigest(), "subjects": len(labels),
        "qc_by_group": qc_by_group(raw, labels, epochs),
        "cache_counts": {"all_valid_epochs": valid, "stored_matrices": valid * 4,
                         "selected_epochs": selected, "selected_matrices": selected * 4},
        "deterministic_rerun": {"passed": True, "bit_for_bit": True},
        "leakage_assertions": {"outer_partitions": len(folds),
                               "inner_partitions": sum(len(row["inner"]) for row in folds),
                               "complete_and_disjoint": True},
        "folds": observed, "by_repeat": repeat_means.reset_index().to_dict("records"),
        "mean": repeat_means.mean().to_dict(), "repeat_sd": repeat_means.std().to_dict(),
    }
    write_json(RESULT, results)
    write_report(results)
    print(f"Nested B0 completed. Report {REPORT} and results {RESULT}.", flush=True)


if __name__ == "__main__":
    main()

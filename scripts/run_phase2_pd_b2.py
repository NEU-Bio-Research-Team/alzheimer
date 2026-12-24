#!/usr/bin/env python3
"""Run the locked-cohort Parkinson dispersion ablation and supplemental diagnostics."""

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
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from threadpoolctl import threadpool_limits
import yaml

from scripts.run_phase0_p0 import CONFIG, config_hash, require_covariances, split_labels, write_json
from scripts.run_phase1_pd_b0 import (EXPECTED_LABEL_COUNTS, METRICS, RESULT as B0_RESULT,
                                      iter_subject_covariances, qc_by_group, validate_folds)
from src.phase0_b0 import evaluate, subject_means
from src.phase0_cov import check_covariances
from src.phase0_io import GateError
from src.phase2_pd_dispersion import (bootstrap_statistic, dispersion, icc_absolute_agreement,
                                      paired_ba_interval, spearman_pair)

RESULT = ROOT / "results/p2_pd_b2_ds004584.json"
REPORT = ROOT / "reports/p2_pd_b2_ds004584.md"
DRAWS = 2000
QC_FEATURES = ["rejection_fraction", "candidate_count", "valid_count", "median_max_ptp_uv", "q75_max_ptp_uv"]


def snapshot(paths):
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def assert_snapshot(expected):
    if snapshot([ROOT / path for path in expected]) != expected:
        raise GateError("A locked input or B0 artifact changed during P2")


def check_emitted_metrics(rows, reference, folds, dimension):
    if len(rows) != len(reference) or len(rows) != len(folds):
        raise GateError("Comparison has a different outer-fold count from B0")
    for row, baseline, fold in zip(rows, reference, folds):
        key = (row["repeat"], row["fold"], row["test_subjects"])
        if (key != (baseline["repeat"], baseline["fold"], baseline["test_subjects"])
                or key != (fold["repeat"], fold["fold"], fold["test"])
                or row["y_true"] != baseline["y_true"]):
            raise GateError("Fold identities, subjects, or labels do not match the locked comparison")
        y, pred, probability = row["y_true"], row["y_pred"], np.asarray(row["pd_probability"])
        if len(y) != len(fold["test"]) or np.any((probability < 0) | (probability > 1)):
            raise GateError("Invalid prediction length or probability range")
        hc, pd_recall = recall_score(y, pred, labels=[0, 1], average=None)
        scores = [balanced_accuracy_score(y, pred), f1_score(y, pred, average="macro"),
                  hc, pd_recall, roc_auc_score(y, probability)]
        if not np.allclose(scores, [row[key] for key in METRICS], rtol=0, atol=1e-15):
            raise GateError("Reported metrics disagree with saved fold predictions")
        if dimension is not None and row["n_features"] != dimension:
            raise GateError(f"Expected {dimension} input features in every fitted fold")


def summarize(rows):
    repeats = pd.DataFrame(rows).groupby("repeat")[METRICS].mean()
    return dict(mean=repeats.mean().to_dict(), repeat_sd=repeats.std().to_dict(),
                by_repeat=repeats.reset_index().to_dict("records"), folds=rows)


def feature_inputs(cache, labels, epochs, config):
    means, extras, halves, all_valid = {}, {}, {}, {}
    tolerance = config["covariance"]["min_eig_tol"]
    n_valid = n_selected = 0
    for subject, cov, fixed in iter_subject_covariances(cache, labels, epochs, config):
        if fixed.shape != (4, 10, 18, 18):
            raise GateError(f"{subject}: expected 10 primary epochs in each band")
        mean = subject_means(fixed)
        check_covariances(mean, tolerance)
        means[subject] = mean
        extras[subject] = np.array([dispersion(band, center) for band, center in zip(fixed, mean)])
        half_dispersion = []
        for half in (fixed[:, :5], fixed[:, 5:]):
            half_mean = subject_means(half)
            check_covariances(half_mean, tolerance)
            half_dispersion.append([dispersion(band, center) for band, center in zip(half, half_mean)])
        halves[subject] = np.asarray(half_dispersion)
        all_valid[subject] = subject_means(cov)
        check_covariances(all_valid[subject], tolerance)
        n_valid += cov.shape[1]
        n_selected += fixed.shape[1]
    if (n_valid, n_selected) != (3053, 1160):
        raise GateError("P2 epoch counts do not match P0 and P1")
    qc = {}
    for subject in labels:
        rows = epochs.loc[epochs.subject == subject]
        ptp = rows.max_ptp_uv.to_numpy()
        qc[subject] = np.array([rows.rejected.mean(), len(rows), (~rows.rejected).sum(),
                                np.median(ptp), np.quantile(ptp, 0.75)])
    return means, extras, halves, all_valid, qc


def diagnostics(extras, halves, qc, subjects, y, bands, rng):
    reliability, associations = {}, {}
    half_values = np.stack([halves[key] for key in subjects])
    primary = np.stack([extras[key] for key in subjects])
    rejection = np.array([qc[key][0] for key in subjects])
    for index, band in enumerate(bands):
        reliability[band] = bootstrap_statistic(
            half_values[:, :, index], y, icc_absolute_agreement, rng, DRAWS
        )
        pairs = np.column_stack((primary[:, index], rejection))
        associations[band] = {
            name: bootstrap_statistic(pairs[mask], y[mask], spearman_pair, rng, DRAWS)
            for name, mask in (("pooled", y >= 0), ("HC", y == 0), ("PD", y == 1))
        }
    return reliability, associations


def write_report(payload, b0):
    primary = payload["primary"]
    paired = payload["paired_b2_minus_b0"]
    baseline_mean = b0["mean"]
    lines = [
        "# Parkinson P2 B2 dispersion ablation", "",
        "**Complete on the locked cohort of 116 participants (35 HC, 81 PD).**",
        "B2 used the 684 B0 tangent features plus four dispersion values, for 688 features.",
        "Each dispersion value is the mean squared affine-invariant Riemannian distance of the same 10 "
        "selected epoch covariances from their subject-band Fréchet mean. The distance is the sum of "
        "squared log generalized eigenvalues of the epoch covariance relative to that mean.",
        "B2 used the frozen preprocessing and same balanced L2 logistic regression, four candidate C values, "
        "inner balanced-accuracy selection, and 50 outer and 150 inner folds. Each tangent reference and "
        "scaling for all 688 features were fit within the corresponding training fold. Each outer test fold "
        "was evaluated after inner selection and the outer-training refit.", "",
        "## Primary paired comparison", "",
        "Balanced accuracy is the primary metric. The table averages folds within each repeat and then "
        "averages the ten repeats. B0 balanced accuracy ±0.0352 is the SD across the 10 repeat-level "
        "summaries. The same convention applies to B2. This SD describes repeat variability and carries "
        "neither a fold-level interpretation nor a 95% confidence-interval interpretation.",
        "", "| Metric | B0 mean | B2 mean | B2 − B0 | B2 repeat SD |",
        "|---|---:|---:|---:|---:|",
    ]
    metric_names = ["Balanced accuracy", "Macro-F1", "HC recall", "PD recall", "ROC-AUC"]
    for key, name in zip(METRICS, metric_names):
        lines.append(f"| {name} | {baseline_mean[key]:.4f} | {primary['mean'][key]:.4f} | "
                     f"{paired['mean'][key]:+.4f} | {primary['repeat_sd'][key]:.4f} |")
    lo, hi = paired["ba_interval_95"]
    lines.extend([
        "", f"Paired BA difference {paired['mean']['ba']:+.4f}, with a 95% subject-weighted bootstrap "
        f"interval of [{lo:+.4f}, {hi:+.4f}]. The {DRAWS:,} draws assign one exponential weight "
        "per subject, shared across repetitions and models. Each draw recomputes weighted BA within each "
        "outer fold and then averages the matched differences. The interval conditions on these fitted "
        "out-of-fold predictions and does not capture training-set or cohort transport uncertainty. "
        "Repeated folds are dependent.", "",
        "### Repeat summaries", "",
        "| Repeat | B2 BA | B2 macro-F1 | B2 HC recall | B2 PD recall | B2 ROC-AUC | Δ BA | Δ macro-F1 | Δ HC recall | Δ PD recall | Δ ROC-AUC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row, diff in zip(primary["by_repeat"], paired["by_repeat"]):
        lines.append(f"| {row['repeat'] + 1} | " + " | ".join(f"{row[k]:.4f}" for k in METRICS)
                     + " | " + " | ".join(f"{diff[k]:+.4f}" for k in METRICS) + " |")
    lines.extend([
        "", "## Split-half temporal reliability", "",
        "For each subject and band, dispersion was recomputed separately on the first five and last five "
        "chronologically selected epochs, each around its own half-specific Fréchet mean. "
        "ICC(A,1) is the two-way random-effects, single-measure absolute-agreement intraclass correlation. "
        f"The 95% percentile intervals use {DRAWS:,} diagnosis-stratified resamples of subjects, keeping "
        "both halves together. Negative estimates can occur with poor agreement. The first and last halves "
        "come from one recording, so this evaluates within-recording agreement over five epochs per half.",
        "", "| Band | N | ICC(A,1) | 95% interval |",
        "|---|---:|---:|---:|",
    ])
    for band, value in payload["reliability"].items():
        lo, hi = value["interval_95"]
        lines.append(f"| {band} | {value['n']} | {value['estimate']:.3f} | [{lo:.3f}, {hi:.3f}] |")
    lines.extend([
        "", "## Dispersion and frozen QC rejection", "",
        "Spearman correlations use full fixed-10 dispersion and the fraction of each subject's candidate "
        "epochs rejected by frozen QC. The analysis includes retained subjects. "
        "Pooled intervals use diagnosis-stratified resampling. Within-group intervals resample subjects "
        "within the group. The 95% percentile intervals are descriptive and unadjusted for multiplicity.",
        "", "| Band | Group | N | Spearman ρ | 95% interval |", "|---|---|---:|---:|---:|",
    ])
    for band, groups in payload["qc_associations"].items():
        for group, value in groups.items():
            lo, hi = value["interval_95"]
            lines.append(f"| {band} | {group} | {value['n']} | {value['estimate']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines.extend(["", "| Group | Excluded | Rejected candidate epochs across original cohort |",
                  "|---|---:|---:|"])
    for group, row in payload["qc_by_group"].items():
        lines.append(f"| {group} | {row['excluded']}/{row['total']} ({row['excluded']/row['total']:.1%}) | "
                     f"{row['rejected_epochs']}/{row['candidate_epochs']} ({row['rejection_rate']:.1%}) |")
    lines.extend([
        "", "Controls had higher exclusion and rejection rates. Conditioning on retention may create "
        "selection bias and alter the observed dispersion–QC associations. Model comparisons apply to "
        "the retained cohort.", "",
        "## Supplemental sensitivity diagnostics", "",
        "QC-only used rejection fraction, candidate and valid epoch counts, and the median and 75th "
        "percentile of maximum channel peak-to-peak amplitude over candidate epochs. "
        "All-valid B0 used each retained subject's complete valid-epoch cache to compute the four "
        "subject means, then used the same 684 tangent features as B0. Both used the locked folds, "
        "training-only fitting, and the original classifier and search grid. These diagnostics "
        "were kept out of primary B2 fitting and selection.",
        "", "| Diagnostic | BA | Macro-F1 | HC recall | PD recall | ROC-AUC | Δ BA vs B0 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, summary in payload["supplemental"].items():
        lines.append(f"| {name} | " + " | ".join(f"{summary['mean'][key]:.4f}" for key in METRICS)
                     + f" | {summary['mean']['ba'] - baseline_mean['ba']:+.4f} |")
    lines.extend([
        "", "## Integrity and artifacts", "",
        "Two full B2 evaluations produced bit-for-bit identical 688-feature fits, hyperparameters, "
        "predictions, probabilities, and metrics. Metrics were recomputed from emitted predictions, "
        "and B0 and B2 held-out IDs and labels were matched within each locked fold. "
        "B0 artifacts, frozen preprocessing settings, cohort metadata, and split manifest retained "
        "their original SHA-256 hashes.",
        "", "See `results/p2_pd_b2_ds004584.json` for paired subject predictions, per-fold and repeat "
        "metrics, diagnostics, and input hashes, and `reports/p2_pd_b2_run.log` for execution history.",
    ])
    REPORT.write_text("\n".join(lines) + "\n")


def main():
    config = yaml.safe_load(CONFIG.read_text())
    raw, cache, manifest_dir = (ROOT / config["paths"][name] for name in ("raw", "cache", "manifests"))
    manifest = manifest_dir / "pd_ds004584_splits.json"
    b0_files = list((ROOT / "reports").glob("p1_pd_b0*")) + [B0_RESULT]
    protected = snapshot(b0_files + [CONFIG, manifest, cache / "qc_pass.json", cache / "epoch_meta.parquet",
                                   cache / "cov_pass.json", manifest_dir / "ds004584_sha256.json"]
                         + list(cache.glob("sub-*_cov.npz")))
    require_covariances(cache)
    locked = json.loads(manifest.read_text())
    b0 = json.loads(B0_RESULT.read_text())
    labels = split_labels(raw, cache)
    if (Counter(labels.values()) != EXPECTED_LABEL_COUNTS or locked["config_hash"] != config_hash()
            or locked["seed"] != config["seed"] or locked["dataset"] != config["dataset"]
            or b0["split_sha256"] != protected[str(manifest.relative_to(ROOT))]
            or b0["config_sha256"] != config_hash() or b0["subjects"] != len(labels)):
        raise GateError("P2 cohort, B0 artifacts, or folds do not match the locked inputs")
    folds = locked["folds"]
    validate_folds(folds, labels, config["splits"])
    check_emitted_metrics(b0["folds"], b0["folds"], folds, None)
    epochs = pd.read_parquet(cache / "epoch_meta.parquet")
    strengths, seed = config["smoke"]["regularization"], config["seed"]
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        warnings.simplefilter("error", RuntimeWarning)
        warnings.filterwarnings("error", message="Convergence not reached")
        means, extras, halves, all_valid, qc = feature_inputs(cache, labels, epochs, config)
        print("Starting locked-fold primary B2.", flush=True)
        rows = evaluate(means, labels, folds, strengths, seed, diagnostics=True, extra=extras)
        check_emitted_metrics(rows, b0["folds"], folds, 688)
        print("Primary B2 complete. Rebuilding subject features and repeating B2.", flush=True)
        rerun_means, rerun_extras, _, _, _ = feature_inputs(cache, labels, epochs, config)
        repeated = evaluate(rerun_means, labels, folds, strengths, seed, diagnostics=True, extra=rerun_extras)
        if (json.dumps(rows, sort_keys=True) != json.dumps(repeated, sort_keys=True)
                or any(not np.array_equal(means[key], rerun_means[key])
                       or not np.array_equal(extras[key], rerun_extras[key]) for key in labels)):
            raise GateError("B2 deterministic rerun differed")
        print("Running separate QC-only and all-valid B0 supplemental models.", flush=True)
        qc_rows = evaluate(None, labels, folds, strengths, seed, diagnostics=True, extra=qc)
        all_rows = evaluate(all_valid, labels, folds, strengths, seed, diagnostics=True)
    check_emitted_metrics(qc_rows, b0["folds"], folds, len(QC_FEATURES))
    check_emitted_metrics(all_rows, b0["folds"], folds, 684)
    subjects = sorted(labels)
    y = np.array([labels[key] for key in subjects])
    rng = np.random.default_rng(seed)
    print("Computing subject-level uncertainty, reliability, and QC associations.", flush=True)
    with threadpool_limits(limits=1):
        interval = paired_ba_interval(b0["folds"], rows, subjects, rng, DRAWS)
        reliability, associations = diagnostics(extras, halves, qc, subjects, y, config["bands"], rng)
    difference_rows = [
        {"repeat": a["repeat"], "fold": a["fold"], **{key: a[key] - b[key] for key in METRICS}}
        for a, b in zip(rows, b0["folds"])
    ]
    differences = summarize(difference_rows)
    differences["ba_interval_95"] = interval
    protected_b0_predictions = [
        {key: row[key] for key in ("repeat", "fold", "test_subjects", "y_true", "y_pred", "pd_probability")}
        for row in b0["folds"]
    ]
    payload = dict(
        subjects=len(labels), bands=list(config["bands"]), fixed_epochs_per_subject=10, primary_dimension=688,
        input_hashes=protected, deterministic_rerun=True, primary=summarize(rows), b0_predictions=protected_b0_predictions,
        paired_b2_minus_b0=differences, reliability=reliability, qc_associations=associations,
        qc_by_group=qc_by_group(raw, labels, epochs), qc_features=QC_FEATURES, bootstrap_draws=DRAWS,
        subject_diagnostics={
            key: {"group": labels[key], "dispersion": extras[key].tolist(),
                  "first_five_dispersion": halves[key][0].tolist(), "last_five_dispersion": halves[key][1].tolist(),
                  "rejection_rate": float(qc[key][0])} for key in subjects
        },
        supplemental={"QC-only": summarize(qc_rows), "All-valid B0": summarize(all_rows)},
    )
    assert_snapshot(protected)
    write_json(RESULT, payload)
    emitted = json.loads(RESULT.read_text())
    for section, dimension in ((emitted["primary"], 688), (emitted["supplemental"]["QC-only"], 5),
                               (emitted["supplemental"]["All-valid B0"], 684)):
        check_emitted_metrics(section["folds"], b0["folds"], folds, dimension)
    write_report(emitted, b0)
    assert_snapshot(protected)
    print(f"P2 complete. Report {REPORT} and results {RESULT}.", flush=True)


if __name__ == "__main__":
    main()

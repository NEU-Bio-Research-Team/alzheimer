#!/usr/bin/env python3
"""Frozen Parkinson result audit and independent ds004504 dispersion comparison."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.covariance import LedoitWolf
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import yaml

from scripts.run_phase0_p0 import CONFIG, config_hash, split_labels, write_json
from scripts.run_phase1_pd_b0 import iter_subject_covariances, validate_folds
from scripts.run_phase2_pd_b2 import assert_snapshot, check_emitted_metrics, snapshot, summarize
from src.phase0_b0 import evaluate, subject_means
from src.phase0_cov import check_covariances
from src.phase0_io import GateError
from src.phase0_qc import evenly_spaced
from src.phase0_splits import make_splits
from src.phase2_pd_dispersion import dispersion, paired_ba_interval

DRAWS = 2000


def read_json(path):
    return json.loads(path.read_text())


def paired_audit(b0, b2, subjects, seed):
    """Independently reduce subject-cluster weights to class-normalized recall."""
    weights = np.random.default_rng(seed).exponential(size=(DRAWS, len(subjects)))
    positions = {subject: index for index, subject in enumerate(subjects)}
    differences = []
    for old, new in zip(b0, b2, strict=True):
        for key in ("repeat", "fold", "test_subjects", "y_true"):
            if old[key] != new[key]:
                raise GateError(f"Paired predictions disagree on {key}")
        y = np.asarray(new["y_true"])
        w = weights[:, [positions[key] for key in new["test_subjects"]]]
        model_scores = []
        for model in (old, new):
            correct = np.asarray(model["y_pred"]) == y
            recalls = [(w[:, (y == label) & correct].sum(axis=1) / w[:, y == label].sum(axis=1))
                       for label in np.unique(y)]
            model_scores.append(np.mean(recalls, axis=0))
        differences.append(model_scores[1] - model_scores[0])
    independent = np.quantile(np.mean(differences, axis=0), [0.025, 0.975])
    original = paired_ba_interval(b0, b2, subjects, np.random.default_rng(seed), DRAWS)
    np.testing.assert_allclose(independent, original, atol=1e-14, rtol=0)
    return independent.tolist()


def run_pd(config):
    raw = ROOT / config["paths"]["raw"]
    cache = ROOT / config["paths"]["cache"]
    manifest = ROOT / "manifests/pd_ds004584_splits.json"
    b0_file = ROOT / "results/p1_pd_b0_ds004584.json"
    b2_file = ROOT / "results/p2_pd_b2_ds004584.json"
    b0, b2 = read_json(b0_file), read_json(b2_file)
    assert_snapshot(b2["input_hashes"])
    protected = snapshot([b0_file, b2_file, ROOT / "reports/p2_pd_b2_ds004584.md"])
    labels = split_labels(raw, cache)
    folds = read_json(manifest)["folds"]
    validate_folds(folds, labels, config["splits"])
    source, target = b2["b0_predictions"], b2["primary"]["folds"]
    for paired, stored in zip(source, b0["folds"], strict=True):
        if any(stored[key] != value for key, value in paired.items()):
            raise GateError("Embedded P2 baseline predictions differ from frozen B0")
    check_emitted_metrics(target, b0["folds"], folds, 688)
    interval = paired_audit(source, target, sorted(labels), config["seed"])
    np.testing.assert_allclose(interval, b2["paired_b2_minus_b0"]["ba_interval_95"], atol=1e-14, rtol=0)
    decision_path = ROOT / "reports/pd_primary_model_decision.md"
    decision_path.write_text(
        "# Parkinson model decision\n\n"
        "**B0 remains the primary model for ds004584.** The fixed-10 B2 comparison is frozen.\n\n"
        f"B0 balanced accuracy was {b0['mean']['ba']:.4f}. B2 balanced accuracy was "
        f"{b2['primary']['mean']['ba']:.4f}. The paired difference was "
        f"{b2['paired_b2_minus_b0']['mean']['ba']:+.4f}, with a 95% subject-weighted interval "
        f"[{interval[0]:+.4f}, {interval[1]:+.4f}] conditional on the fitted predictions.\n\n"
        "Independent recalculation reproduced the saved interval. Each draw uses one weight per subject "
        "shared across both models and all repeats. Each class recall is normalized by the weighted "
        "total for that class within the fold, then the two recalls receive equal weight. The fold "
        "differences are averaged within each draw. The 50 outer folds share subjects and training data.\n\n"
        "The B0 repeat SD of 0.0352 describes the ten repeat-level summaries. The original B0 and B2 "
        "files and their previous QC and split settings are retained.\n"
    )
    print("Frozen Parkinson decision and bootstrap audit complete; running planned all-valid B2.", flush=True)
    epochs = pd.read_parquet(cache / "epoch_meta.parquet")
    means, extras = {}, {}
    for subject, cov, _ in iter_subject_covariances(cache, labels, epochs, config):
        mean = subject_means(cov)
        check_covariances(mean, config["covariance"]["min_eig_tol"])
        means[subject] = mean
        extras[subject] = np.asarray([dispersion(band, center) for band, center in zip(cov, mean)])
    rows = evaluate(means, labels, folds, config["smoke"]["regularization"],
                    config["seed"], diagnostics=True, extra=extras)
    baseline = b2["supplemental"]["All-valid B0"]
    check_emitted_metrics(rows, baseline["folds"], folds, 688)
    candidate = summarize(rows)
    delta = candidate["mean"]["ba"] - baseline["mean"]["ba"]
    sensitivity_interval = paired_audit(baseline["folds"], rows, sorted(labels), config["seed"])
    write_json(ROOT / "results/pd_all_valid_b2_sensitivity.json", {
        "b2": candidate, "b0_artifact": str(b2_file.relative_to(ROOT)),
        "config_sha256": config_hash(), "preserved_artifact_hashes": protected,
        "b2_minus_b0": {key: candidate["mean"][key] - baseline["mean"][key] for key in candidate["mean"]},
        "ba_interval_95": sensitivity_interval,
    })
    with decision_path.open("a") as report:
        report.write(f"\n## All-valid sensitivity\n\nAll-valid B0 BA was {baseline['mean']['ba']:.4f} "
                     f"and all-valid B2 BA was {candidate['mean']['ba']:.4f} "
                     f"(paired difference {delta:+.4f}, conditional 95% interval "
                     f"[{sensitivity_interval[0]:+.4f}, {sensitivity_interval[1]:+.4f}]). "
                     "The models used the same 116 participants, covariance cache, QC and locked folds. "
                     "The full sensitivity results are in `results/pd_all_valid_b2_sensitivity.json`.\n")
    assert_snapshot(b2["input_hashes"])
    assert_snapshot(protected)


def ad_features(prep, *, retain_epochs=False):
    raw = ROOT / prep["raw_root"]
    people = pd.read_csv(raw / "participants.tsv", sep="\t")
    labels = dict(zip(people.participant_id, people.Group.map({"A": 0, "F": 1, "C": 2})))
    if Counter(labels.values()) != {0: 36, 1: 23, 2: 29}:
        raise GateError("Unexpected ds004504 cohort counts")
    rate = prep["sampling_rate_hz"]
    samples = 4 * rate
    banks = [butter(4, bounds, btype="bandpass", fs=rate, output="sos")
             for bounds in prep["bands_hz"].values()]
    means, extras, counts, epoch_covariances = {}, {}, {}, {}
    for subject in sorted(labels):
        path = raw / subject / "eeg" / f"{subject}_task-{prep['task']}_eeg.set"
        recording = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
        if recording.info["sfreq"] != rate:
            recording.resample(rate, npad="auto", verbose="ERROR")
        data = recording.get_data(picks=prep["channels"])[:, round(prep["settling_seconds"] * rate):]
        counts[subject] = data.shape[1] // samples
        if counts[subject] < 10 or not np.isfinite(data).all():
            raise GateError(f"{subject}: insufficient or nonfinite ds004504 EEG")
        selected = evenly_spaced(np.arange(counts[subject]), 10)
        covariances = []
        for filt in banks:
            band = sosfiltfilt(filt, data, axis=-1)
            covariances.append([LedoitWolf().fit(band[:, i*samples:(i+1)*samples].T).covariance_
                                for i in selected])
        cov = np.asarray(covariances)
        check_covariances(cov, 1e-10)
        means[subject] = subject_means(cov)
        check_covariances(means[subject], 1e-10)
        if retain_epochs:
            epoch_covariances[subject] = cov
        else:
            extras[subject] = np.asarray([dispersion(band, center) for band, center in zip(cov, means[subject])])
    return labels, means, epoch_covariances if retain_epochs else extras, counts


def run_ad(config):
    prep = yaml.safe_load((ROOT / "config/phase1_p1_4.yaml").read_text())["preprocessing"]
    labels, means, extras, counts = ad_features(prep)
    plan = dict(repeats=5, outer_folds=5, inner_folds=3)
    seed = config["seed"]
    result = {"dataset": "ds004504", "epoch_counts": counts, "seed": seed, "nested_cv": plan,
              "class_names": {0: "AD", 1: "FTD", 2: "HC"}}
    lines = [
        "# Independent ds004504 dispersion comparison", "",
        "The three-class AD/FTD/HC comparison is primary. The AD/FTD comparison is supplementary.",
        "Both use the original acquisition reference and ds004504 P1.4 montage, 250 Hz sampling, "
        "three-second settling period, and continuous Butterworth bands (delta 1–4 Hz, theta 4–8 Hz, "
        "alpha 8–13 Hz, beta 13–30 Hz). The existing artifact-rejection policy is none.",
        "The dispersion protocol uses four-second nonoverlapping epochs. A cap of ten evenly spaced "
        "epochs per subject was fixed before model fitting. All 88 subjects met it.",
        "With 19 channels and the acquisition reference, B0 has 760 tangent features and B2 has 764. "
        "Both use balanced logistic regression and the same four C values with train-only fitting. "
        "The new ds004504 splits use five repeats of stratified 5-fold outer and 3-fold inner CV.", "",
    ]
    for task, classes in (("AD/FTD/HC", (0, 1, 2)), ("AD/FTD", (0, 1))):
        task_labels = {key: value for key, value in labels.items() if value in classes}
        folds = make_splits(task_labels, seed=seed, **plan)
        validate_folds(folds, task_labels, plan)
        print(f"ds004504 {task}: {len(task_labels)} subjects, evaluating B0 and B2.", flush=True)
        models = [evaluate(means, task_labels, folds, config["smoke"]["regularization"], seed,
                           diagnostics=True, extra=features, classes=classes)
                  for features in (None, extras)]
        for rows, dimension in zip(models, (760, 764)):
            for row, fold in zip(rows, folds, strict=True):
                if row["n_features"] != dimension or row["test_subjects"] != fold["test"]:
                    raise GateError("ds004504 dimensionality or held-out ordering mismatch")
        interval = paired_audit(*models, sorted(task_labels), seed)
        by_repeat = []
        names = {0: "AD", 1: "FTD", 2: "HC"}
        for rows in models:
            records = []
            for row in rows:
                y, pred = np.asarray(row["y_true"]), np.asarray(row["y_pred"])
                records.append({"repeat": row["repeat"], "ba": row["ba"], "macro_f1": row["macro_f1"],
                                **{f"{names[c]} recall": (pred[y == c] == c).mean() for c in classes}})
            by_repeat.append(pd.DataFrame(records).groupby("repeat").mean())
        a, b = (frame.mean().to_dict() for frame in by_repeat)
        result[task] = {"fold_manifest": folds, "B0": models[0], "B2": models[1],
                        "B0_repeat": by_repeat[0].reset_index().to_dict("records"),
                        "B2_repeat": by_repeat[1].reset_index().to_dict("records"),
                        "B0_mean": a, "B2_mean": b, "ba_interval_95": interval}
        lines.extend([f"## {task}", "", "| Metric | B0 | B2 | B2 − B0 |", "|---|---:|---:|---:|"])
        lines.extend(f"| {key} | {a[key]:.4f} | {b[key]:.4f} | {b[key]-a[key]:+.4f} |" for key in a)
        lines.extend(["", f"Paired BA interval [{interval[0]:+.4f}, {interval[1]:+.4f}] uses shared subject "
                      "weights across both models and all repeats, with equal weight per class. "
                      "The interval is conditional on the fitted predictions.", ""])
    write_json(ROOT / "results/ds004504_b0_b2_dispersion.json", result)
    with (ROOT / "reports/ds004504_b0_b2_dispersion.md").open("w") as report:
        report.write("\n".join(lines) + "Fold predictions and split IDs are in `results/ds004504_b0_b2_dispersion.json`.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("pd", "ad"))
    args = parser.parse_args()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        warnings.filterwarnings("error", message="Convergence not reached")
        {"pd": run_pd, "ad": run_ad}[args.dataset](yaml.safe_load(CONFIG.read_text()))

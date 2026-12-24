#!/usr/bin/env python3
"""Matched subject-level comparison of epoch FBRM and Fréchet-mean models."""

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
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import yaml

from scripts.run_dispersion_followup import ad_features, paired_audit, read_json
from scripts.run_phase0_p0 import CONFIG, write_json
from scripts.run_phase1_pd_b0 import validate_folds
from scripts.run_phase2_pd_b2 import assert_snapshot
from src.phase0_b0 import fit_features, tangent_features
from src.phase0_io import GateError

MODELS = ("epoch FBRM + RBF-SVM", "Fréchet mean + RBF-SVM", "B0 + logistic regression")
CLASS_NAMES = {0: "AD", 1: "FTD", 2: "HC"}


def fold_features(features, partition, epoch_level):
    training = np.stack([features[key] for key in partition["train"]])
    test = np.stack([features[key] for key in partition["test"]])
    if epoch_level:
        # subjects × bands × epochs × channels × channels -> epochs × bands × channels × channels
        training = training.transpose(0, 2, 1, 3, 4).reshape(-1, *training.shape[1:2], *training.shape[-2:])
        test = test.transpose(0, 2, 1, 3, 4).reshape(-1, *test.shape[1:2], *test.shape[-2:])
    references, scaler = fit_features(training)
    train_x = scaler.transform(tangent_features(training, references))
    test_x = scaler.transform(tangent_features(test, references))
    if (train_x.shape[1] != 760 or test_x.shape[1] != 760
            or not np.isfinite(train_x).all() or not np.isfinite(test_x).all()):
        raise GateError("Unexpected matched FBRM feature shape or nonfinite values")
    return train_x, test_x


def classifier(c, seed):
    return SVC(kernel="rbf", C=c, gamma="scale", class_weight="balanced",
               decision_function_shape="ovr", random_state=seed)


def subject_prediction(model, x, subjects, epoch_level):
    scores = model.decision_function(x)
    if epoch_level:
        scores = scores.reshape((subjects, 10, *scores.shape[1:])).mean(axis=1)
        predicted = model.classes_[(scores > 0).astype(int)] if scores.ndim == 1 else model.classes_[scores.argmax(axis=1)]
    else:
        predicted = model.predict(x)
    return predicted, scores


def compare(labels, folds, means, epochs, candidates, seed):
    branches = MODELS[:2]
    results = {branch: [] for branch in branches}
    for fold in folds:
        validation = {branch: np.zeros(len(candidates)) for branch in branches}
        # The two subject-level branches share the exact training transformations.
        for partition in [*fold["inner"], fold]:
            train_y = np.asarray([labels[key] for key in partition["train"]])
            test_y = np.asarray([labels[key] for key in partition["test"]])
            outer = partition is fold
            matrices = {
                True: fold_features(epochs, partition, True),
                False: fold_features(means, partition, False),
            }
            for branch in branches:
                epoch_level = branch == MODELS[0]
                train_x, test_x = matrices[epoch_level]
                fit_y = np.repeat(train_y, 10) if epoch_level else train_y
                grid = [candidates[int(np.argmax(validation[branch] / len(fold["inner"])))]] if outer else candidates
                for index, c in enumerate(grid):
                    model = classifier(c, seed).fit(train_x, fit_y)
                    prediction, scores = subject_prediction(model, test_x, len(test_y), epoch_level)
                    ba = balanced_accuracy_score(test_y, prediction)
                    if not outer:
                        validation[branch][index] += ba
                        continue
                    aucs = [roc_auc_score(test_y == label, scores[:, i] if scores.ndim == 2
                                          else scores if i == 1 else -scores)
                            for i, label in enumerate(model.classes_)]
                    recalls = recall_score(test_y, prediction, labels=model.classes_, average=None)
                    results[branch].append({
                        "repeat": fold["repeat"], "fold": fold["fold"], "test_subjects": fold["test"],
                        "C": c, "inner_mean_ba": (validation[branch] / len(fold["inner"])).tolist(),
                        "y_true": test_y.tolist(), "y_pred": prediction.tolist(), "decision_scores": scores.tolist(),
                        "ba": ba, "macro_f1": f1_score(test_y, prediction, average="macro"),
                        "macro_roc_auc": float(np.mean(aucs)),
                        **{f"{CLASS_NAMES[label]} recall": value for label, value in zip(model.classes_, recalls)},
                    })
    return results


def verified_summary(rows, baseline, folds, subjects, seed):
    for row, reference, fold in zip(rows, baseline, folds, strict=True):
        if row["test_subjects"] != reference["test_subjects"] or row["test_subjects"] != fold["test"]:
            raise GateError("Legacy comparison held-out subject alignment failed")
        for metric, value in (("ba", balanced_accuracy_score(row["y_true"], row["y_pred"])),
                              ("macro_f1", f1_score(row["y_true"], row["y_pred"], average="macro"))):
            np.testing.assert_allclose(row[metric], value, atol=1e-15, rtol=0)
    metrics = pd.DataFrame(rows).select_dtypes(include="number").drop(columns=["C", "fold"])
    by_repeat = metrics.groupby("repeat").mean()
    return {"folds": rows, "by_repeat": by_repeat.reset_index().to_dict("records"),
            "mean": by_repeat.mean().to_dict(), "ba_interval_vs_logistic": paired_audit(baseline, rows, subjects, seed)}


def main():
    frozen = read_json(ROOT / "manifests/dispersion_followup_freeze.json")
    assert_snapshot(frozen["sha256"])
    source = ROOT / "results/ds004504_b0_b2_dispersion.json"
    locked = read_json(source)
    cfg = yaml.safe_load(CONFIG.read_text())
    prep = yaml.safe_load((ROOT / "config/phase1_p1_4.yaml").read_text())["preprocessing"]
    labels, means, epochs, counts = ad_features(prep, retain_epochs=True)
    if counts != locked["epoch_counts"]:
        raise GateError("Epoch counts no longer match the frozen dispersion comparison")
    candidates = cfg["smoke"]["regularization"]
    seed = locked["seed"]
    payload = {"split_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "candidates_C": candidates, "rbf_gamma": "scale",
               "class_names": CLASS_NAMES, "tasks": {}}
    report = [
        "# Matched ds004504 legacy baseline comparison", "",
        "AD versus FTD is primary. The three-class task is supplementary. Both reuse the exact "
        "frozen dispersion-analysis subject folds. The models share acquisition reference, 19 channels, "
        "250 Hz sampling, three-second settling, four continuous filter bands, Ledoit–Wolf covariance, "
        "and the same ten evenly spaced four-second epochs. The existing QC policy has no artifact exclusion.",
        "", "The original FBRM code reports epoch predictions. This matched implementation keeps its "
        "epoch-level Riemannian features and RBF-SVM and adds a subject-level scoring rule. It averages "
        "the ten signed SVM decision margins within each subject and thresholds at zero for AD versus FTD. "
        "For three classes it averages one-vs-rest decision scores and selects the highest. Every "
        "training subject contributes ten epochs. The Fréchet-mean branches pool the same epochs before fitting "
        "one example per subject.",
        "", "Every inner and outer training partition fits its own per-band tangent references and scaler. "
        "All models use balanced classes, the same inner C grid, and inner subject-level BA. RBF gamma "
        "uses the training-derived scikit-learn scale setting. Outer margins and labels are saved. "
        "Balanced accuracy is primary, and ROC-AUC is computed from decision scores (macro one-vs-rest "
        "for three classes). Paired intervals use shared subject weights across repeats and are conditional "
        "on the fitted predictions.", "",
    ]
    for task, classes in (("AD/FTD", (0, 1)), ("AD/FTD/HC", (0, 1, 2))):
        task_labels = {key: value for key, value in labels.items() if value in classes}
        folds = locked[task]["fold_manifest"]
        validate_folds(folds, task_labels, locked["nested_cv"])
        print(f"{task}: nested evaluation on {len(task_labels)} subjects", flush=True)
        rows = compare(task_labels, folds, means, epochs, candidates, seed)
        baseline = []
        for old, fold in zip(locked[task]["B0"], folds, strict=True):
            if (old["test_subjects"] != fold["test"]
                    or old["y_true"] != [task_labels[key] for key in fold["test"]]):
                raise GateError("Frozen B0 predictions disagree with matched folds or labels")
            probability = np.asarray(old["class_probabilities"])
            recalls = recall_score(old["y_true"], old["y_pred"], labels=classes, average=None)
            auc = np.mean([roc_auc_score(np.asarray(old["y_true"]) == label, probability[:, i])
                           for i, label in enumerate(classes)])
            baseline.append({**old, "decision_scores": probability.tolist(), "macro_roc_auc": float(auc),
                             **{f"{CLASS_NAMES[label]} recall": value for label, value in zip(classes, recalls)}})
        rows[MODELS[2]] = baseline
        task_summary = {branch: verified_summary(result, baseline, folds, sorted(task_labels), seed)
                        for branch, result in rows.items()}
        payload["tasks"][task] = task_summary
        reference = task_summary[MODELS[2]]["mean"]["ba"]
        report.extend([f"## {task}", "", "| Model | BA | Macro-F1 | ROC-AUC | Δ BA vs logistic B0 | Paired 95% interval |",
                       "|---|---:|---:|---:|---:|---|"])
        for branch, summary in task_summary.items():
            m = summary["mean"]
            low, high = summary["ba_interval_vs_logistic"]
            report.append(f"| {branch} | {m['ba']:.4f} | {m['macro_f1']:.4f} | {m['macro_roc_auc']:.4f} | "
                          f"{m['ba']-reference:+.4f} | [{low:+.4f}, {high:+.4f}] |")
        legacy, mean_svm = (task_summary[branch] for branch in MODELS[:2])
        interval = paired_audit(legacy["folds"], mean_svm["folds"], sorted(task_labels), seed)
        delta = mean_svm["mean"]["ba"] - legacy["mean"]["ba"]
        payload["tasks"][task]["mean_svm_minus_epoch_svm"] = {"ba_difference": delta, "interval_95": interval}
        print(f"{task}: matched models and prediction checks complete.", flush=True)
        report.extend(["", f"Fréchet-mean RBF-SVM minus epoch FBRM RBF-SVM BA was {delta:+.4f} "
                       f"[{interval[0]:+.4f}, {interval[1]:+.4f}].", ""])
    assert_snapshot(frozen["sha256"])
    write_json(ROOT / "results/ds004504_legacy_fbrm_comparison.json", payload)
    report.append("The logistic branch reuses the verified out-of-fold predictions and inner selections from the frozen B0 comparison. It uses class probabilities for ROC-AUC. The SVM branches use decision margins.")
    (ROOT / "reports/ds004504_legacy_fbrm_comparison.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        warnings.filterwarnings("error", message="Convergence not reached")
        main()

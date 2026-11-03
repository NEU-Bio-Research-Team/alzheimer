"""Leakage-safe threshold and calibration analysis for the ds007526 pilot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from src.phase5_parkinson import (
    METHODS,
    _classifier,
    _positive_probability,
    _select_c,
    _transform_features,
)


def _positive_decision_score(model: Any, features: np.ndarray) -> np.ndarray:
    classifier = model.named_steps["calibratedclassifiercv"]
    classes = list(classifier.classes_)
    scaled_features = model.named_steps["standardscaler"].transform(features)
    if not classifier.calibrated_classifiers_:
        raise RuntimeError("Calibrated classifier has no fitted base estimator")
    fitted_calibrator = classifier.calibrated_classifiers_[0]
    estimator = fitted_calibrator.estimator
    scores = np.asarray(estimator.decision_function(scaled_features))
    if 1 not in classes:
        raise ValueError("PD positive label 1 is absent from the fitted classifier")
    positive_index = classes.index(1)
    if positive_index == 0:
        scores = -scores
    if len(fitted_calibrator.calibrators) != 1:
        raise RuntimeError("Expected one binary sigmoid calibrator")
    calibrator = fitted_calibrator.calibrators[0]
    slope = float(calibrator.a_)
    if slope == 0 or not np.isfinite(slope):
        raise FloatingPointError("Sigmoid calibrator has an invalid slope")
    # sklearn's sigmoid is parameterized as expit(-(a * score + b)).
    scores *= -np.sign(slope)
    return scores


def _classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "pd_recall": float(
            ((predictions[labels == 1] == 1).sum() / max(1, (labels == 1).sum()))
        ),
        "hc_specificity": float(
            ((predictions[labels == 0] == 0).sum() / max(1, (labels == 0).sum()))
        ),
        "auroc_pd": float(roc_auc_score(labels, probabilities)),
        "auprc_pd": float(average_precision_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
    }


def _threshold_candidates(scores: np.ndarray) -> np.ndarray:
    unique = np.unique(np.asarray(scores, dtype=float))
    candidates = np.concatenate(
        [
            np.asarray([0.5]),
            unique,
            np.nextafter(unique, np.inf),
            np.asarray([-np.inf, np.inf]),
        ]
    )
    return np.unique(candidates)


def select_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    default_threshold: float = 0.5,
) -> tuple[float, float]:
    """Select balanced-accuracy threshold, preferring the closest to 0.5."""
    candidates = _threshold_candidates(probabilities)
    scores = np.asarray(
        [
            balanced_accuracy_score(labels, probabilities >= threshold)
            for threshold in candidates
        ]
    )
    best_score = float(scores.max())
    tied = candidates[np.isclose(scores, best_score, rtol=0.0, atol=1e-12)]
    threshold = min(tied, key=lambda value: (abs(value - default_threshold), value))
    return float(threshold), best_score


def _inner_cross_fitted_scores(
    covariances: np.ndarray,
    psd: np.ndarray,
    labels: np.ndarray,
    method: str,
    c_value: float,
    inner_splits: int,
    seed: int,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    splitter = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    probabilities = np.empty(len(labels), dtype=float)
    decisions = np.empty(len(labels), dtype=float)
    reference_diagnostics = []
    for fold_index, (train_index, validation_index) in enumerate(
        splitter.split(np.zeros(len(labels)), labels)
    ):
        train_features, validation_features, diagnostic = _transform_features(
            method,
            covariances[train_index],
            covariances[validation_index],
            psd[train_index],
            psd[validation_index],
            config=config,
        )
        model = _classifier(c_value, seed + fold_index)
        model.fit(train_features, labels[train_index])
        probabilities[validation_index] = _positive_probability(model, validation_features)
        decisions[validation_index] = _positive_decision_score(model, validation_features)
        reference_diagnostics.append(diagnostic)
    return labels.copy(), probabilities, decisions, reference_diagnostics


def run_threshold_cv(
    covariances: np.ndarray,
    psd: np.ndarray,
    labels: np.ndarray,
    participants: pd.DataFrame,
    config: dict[str, Any],
    methods: tuple[str, ...] = METHODS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    outer_splits = int(config["outer_splits"])
    outer_repeats = int(config["outer_repeats"])
    c_values = [float(value) for value in config["svm_c_values"]]
    outer_cv = RepeatedStratifiedKFold(
        n_splits=outer_splits,
        n_repeats=outer_repeats,
        random_state=int(config["split_seed"]),
    )
    split_indices = list(outer_cv.split(np.zeros(len(labels)), labels))
    fold_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    subject_ids = participants["participant_id"].astype(str).to_numpy()

    for method in methods:
        for split_number, (train_index, validation_index) in enumerate(split_indices):
            seed = int(config["split_seed"]) + split_number
            best_c, inner_c_scores, _ = _select_c(
                covariances[train_index],
                psd[train_index],
                labels[train_index],
                method,
                c_values,
                int(config["inner_splits"]),
                seed,
                config,
            )
            inner_labels, inner_probabilities, inner_decisions, inner_diagnostics = (
                _inner_cross_fitted_scores(
                    covariances[train_index],
                    psd[train_index],
                    labels[train_index],
                    method,
                    best_c,
                    int(config["inner_splits"]),
                    seed + 1000,
                    config,
                )
            )
            threshold, inner_threshold_ba = select_threshold(
                inner_labels, inner_probabilities
            )
            train_features, validation_features, outer_diagnostic = _transform_features(
                method,
                covariances[train_index],
                covariances[validation_index],
                psd[train_index],
                psd[validation_index],
                config=config,
            )
            model = _classifier(best_c, seed)
            model.fit(train_features, labels[train_index])
            probabilities = _positive_probability(model, validation_features)
            decisions = _positive_decision_score(model, validation_features)
            default_predictions = (probabilities >= 0.5).astype(int)
            threshold_predictions = (probabilities >= threshold).astype(int)
            default_metrics = _classification_metrics(
                labels[validation_index], default_predictions, probabilities
            )
            threshold_metrics = _classification_metrics(
                labels[validation_index], threshold_predictions, probabilities
            )
            repeat = split_number // outer_splits
            fold = split_number % outer_splits
            row: dict[str, Any] = {
                "method": method,
                "repeat": repeat,
                "fold": fold,
                "n_train_subjects": len(train_index),
                "n_validation_subjects": len(validation_index),
                "selected_c": best_c,
                "inner_balanced_accuracy_by_c": json.dumps(inner_c_scores, sort_keys=True),
                "inner_selected_threshold": threshold,
                "inner_selected_threshold_balanced_accuracy": inner_threshold_ba,
                "inner_probability_brier_score": brier_score_loss(
                    inner_labels, inner_probabilities
                ),
                "inner_probability_auroc": roc_auc_score(inner_labels, inner_probabilities),
                "inner_decision_probability_rank_agreement": float(
                    np.corrcoef(
                        np.argsort(np.argsort(inner_decisions)),
                        np.argsort(np.argsort(inner_probabilities)),
                    )[0, 1]
                ),
                "outer_reference_diagnostics": json.dumps(
                    {"inner": inner_diagnostics, "outer": outer_diagnostic},
                    sort_keys=True,
                ),
                "default_threshold": 0.5,
                **{f"default_{key}": value for key, value in default_metrics.items()},
                **{f"threshold_{key}": value for key, value in threshold_metrics.items()},
            }
            fold_rows.append(row)
            for local_index, subject_index in enumerate(validation_index):
                prediction_rows.append(
                    {
                        "method": method,
                        "repeat": repeat,
                        "fold": fold,
                        "subject_index": int(subject_index),
                        "participant_id": subject_ids[subject_index],
                        "true_label": int(labels[subject_index]),
                        "decision_score": float(decisions[local_index]),
                        "pd_probability": float(probabilities[local_index]),
                        "default_threshold": 0.5,
                        "selected_threshold": threshold,
                        "default_prediction": int(default_predictions[local_index]),
                        "threshold_prediction": int(threshold_predictions[local_index]),
                        "selected_c": best_c,
                    }
                )

    fold_frame = pd.DataFrame(fold_rows)
    predictions_frame = pd.DataFrame(prediction_rows)
    summary_rows = []
    for method, rows in fold_frame.groupby("method", sort=True):
        summary: dict[str, Any] = {"method": method, "n_outer_folds": len(rows)}
        for metric in (
            "balanced_accuracy",
            "macro_f1",
            "pd_recall",
            "hc_specificity",
            "auroc_pd",
            "auprc_pd",
            "brier_score",
        ):
            for operating_point in ("default", "threshold"):
                values = rows[f"{operating_point}_{metric}"].to_numpy(float)
                summary[f"{operating_point}_{metric}_mean"] = float(values.mean())
                summary[f"{operating_point}_{metric}_sd"] = float(values.std(ddof=0))
        thresholds = rows["inner_selected_threshold"].to_numpy(float)
        summary["selected_threshold_mean"] = float(thresholds.mean())
        summary["selected_threshold_median"] = float(np.median(thresholds))
        summary["selected_threshold_min"] = float(thresholds.min())
        summary["selected_threshold_max"] = float(thresholds.max())
        summary_rows.append(summary)
    return fold_frame, predictions_frame, pd.DataFrame(summary_rows)


def save_phase6_figures(
    predictions: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = list(predictions["method"].drop_duplicates())
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(methods)))

    figure, axis = plt.subplots(figsize=(7, 6))
    for method, color in zip(methods, colors):
        rows = predictions.loc[predictions["method"] == method]
        false_positive, true_positive, _ = roc_curve(
            rows["true_label"], rows["pd_probability"]
        )
        axis.plot(
            false_positive,
            true_positive,
            label=f"{method} (AUROC={roc_auc_score(rows.true_label, rows.pd_probability):.3f})",
            color=color,
        )
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Development OOF ROC")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "06_roc_curves.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(methods), figsize=(3.5 * len(methods), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for axis, method in zip(axes, methods):
        rows = predictions.loc[predictions["method"] == method]
        for label, name, color in ((0, "HC", "tab:blue"), (1, "PD", "tab:orange")):
            axis.hist(
                rows.loc[rows.true_label == label, "pd_probability"],
                bins=np.linspace(0, 1, 11),
                alpha=0.6,
                label=name,
                color=color,
            )
        axis.set_title(method)
        axis.set_xlabel("Calibrated PD probability")
    axes[0].set_ylabel("OOF subject count")
    axes[-1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "06_probability_distributions.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 6))
    for method, color in zip(methods, colors):
        rows = predictions.loc[predictions["method"] == method]
        fraction_positive, mean_predicted = calibration_curve(
            rows["true_label"], rows["pd_probability"], n_bins=5, strategy="quantile"
        )
        axis.plot(mean_predicted, fraction_positive, "o-", label=method, color=color)
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(
        xlabel="Mean predicted PD probability",
        ylabel="Observed PD frequency",
        title="Development OOF calibration",
    )
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "06_calibration_curves.png", dpi=180)
    plt.close(figure)

"""Unified decision-head ablation for the AD/FTD/HC and PD/HC tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from pyriemann.utils.mean import mean_riemann

from src.phase5_parkinson import (
    spd_log,
    spd_power,
    vectorize_symmetric,
)
from src.phase6_threshold_calibration import select_threshold


HEADS = ("rbf_svm", "linear_svm", "logistic_regression", "pca_linear_svm")
REPRESENTATIONS = ("psd", "airm", "logeuclidean")


def _transform_frozen(
    representation: str,
    train_covariances: np.ndarray,
    eval_covariances: np.ndarray,
    train_psd: np.ndarray,
    eval_psd: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply the frozen Phase 5 representations with a stable AIRM mean solver."""
    bands = range(train_covariances.shape[1])
    if representation == "psd":
        return (
            train_psd.reshape(len(train_psd), -1),
            eval_psd.reshape(len(eval_psd), -1),
            {"method": representation},
        )
    train_blocks = []
    eval_blocks = []
    diagnostics = []
    for band in bands:
        train_matrices = train_covariances[:, band]
        eval_matrices = eval_covariances[:, band]
        if representation == "airm":
            reference = mean_riemann(
                train_matrices,
                tol=float(config["airm_mean_tolerance"]),
                maxiter=int(config["airm_mean_max_iterations"]),
            )
            inverse_root = spd_power(reference, -0.5)
            train_block = np.stack(
                [vectorize_symmetric(spd_log(inverse_root @ m @ inverse_root)) for m in train_matrices]
            )
            eval_block = np.stack(
                [vectorize_symmetric(spd_log(inverse_root @ m @ inverse_root)) for m in eval_matrices]
            )
            diagnostics.append(
                {
                    "band": band,
                    "solver": "pyriemann.mean_riemann",
                    "reference_min_eigenvalue": float(np.linalg.eigvalsh(reference)[0]),
                }
            )
        else:
            train_logs = np.stack([spd_log(m) for m in train_matrices])
            eval_logs = np.stack([spd_log(m) for m in eval_matrices])
            reference_log = train_logs.mean(axis=0)
            train_block = np.stack(
                [vectorize_symmetric(m - reference_log) for m in train_logs]
            )
            eval_block = np.stack(
                [vectorize_symmetric(m - reference_log) for m in eval_logs]
            )
            diagnostics.append(
                {
                    "band": band,
                    "solver": "arithmetic_mean_of_matrix_logs",
                    "reference_min_eigenvalue": float(
                        np.linalg.eigvalsh(np.mean(train_matrices, axis=0))[0]
                    ),
                }
            )
        train_blocks.append(train_block)
        eval_blocks.append(eval_block)
    return np.concatenate(train_blocks, axis=1), np.concatenate(eval_blocks, axis=1), {
        "method": representation,
        "references": diagnostics,
    }


def _head_model(head: str, c_value: float, seed: int) -> Any:
    if head == "rbf_svm":
        estimator = SVC(
            kernel="rbf", C=c_value, class_weight="balanced", random_state=seed
        )
        return make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3, ensemble=False),
        )
    if head == "linear_svm":
        estimator = LinearSVC(C=c_value, class_weight="balanced", random_state=seed)
        return make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3, ensemble=False),
        )
    if head == "logistic_regression":
        estimator = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        )
        return make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3, ensemble=False),
        )
    if head == "pca_linear_svm":
        estimator = LinearSVC(C=c_value, class_weight="balanced", random_state=seed)
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=0.95, svd_solver="full", random_state=seed),
            CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3, ensemble=False),
        )
    raise ValueError(f"Unknown decision head: {head}")


def _probabilities(model: Any, features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(features))
    classes = np.asarray(model.classes_)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("Classifier probabilities do not match fitted class order")
    if set(classes.tolist()) != set(np.unique(labels).tolist()):
        raise ValueError("Classifier class order differs from task labels")
    return probabilities


def _fit_predict(
    head: str,
    c_value: float,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    eval_features: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    model = _head_model(head, c_value, seed)
    model.fit(train_features, train_labels)
    return model.predict(eval_features), _probabilities(model, eval_features, train_labels)


def _select_c(
    head: str,
    representation: str,
    covariances: np.ndarray,
    psd: np.ndarray,
    labels: np.ndarray,
    c_values: list[float],
    config: dict[str, Any],
    seed: int,
) -> tuple[float, dict[float, float]]:
    splitter = StratifiedKFold(
        n_splits=int(config["inner_splits"]), shuffle=True, random_state=seed
    )
    scores: dict[float, float] = {}
    for c_value in c_values:
        fold_scores = []
        for fold_index, (train_index, validation_index) in enumerate(
            splitter.split(np.zeros(len(labels)), labels)
        ):
            x_train, x_validation, _ = _transform_frozen(
                representation,
                covariances[train_index],
                covariances[validation_index],
                psd[train_index],
                psd[validation_index],
                config=config,
            )
            predictions, _ = _fit_predict(
                head, c_value, x_train, labels[train_index], x_validation, seed + fold_index
            )
            fold_scores.append(balanced_accuracy_score(labels[validation_index], predictions))
        scores[c_value] = float(np.mean(fold_scores))
    return max(scores, key=lambda value: (scores[value], -value)), scores


def _inner_binary_threshold(
    head: str,
    representation: str,
    c_value: float,
    covariances: np.ndarray,
    psd: np.ndarray,
    labels: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[float, float]:
    splitter = StratifiedKFold(
        n_splits=int(config["inner_splits"]), shuffle=True, random_state=seed
    )
    probabilities = np.empty(len(labels), dtype=float)
    for fold_index, (train_index, validation_index) in enumerate(
        splitter.split(np.zeros(len(labels)), labels)
    ):
        x_train, x_validation, _ = _transform_frozen(
            representation,
            covariances[train_index],
            covariances[validation_index],
            psd[train_index],
            psd[validation_index],
            config=config,
        )
        _, fold_probabilities = _fit_predict(
            head, c_value, x_train, labels[train_index], x_validation, seed + fold_index
        )
        positive_index = 1
        probabilities[validation_index] = fold_probabilities[:, positive_index]
    return select_threshold(labels, probabilities)


def _metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": json.dumps(confusion_matrix(labels, predictions).tolist()),
    }
    for label in sorted(np.unique(labels)):
        result[f"recall_class_{label}"] = float(
            ((predictions[labels == label] == label).sum() / (labels == label).sum())
        )
    if len(np.unique(labels)) == 2:
        positive_index = list(sorted(np.unique(labels))).index(1)
        result["auroc"] = float(roc_auc_score(labels, probabilities[:, positive_index]))
        result["auprc"] = float(
            average_precision_score(labels, probabilities[:, positive_index])
        )
    else:
        result["auroc"] = float(
            roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
        )
        result["auprc"] = float("nan")
    return result


def run_ablation(
    covariances: np.ndarray,
    psd: np.ndarray,
    labels: np.ndarray,
    participant_ids: np.ndarray,
    task: str,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outer = RepeatedStratifiedKFold(
        n_splits=int(config["outer_splits"]),
        n_repeats=int(config["outer_repeats"]),
        random_state=int(config["split_seed"]),
    )
    splits = list(outer.split(np.zeros(len(labels)), labels))
    c_values = [float(value) for value in config["svm_c_values"]]
    result_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for representation in REPRESENTATIONS:
        for head in HEADS:
            for split_number, (train_index, validation_index) in enumerate(splits):
                seed = int(config["split_seed"]) + split_number
                c_value, c_scores = _select_c(
                    head, representation, covariances[train_index], psd[train_index],
                    labels[train_index], c_values, config, seed
                )
                x_train, x_validation, diagnostics = _transform_frozen(
                    representation,
                    covariances[train_index],
                    covariances[validation_index],
                    psd[train_index],
                    psd[validation_index],
                    config=config,
                )
                predictions, probabilities = _fit_predict(
                    head, c_value, x_train, labels[train_index], x_validation, seed
                )
                decision_threshold = 0.5
                if len(np.unique(labels)) == 2:
                    decision_threshold, inner_ba = _inner_binary_threshold(
                        head, representation, c_value, covariances[train_index],
                        psd[train_index], labels[train_index], config, seed + 1000
                    )
                    positive_index = list(sorted(np.unique(labels))).index(1)
                    tuned_predictions = (
                        probabilities[:, positive_index] >= decision_threshold
                    ).astype(int)
                else:
                    inner_ba = float("nan")
                    tuned_predictions = predictions.copy()
                repeat = split_number // int(config["outer_splits"])
                fold = split_number % int(config["outer_splits"])
                common = {
                    "task": task,
                    "representation": representation,
                    "head": head,
                    "repeat": repeat,
                    "fold": fold,
                    "selected_c": c_value,
                    "inner_balanced_accuracy_by_c": json.dumps(c_scores, sort_keys=True),
                    "inner_selected_threshold": decision_threshold,
                    "inner_threshold_balanced_accuracy": inner_ba,
                    "reference_diagnostics": json.dumps(diagnostics, sort_keys=True),
                }
                for policy, policy_predictions in (
                    ("argmax", predictions),
                    ("inner_threshold" if len(np.unique(labels)) == 2 else "argmax", tuned_predictions),
                ):
                    if policy == "argmax" and policy != "inner_threshold":
                        metrics = _metrics(labels[validation_index], policy_predictions, probabilities)
                        result_rows.append({**common, "decision_policy": policy, **metrics})
                    elif policy == "inner_threshold":
                        metrics = _metrics(labels[validation_index], policy_predictions, probabilities)
                        result_rows.append({**common, "decision_policy": policy, **metrics})
                for local_index, subject_index in enumerate(validation_index):
                    prediction_rows.append(
                        {
                            **common,
                            "participant_id": str(participant_ids[subject_index]),
                            "true_label": int(labels[subject_index]),
                            "predicted_label": int(predictions[local_index]),
                            "tuned_predicted_label": int(tuned_predictions[local_index]),
                            "probabilities": json.dumps(probabilities[local_index].tolist()),
                        }
                    )
    return pd.DataFrame(result_rows), pd.DataFrame(prediction_rows)


def save_comparison_figure(results: pd.DataFrame, output_path: Path) -> None:
    summary = (
        results.groupby(["task", "representation", "head", "decision_policy"])
        .balanced_accuracy.agg(["mean", "std"])
        .reset_index()
    )
    tasks = list(summary.task.unique())
    figure, axes = plt.subplots(1, len(tasks), figsize=(8 * len(tasks), 6), squeeze=False)
    for axis, task in zip(axes[0], tasks):
        rows = summary[summary.task == task]
        labels = [f"{r.representation}\n{r.head}\n{r.decision_policy}" for r in rows.itertuples()]
        axis.bar(np.arange(len(rows)), rows["mean"], yerr=rows["std"], capsize=3)
        axis.set_xticks(np.arange(len(rows)), labels, rotation=80, ha="right", fontsize=7)
        axis.set_ylim(0, 1)
        axis.set_title(task)
        axis.set_ylabel("Balanced accuracy")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)

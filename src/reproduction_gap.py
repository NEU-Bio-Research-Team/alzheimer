"""Controlled task/protocol alignment and FTD diagnostics for ds004504."""

from __future__ import annotations

import json
import time
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASS_NAMES = {0: "AD", 1: "FTD", 2: "HC"}
TASKS = {
    "AD_vs_HC": (0, 2),
    "FTD_vs_HC": (1, 2),
    "AD_vs_FTD": (0, 1),
    "AD_vs_FTD_vs_HC": (0, 1, 2),
}
POSITIVE_CLASS = {"AD_vs_HC": 0, "FTD_vs_HC": 1, "AD_vs_FTD": 0}


def fit_transform_train_only(x_train: np.ndarray, x_evaluation: np.ndarray):
    imputer = SimpleImputer(strategy="mean", keep_empty_features=True)
    train = imputer.fit_transform(x_train)
    evaluation = imputer.transform(x_evaluation)
    scaler = StandardScaler()
    return scaler.fit_transform(train), scaler.transform(evaluation)


def aligned_probabilities(model: SVC, features: np.ndarray, class_order: Iterable[int]) -> np.ndarray:
    order = tuple(int(value) for value in class_order)
    raw = model.predict_proba(features)
    output = np.zeros((len(features), len(order)), dtype=float)
    for source, label in enumerate(model.classes_):
        output[:, order.index(int(label))] = raw[:, source]
    return output


def aggregate_subject_probabilities(
    participant_ids: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(participant_ids).astype(str)
    unique = pd.unique(ids)
    aggregated = np.vstack([probabilities[ids == subject].mean(axis=0) for subject in unique])
    return np.asarray(unique), aggregated


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray, class_order: tuple[int, ...], positive_class: int | None):
    predictions = np.asarray(class_order)[np.argmax(probabilities, axis=1)]
    matrix = confusion_matrix(labels, predictions, labels=class_order)
    result = {
        "n_predictions": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": json.dumps(matrix.tolist()),
    }
    for label in class_order:
        mask = labels == label
        result[f"recall_{CLASS_NAMES[label].lower()}"] = float(np.mean(predictions[mask] == label))
    if len(class_order) == 2:
        column = class_order.index(int(positive_class))
        binary = (labels == positive_class).astype(int)
        result["roc_auc"] = float(roc_auc_score(binary, probabilities[:, column]))
        result["positive_class"] = CLASS_NAMES[int(positive_class)]
    else:
        result["roc_auc"] = float(
            roc_auc_score(labels, probabilities, labels=class_order, multi_class="ovr", average="macro")
        )
        result["positive_class"] = "macro_ovr"
    return result, predictions


def _select_c(features, labels, inner_splits, c_values, seed):
    scores = {}
    for c_value in c_values:
        fold_scores = []
        for fold, (train, validation) in enumerate(inner_splits):
            x_train, x_validation = fit_transform_train_only(features[train], features[validation])
            model = SVC(kernel="rbf", C=float(c_value), class_weight="balanced", probability=False, random_state=seed + fold)
            model.fit(x_train, labels[train])
            fold_scores.append(balanced_accuracy_score(labels[validation], model.predict(x_validation)))
        scores[float(c_value)] = float(np.mean(fold_scores))
    return max(scores, key=lambda value: (scores[value], -value)), scores


def _fit_predict(features, labels, train, test, class_order, c_value, seed):
    x_train, x_test = fit_transform_train_only(features[train], features[test])
    model = SVC(kernel="rbf", C=float(c_value), class_weight="balanced", probability=True, random_state=seed)
    model.fit(x_train, labels[train])
    return aligned_probabilities(model, x_test, class_order)


def fixed_repeated_splits(manifest: pd.DataFrame, ids: np.ndarray, allowed: tuple[int, ...], labels: np.ndarray):
    lookup = {subject: index for index, subject in enumerate(ids.astype(str))}
    allowed_ids = set(ids[np.isin(labels, allowed)].astype(str))
    for (repeat, fold), group in manifest.groupby(["repeat", "outer_fold"], sort=True):
        def pick(role, inner_fold=-1):
            rows = group[(group.role == role) & (group.inner_fold == inner_fold)]
            return np.asarray([lookup[str(subject)] for subject in rows.participant_id if str(subject) in allowed_ids], dtype=int)
        train, test = pick("outer_train"), pick("outer_test")
        inner = [(pick("inner_train", value), pick("inner_validation", value)) for value in sorted(group.loc[group.inner_fold >= 0, "inner_fold"].unique())]
        yield int(repeat), int(fold), train, test, inner


def run_alignment(ids, labels, features, manifest, c_values=(0.1, 1.0, 10.0), seed=42):
    metric_rows, prediction_rows, runtime_rows = [], [], []
    for task, class_order in TASKS.items():
        positive = POSITIVE_CLASS.get(task)
        repeated_predictions = []
        repeated_labels = []
        for split_number, (repeat, fold, train, test, inner) in enumerate(fixed_repeated_splits(manifest, ids, class_order, labels)):
            started = time.perf_counter()
            c_value, scores = _select_c(features, labels, inner, c_values, seed + split_number)
            probabilities = _fit_predict(features, labels, train, test, class_order, c_value, seed + split_number)
            metrics, predictions = compute_metrics(labels[test], probabilities, class_order, positive)
            metric_rows.append({"experiment":"C1_C2", "task":task, "protocol":"repeated_nested_subject_cv", "scope":"outer_fold", "repeat":repeat, "fold":fold, "selected_c":c_value, **metrics})
            for local, index in enumerate(test):
                row = {"experiment":"C1_C2", "task":task, "protocol":"repeated_nested_subject_cv", "repeat":repeat, "fold":fold, "participant_id":ids[index], "true_label":int(labels[index]), "predicted_label":int(predictions[local]), "selected_c":c_value}
                row.update({f"probability_{CLASS_NAMES[label].lower()}": float(probabilities[local, column]) for column, label in enumerate(class_order)})
                prediction_rows.append(row)
            repeated_predictions.append(probabilities)
            repeated_labels.append(labels[test])
            runtime_rows.append({"experiment":"C1_C2", "task":task, "protocol":"repeated_nested_subject_cv", "repeat":repeat, "fold":fold, "runtime_seconds":time.perf_counter()-started, "peak_memory_mb":np.nan})
        pooled_metrics, _ = compute_metrics(np.concatenate(repeated_labels), np.vstack(repeated_predictions), class_order, positive)
        metric_rows.append({"experiment":"C1_C2", "task":task, "protocol":"repeated_nested_subject_cv", "scope":"pooled_repeats", "repeat":-1, "fold":-1, "selected_c":np.nan, **pooled_metrics})

        task_indices = np.flatnonzero(np.isin(labels, class_order))
        loso_probabilities, loso_labels = [], []
        for fold, test_index in enumerate(task_indices):
            started = time.perf_counter()
            train = task_indices[task_indices != test_index]
            local_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + fold)
            inner = [(train[a], train[b]) for a, b in local_inner.split(np.zeros(len(train)), labels[train])]
            c_value, scores = _select_c(features, labels, inner, c_values, seed + fold)
            probabilities = _fit_predict(features, labels, train, np.asarray([test_index]), class_order, c_value, seed + fold)
            prediction = int(class_order[int(np.argmax(probabilities[0]))])
            row = {"experiment":"C1_C2", "task":task, "protocol":"loso_subject_cv", "repeat":0, "fold":fold, "participant_id":ids[test_index], "true_label":int(labels[test_index]), "predicted_label":prediction, "selected_c":c_value}
            row.update({f"probability_{CLASS_NAMES[label].lower()}": float(probabilities[0, column]) for column, label in enumerate(class_order)})
            prediction_rows.append(row)
            loso_probabilities.append(probabilities[0]); loso_labels.append(labels[test_index])
            runtime_rows.append({"experiment":"C1_C2", "task":task, "protocol":"loso_subject_cv", "repeat":0, "fold":fold, "runtime_seconds":time.perf_counter()-started, "peak_memory_mb":np.nan})
        metrics, _ = compute_metrics(np.asarray(loso_labels), np.vstack(loso_probabilities), class_order, positive)
        metric_rows.append({"experiment":"C1_C2", "task":task, "protocol":"loso_subject_cv", "scope":"protocol_aggregate", "repeat":-1, "fold":-1, "selected_c":np.nan, **metrics})
    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows), pd.DataFrame(runtime_rows)


def ftd_error_table(phase1_predictions: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    selected = phase1_predictions[
        phase1_predictions.branch.isin(["full_tangent_svm", "full_fgmdm"])
        & (phase1_predictions.true_label == 1)
    ].copy()
    rows = []
    for subject, subject_rows in selected.groupby("participant_id"):
        by_model = {name: frame for name, frame in subject_rows.groupby("branch")}
        tangent = by_model["full_tangent_svm"].sort_values(["repeat", "fold"])
        fgmdm = by_model["full_fgmdm"].sort_values(["repeat", "fold"])
        rows.append({
            "participant_id": subject,
            "tangent_predicted_ad": int((tangent.predicted_label == 0).sum()),
            "tangent_predicted_ftd": int((tangent.predicted_label == 1).sum()),
            "tangent_predicted_hc": int((tangent.predicted_label == 2).sum()),
            "tangent_mean_probability_ftd": float(tangent.probability_ftd.mean()),
            "tangent_mean_ftd_margin": float((tangent.probability_ftd - tangent[["probability_ad", "probability_hc"]].max(axis=1)).mean()),
            "fgmdm_predicted_ad": int((fgmdm.predicted_label == 0).sum()),
            "fgmdm_predicted_ftd": int((fgmdm.predicted_label == 1).sum()),
            "fgmdm_predicted_hc": int((fgmdm.predicted_label == 2).sum()),
            "fgmdm_mean_probability_ftd": float(fgmdm.probability_ftd.mean()),
            "model_prediction_agreement_fraction": float(np.mean(tangent.predicted_label.to_numpy() == fgmdm.predicted_label.to_numpy())),
        })
    quality = audit[["participant_id", "recording_duration_seconds", "n_epochs_retained", "median_epoch_rms_v", "median_epoch_ptp_v", "connectivity_split_half_spearman"]]
    return pd.DataFrame(rows).merge(quality, on="participant_id", how="left", validate="one_to_one")

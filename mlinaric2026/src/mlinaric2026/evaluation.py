from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.classification import MDM
from pyriemann.geometry.distance import distance
from pyriemann.geometry.mean import gmean
from pyriemann.tangentspace import FGDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .cache import load_feature_cache
from .connectivity import regularize_spd_batch


def subject_sample_weights(subjects: np.ndarray) -> np.ndarray:
    subjects = np.asarray(subjects).astype(str)
    unique, counts = np.unique(subjects, return_counts=True)
    count_by_subject = dict(zip(unique, counts))
    weights = np.asarray([1.0 / count_by_subject[value] for value in subjects], dtype=float)
    return weights * len(weights) / weights.sum()


def aggregate_subject_probabilities(
    y: np.ndarray, probability: np.ndarray, subjects: np.ndarray
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"subject": np.asarray(subjects).astype(str), "y_true": y.astype(int), "p_ftd": probability}
    )
    if (frame.groupby("subject")["y_true"].nunique() != 1).any():
        raise ValueError("A subject has more than one label")
    return (
        frame.groupby("subject", as_index=False)
        .agg(y_true=("y_true", "first"), p_ftd=("p_ftd", "mean"), n_epochs=("p_ftd", "size"))
        .sort_values("subject")
        .reset_index(drop=True)
    )


def binary_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    prediction = (np.asarray(probability) >= threshold).astype(int)
    negative = y_true == 0
    specificity = float(np.mean(prediction[negative] == 0)) if np.any(negative) else math.nan
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "sensitivity_ftd": float(recall_score(y_true, prediction, pos_label=1, zero_division=0)),
        "specificity_ad": specificity,
        "f1_ftd": float(f1_score(y_true, prediction, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
    }


def _positive_probability(model: MDM, matrices: np.ndarray) -> np.ndarray:
    column = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
    return np.asarray(model.predict_proba(matrices), dtype=float)[:, column]


def fgmdm_fit_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_subject: np.ndarray,
    evaluation_x: np.ndarray,
    metric: str,
    spd_floor_relative: float,
) -> np.ndarray:
    weights = subject_sample_weights(train_subject)
    # This is the same FGDA -> MDM pipeline as pyRiemann's FgMDM, with an
    # explicit stability repair after FGDA maps tangent vectors back to the
    # manifold.  Round-off in that inverse map can otherwise create a tiny
    # negative eigenvalue and make log-Euclidean MDM fail.
    fgda = FGDA(metric=metric, tsupdate=False)
    filtered_train = fgda.fit_transform(train_x, train_y, sample_weight=weights)
    filtered_train = regularize_spd_batch(filtered_train, spd_floor_relative)
    model = MDM(metric=metric, n_jobs=1)
    model.fit(filtered_train, train_y, sample_weight=weights)
    filtered_evaluation = regularize_spd_batch(
        fgda.transform(evaluation_x), spd_floor_relative
    )
    return _positive_probability(model, filtered_evaluation)


def loso_base_predictions(
    data: dict[str, np.ndarray], metric: str, spd_floor_relative: float
) -> pd.DataFrame:
    rows = []
    subjects = np.asarray(data["subject"]).astype(str)
    for held_out in np.unique(subjects):
        test = subjects == held_out
        train = ~test
        probability = fgmdm_fit_predict(
            data["X"][train],
            data["y"][train],
            subjects[train],
            data["X"][test],
            metric,
            spd_floor_relative,
        )
        rows.append(
            {
                "subject": held_out,
                "y_true": int(data["y"][test][0]),
                "p_ftd": float(np.mean(probability)),
                "n_epochs": int(test.sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)


def run_base_models(
    config: dict,
    bands: list[str] | None = None,
    metrics: list[str] | None = None,
    distances: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_bands = bands or list(config["signal"]["bands_hz"])
    selected_metrics = metrics or list(config["connectivity"]["metrics"])
    selected_distances = distances or list(config["evaluation"]["distance_metrics"])
    result_dir = Path(config["paths"]["results_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)
    spd_floor = float(config["evaluation"]["spd_floor_relative"])
    summaries, predictions = [], []
    for band in selected_bands:
        for connectivity_metric in selected_metrics:
            print(f"load {band}/{connectivity_metric}", flush=True)
            data = load_feature_cache(config, band, connectivity_metric)
            for geometry in selected_distances:
                print(f"base LOSO {band}/{connectivity_metric}/{geometry}", flush=True)
                frame = loso_base_predictions(data, geometry, spd_floor)
                frame = frame.assign(band=band, metric=connectivity_metric, distance=geometry)
                predictions.append(frame)
                summaries.append(
                    {
                        "band": band,
                        "metric": connectivity_metric,
                        "distance": geometry,
                        "n_subjects": len(frame),
                        **binary_metrics(frame.y_true.to_numpy(), frame.p_ftd.to_numpy()),
                    }
                )
                pd.concat(predictions, ignore_index=True).to_csv(
                    result_dir / "base_subject_predictions.csv", index=False
                )
                pd.DataFrame(summaries).to_csv(result_dir / "base_metrics.csv", index=False)
    return pd.DataFrame(summaries), pd.concat(predictions, ignore_index=True)


def subject_stratified_folds(
    y: np.ndarray, subjects: np.ndarray, requested: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    frame = pd.DataFrame({"subject": np.asarray(subjects).astype(str), "label": y.astype(int)})
    if (frame.groupby("subject")["label"].nunique() != 1).any():
        raise ValueError("Mixed labels within subject")
    subject_table = frame.drop_duplicates("subject").sort_values("subject")
    counts = subject_table.label.value_counts()
    folds = min(int(requested), int(counts.min()))
    if folds < 2:
        raise ValueError("At least two subjects per class are required")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(seed))
    output = []
    ids = subject_table.subject.to_numpy()
    labels = subject_table.label.to_numpy()
    all_subjects = frame.subject.to_numpy()
    for train_index, validation_index in splitter.split(ids, labels):
        train_subjects = ids[train_index]
        validation_subjects = ids[validation_index]
        if set(train_subjects) & set(validation_subjects):
            raise AssertionError("Subject leakage in inner CV")
        output.append((np.isin(all_subjects, train_subjects), np.isin(all_subjects, validation_subjects)))
    return output


def oof_base_predictions(
    matrices: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    metric: str,
    folds: int,
    seed: int,
    spd_floor_relative: float,
) -> np.ndarray:
    output = np.full(len(y), np.nan, dtype=float)
    for train, validation in subject_stratified_folds(y, subjects, folds, seed):
        output[validation] = fgmdm_fit_predict(
            matrices[train],
            y[train],
            subjects[train],
            matrices[validation],
            metric,
            spd_floor_relative,
        )
    if not np.isfinite(output).all():
        raise AssertionError("OOF base predictions are incomplete")
    return output


def class_distinctiveness(
    matrices: np.ndarray, y: np.ndarray, subjects: np.ndarray, metric: str
) -> float:
    """Train-only between-class distance divided by pooled within-class distance."""
    weights = subject_sample_weights(subjects)
    means = []
    within = []
    for label in (0, 1):
        selected = y == label
        mean = gmean(matrices[selected], metric=metric, sample_weight=weights[selected])
        means.append(mean)
        values = [distance(matrix, mean, metric=metric) for matrix in matrices[selected]]
        within.append(float(np.average(values, weights=weights[selected])))
    return float(distance(means[0], means[1], metric=metric) / max(sum(within), 1e-12))


def _logistic(config: dict, seed: int) -> LogisticRegression:
    settings = config["evaluation"]
    alpha = float(settings["logistic_alpha"])
    return LogisticRegression(
        solver="saga",
        C=1.0 / alpha,
        l1_ratio=float(settings["logistic_l1_ratio"]),
        max_iter=int(settings["logistic_max_iter"]),
        random_state=int(seed),
    )


def _meta_cv_score(
    features: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    columns: list[int],
    config: dict,
    seed: int,
) -> float:
    subject_rows = []
    folds = int(config["evaluation"]["inner_folds"])
    for fold, (train, validation) in enumerate(subject_stratified_folds(y, subjects, folds, seed)):
        model = _logistic(config, seed + fold)
        model.fit(
            features[train][:, columns],
            y[train],
            sample_weight=subject_sample_weights(subjects[train]),
        )
        probability = model.predict_proba(features[validation][:, columns])[:, 1]
        subject_rows.append(aggregate_subject_probabilities(y[validation], probability, subjects[validation]))
    combined = pd.concat(subject_rows, ignore_index=True)
    return float(roc_auc_score(combined.y_true, combined.p_ftd))


def greedy_forward_selection(
    features: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    config: dict,
    seed: int,
) -> tuple[list[int], list[dict]]:
    remaining = list(range(features.shape[1]))
    selected: list[int] = []
    history = []
    best_score = -np.inf
    tolerance = float(config["evaluation"]["selection_min_improvement"])
    while remaining:
        scores = [
            (candidate, _meta_cv_score(features, y, subjects, selected + [candidate], config, seed))
            for candidate in remaining
        ]
        candidate, score = max(scores, key=lambda item: (item[1], -item[0]))
        history.append({"step": len(selected) + 1, "candidate": candidate, "roc_auc": score})
        if selected and score <= best_score + tolerance:
            break
        selected.append(candidate)
        remaining.remove(candidate)
        best_score = score
    return selected, history


def _candidate_names(config: dict) -> list[str]:
    return [
        f"{band}__{metric}"
        for band in config["evaluation"]["stacking_bands"]
        for metric in config["evaluation"]["stacking_metrics"]
    ]


def _load_candidates(config: dict) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    matrices = {}
    reference_y = reference_subjects = reference_epochs = None
    for name in _candidate_names(config):
        band, metric = name.split("__", 1)
        data = load_feature_cache(config, band, metric)
        if reference_y is None:
            reference_y = data["y"]
            reference_subjects = data["subject"].astype(str)
            reference_epochs = data["epoch_index"]
        elif not (
            np.array_equal(reference_y, data["y"])
            and np.array_equal(reference_subjects, data["subject"].astype(str))
            and np.array_equal(reference_epochs, data["epoch_index"])
        ):
            raise ValueError(f"Cache alignment mismatch for {name}")
        matrices[name] = data["X"]
    assert reference_y is not None and reference_subjects is not None
    return matrices, reference_y, reference_subjects


def run_stacking(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    matrices, y, subjects = _load_candidates(config)
    names = list(matrices)
    geometry = config["evaluation"]["stacking_distance"]
    keep_n = max(1, math.ceil(len(names) * float(config["evaluation"]["filter_keep_fraction"])))
    threshold = float(config["evaluation"]["threshold"])
    seed = int(config["evaluation"]["random_state"])
    folds = int(config["evaluation"]["inner_folds"])
    spd_floor = float(config["evaluation"]["spd_floor_relative"])
    result_dir = Path(config["paths"]["results_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)
    prediction_rows, selection_rows = [], []
    unique_subjects = np.unique(subjects)
    for outer_index, held_out in enumerate(unique_subjects):
        print(f"stack LOSO {outer_index + 1}/{len(unique_subjects)} held_out={held_out}", flush=True)
        train = subjects != held_out
        test = ~train
        scores = {
            name: class_distinctiveness(matrices[name][train], y[train], subjects[train], geometry)
            for name in names
        }
        retained = sorted(names, key=lambda name: (-scores[name], name))[:keep_n]
        train_meta = np.column_stack(
            [
                oof_base_predictions(
                    matrices[name][train],
                    y[train],
                    subjects[train],
                    geometry,
                    folds,
                    seed + outer_index,
                    spd_floor,
                )
                for name in retained
            ]
        )
        selected_columns, history = greedy_forward_selection(
            train_meta, y[train], subjects[train], config, seed + outer_index
        )
        test_meta = []
        for name in retained:
            test_meta.append(
                fgmdm_fit_predict(
                    matrices[name][train],
                    y[train],
                    subjects[train],
                    matrices[name][test],
                    geometry,
                    spd_floor,
                )
            )
        test_meta = np.column_stack(test_meta)
        meta = _logistic(config, seed + outer_index)
        meta.fit(
            train_meta[:, selected_columns],
            y[train],
            sample_weight=subject_sample_weights(subjects[train]),
        )
        epoch_probability = meta.predict_proba(test_meta[:, selected_columns])[:, 1]
        selected_names = [retained[index] for index in selected_columns]
        prediction_rows.append(
            {
                "subject": held_out,
                "y_true": int(y[test][0]),
                "p_ftd": float(np.mean(epoch_probability)),
                "y_pred": int(np.mean(epoch_probability) >= threshold),
                "n_epochs": int(test.sum()),
                "selected_features": ";".join(selected_names),
            }
        )
        for rank, name in enumerate(sorted(names, key=lambda item: (-scores[item], item)), start=1):
            selection_rows.append(
                {
                    "held_out_subject": held_out,
                    "feature": name,
                    "distinctiveness": scores[name],
                    "filter_rank": rank,
                    "filter_retained": name in retained,
                    "wrapper_selected": name in selected_names,
                    "meta_coefficient": (
                        float(meta.coef_[0, selected_names.index(name)]) if name in selected_names else 0.0
                    ),
                    "wrapper_history_json": json.dumps(history, separators=(",", ":")),
                }
            )
        pd.DataFrame(prediction_rows).to_csv(result_dir / "stack_subject_predictions.csv", index=False)
        pd.DataFrame(selection_rows).to_csv(result_dir / "stack_feature_selection.csv", index=False)
    predictions = pd.DataFrame(prediction_rows).sort_values("subject").reset_index(drop=True)
    metrics = pd.DataFrame(
        [
            {
                "task": "AD_vs_FTD",
                "positive_class": "FTD",
                "n_subjects": len(predictions),
                **binary_metrics(predictions.y_true.to_numpy(), predictions.p_ftd.to_numpy(), threshold),
                "paper_roc_auc": float(config["paper_targets"]["ad_ftd_stacked_roc_auc"]),
            }
        ]
    )
    metrics["roc_auc_minus_paper"] = metrics.roc_auc - metrics.paper_roc_auc
    metrics.to_csv(result_dir / "stack_metrics.csv", index=False)
    return metrics, predictions


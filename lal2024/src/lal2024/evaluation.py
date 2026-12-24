from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class SubjectSplit:
    seed: int
    train_subjects: tuple[str, ...]
    test_subjects: tuple[str, ...]


def unique_subject_labels(subject: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.DataFrame({"subject": subject.astype(str), "label": y.astype(int)})
    counts = frame.groupby("subject")["label"].nunique()
    if (counts != 1).any():
        raise ValueError("A subject has more than one label")
    subjects = np.asarray(sorted(frame["subject"].unique()))
    mapping = frame.drop_duplicates("subject").set_index("subject")["label"]
    return subjects, mapping.loc[subjects].to_numpy(dtype=int)


def make_subject_split(subject: np.ndarray, y: np.ndarray, seed: int, test_size: float) -> SubjectSplit:
    subjects, labels = unique_subject_labels(subject, y)
    train, test = train_test_split(
        subjects, test_size=test_size, random_state=seed, stratify=labels, shuffle=True
    )
    if set(train) & set(test):
        raise AssertionError("Subject leakage in train/test split")
    return SubjectSplit(seed, tuple(sorted(train)), tuple(sorted(test)))


def subject_cv_splits(
    train_subjects: tuple[str, ...], subject: np.ndarray, y: np.ndarray, requested_folds: int, seed: int
) -> tuple[int, Iterator[tuple[np.ndarray, np.ndarray]]]:
    all_subjects, all_labels = unique_subject_labels(subject, y)
    label_by_subject = dict(zip(all_subjects, all_labels))
    subjects = np.asarray(train_subjects)
    labels = np.asarray([label_by_subject[s] for s in subjects])
    min_class = int(np.bincount(labels).min())
    folds = min(int(requested_folds), min_class)
    if folds < 2:
        raise ValueError("At least two subjects per class are required for CV")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return folds, splitter.split(subjects, labels)


def _model(name: str, config: dict, seed: int):
    settings = config["classifiers"][name]
    if name == "knn":
        return KNeighborsClassifier(
            n_neighbors=int(settings["n_neighbors"]),
            metric=settings["metric"],
            p=int(settings["p"]),
            weights=settings["weights"],
            leaf_size=int(settings["leaf_size"]),
        )
    if name == "rf":
        return RandomForestClassifier(random_state=seed, **settings)
    if name == "extra_trees":
        return ExtraTreesClassifier(random_state=seed, **settings)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            random_state=seed,
            objective="binary:logistic",
            eval_metric="logloss",
            **settings,
        )
    raise ValueError(f"Unknown classifier: {name}")


def make_training_pipeline(name: str, config: dict, seed: int):
    """Scaler (KNN only), then fold-local SMOTE, then classifier."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline

    steps = []
    if name == "knn":
        steps.append(("scale", StandardScaler()))
    steps.extend(
        [
            (
                "smote",
                SMOTE(
                    random_state=seed,
                    k_neighbors=int(config["evaluation"]["smote_k_neighbors"]),
                ),
            ),
            ("classifier", _model(name, config, seed)),
        ]
    )
    return Pipeline(steps)


def binary_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    prediction = (probability >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_true, prediction),
        "precision": precision_score(y_true, prediction, zero_division=0),
        "recall_sensitivity": recall_score(y_true, prediction, zero_division=0),
        "f1": f1_score(y_true, prediction, zero_division=0),
        "roc_auc": np.nan,
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, probability)
    return {key: float(value) for key, value in metrics.items()}


def aggregate_subject_probabilities(
    y: np.ndarray, probability: np.ndarray, subjects: np.ndarray
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"subject": subjects.astype(str), "y_true": y.astype(int), "p_ftd": probability}
    )
    if (frame.groupby("subject")["y_true"].nunique() != 1).any():
        raise ValueError("Mixed labels within a subject")
    return (
        frame.groupby("subject", as_index=False)
        .agg(y_true=("y_true", "first"), p_ftd=("p_ftd", "mean"), n_windows=("p_ftd", "size"))
        .sort_values("subject")
        .reset_index(drop=True)
    )


def _mask(subject: np.ndarray, selected: tuple[str, ...] | np.ndarray) -> np.ndarray:
    return np.isin(subject.astype(str), np.asarray(selected).astype(str))


def _metric_rows(
    y: np.ndarray,
    probability: np.ndarray,
    subjects: np.ndarray,
    base: dict,
) -> tuple[list[dict], pd.DataFrame]:
    subject_predictions = aggregate_subject_probabilities(y, probability, subjects)
    rows = []
    for level, truth, score in (
        ("window", y, probability),
        ("subject", subject_predictions["y_true"].to_numpy(), subject_predictions["p_ftd"].to_numpy()),
    ):
        rows.append(
            {
                **base,
                "level": level,
                "n": len(truth),
                **binary_metrics(truth, score),
            }
        )
    return rows, subject_predictions


def evaluate_configuration(
    X: np.ndarray,
    y: np.ndarray,
    subject: np.ndarray,
    feature_names: np.ndarray,
    config: dict,
    overlap: float,
    feature: str,
    classifier: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split = make_subject_split(subject, y, seed, float(config["evaluation"]["test_size"]))
    folds, fold_iterator = subject_cv_splits(
        split.train_subjects, subject, y, config["evaluation"]["requested_cv_folds"], seed
    )
    base = {
        "seed": seed,
        "overlap": overlap,
        "feature": feature,
        "classifier": classifier,
        "cv_folds": folds,
    }
    metric_rows: list[dict] = []
    fold_rows: list[dict] = []
    train_subject_array = np.asarray(split.train_subjects)
    for fold, (train_subject_idx, valid_subject_idx) in enumerate(fold_iterator):
        fold_train = tuple(train_subject_array[train_subject_idx])
        fold_valid = tuple(train_subject_array[valid_subject_idx])
        if set(fold_train) & set(fold_valid):
            raise AssertionError("Subject leakage inside CV")
        train_mask = _mask(subject, fold_train)
        valid_mask = _mask(subject, fold_valid)
        pipeline = make_training_pipeline(classifier, config, seed * 100 + fold)
        pipeline.fit(X[train_mask], y[train_mask])
        probability = pipeline.predict_proba(X[valid_mask])[:, 1]
        rows, _ = _metric_rows(
            y[valid_mask], probability, subject[valid_mask], {**base, "stage": "cv", "fold": fold}
        )
        fold_rows.extend(rows)
    fold_frame = pd.DataFrame(fold_rows)
    cv_mean = (
        fold_frame.groupby("level", as_index=False)[
            ["accuracy", "precision", "recall_sensitivity", "f1", "roc_auc"]
        ]
        .mean()
    )
    for record in cv_mean.to_dict("records"):
        metric_rows.append({**base, "stage": "cv_mean", "fold": -1, "n": np.nan, **record})

    train_mask = _mask(subject, split.train_subjects)
    test_mask = _mask(subject, split.test_subjects)
    if np.any(train_mask & test_mask):
        raise AssertionError("Subject leakage in final fit")
    final_pipeline = make_training_pipeline(classifier, config, seed)
    final_pipeline.fit(X[train_mask], y[train_mask])
    test_probability = final_pipeline.predict_proba(X[test_mask])[:, 1]
    rows, predictions = _metric_rows(
        y[test_mask], test_probability, subject[test_mask], {**base, "stage": "test", "fold": -1}
    )
    metric_rows.extend(rows)
    predictions = predictions.assign(**base, y_pred=lambda frame: (frame.p_ftd >= 0.5).astype(int))

    split_frame = pd.DataFrame(
        {
            "seed": seed,
            "subject": list(split.train_subjects) + list(split.test_subjects),
            "set": ["train"] * len(split.train_subjects) + ["test"] * len(split.test_subjects),
        }
    )
    importance = pd.DataFrame()
    estimator = final_pipeline.named_steps["classifier"]
    if hasattr(estimator, "feature_importances_"):
        importance = pd.DataFrame(
            {
                **base,
                "feature_name": feature_names.astype(str),
                "importance": estimator.feature_importances_,
            }
        )
    return pd.DataFrame(metric_rows), fold_frame, predictions, split_frame, importance


def summarize_metrics(per_seed: pd.DataFrame) -> pd.DataFrame:
    keys = ["overlap", "feature", "classifier", "stage", "level"]
    metrics = ["accuracy", "precision", "recall_sensitivity", "f1", "roc_auc"]
    summary = per_seed.groupby(keys)[metrics].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(part for part in col if part) if isinstance(col, tuple) else col for col in summary.columns]
    for metric in metrics:
        summary[f"{metric}_mean_sd"] = summary.apply(
            lambda row: f"{row[f'{metric}_mean']:.4f} ± {row[f'{metric}_std']:.4f}", axis=1
        )
    return summary


def run_experiments(config: dict) -> None:
    from .features import load_cache

    results_dir = Path(config["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    all_metrics, all_folds, all_predictions, all_splits, all_importance = [], [], [], [], []
    for overlap in (float(value) for value in config["signal"]["overlaps"]):
        for feature in config["features"]["names"]:
            cache = load_cache(config, overlap, feature)
            for classifier in config["classifiers"]["names"]:
                for seed in config["evaluation"]["seeds"]:
                    print(
                        f"run overlap={overlap:.2f} feature={feature} model={classifier} seed={seed}",
                        flush=True,
                    )
                    outputs = evaluate_configuration(
                        cache["X"], cache["y"], cache["subject"], cache["feature_names"],
                        config, overlap, feature, classifier, int(seed),
                    )
                    metrics, folds, predictions, splits, importance = outputs
                    all_metrics.append(metrics)
                    all_folds.append(folds)
                    all_predictions.append(predictions)
                    all_splits.append(splits.assign(overlap=overlap, feature=feature, classifier=classifier))
                    if not importance.empty:
                        all_importance.append(importance)
                    pd.concat(all_metrics, ignore_index=True).to_csv(
                        results_dir / "per_seed_metrics.csv", index=False
                    )
    per_seed = pd.concat(all_metrics, ignore_index=True)
    per_seed.to_csv(results_dir / "per_seed_metrics.csv", index=False)
    pd.concat(all_folds, ignore_index=True).to_csv(results_dir / "cv_fold_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(results_dir / "subject_predictions.csv", index=False)
    pd.concat(all_splits, ignore_index=True).drop_duplicates().to_csv(
        results_dir / "subject_splits.csv", index=False
    )
    if all_importance:
        pd.concat(all_importance, ignore_index=True).to_csv(
            results_dir / "feature_importance.csv", index=False
        )
    summarize_metrics(per_seed).to_csv(results_dir / "summary_mean_sd.csv", index=False)


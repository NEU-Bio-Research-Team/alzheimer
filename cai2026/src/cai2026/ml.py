from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import flatten_feature_groups, load_feature_cache
from .config import analysis_hash, protocol_hash


def _classifier(name: str, config: dict, seed: int):
    settings = config["machine_learning"]
    if name == "gnb":
        return GaussianNB(**settings["gnb"])
    if name == "svm_rbf":
        return SVC(kernel="rbf", random_state=seed, **settings["svm_rbf"])
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise RuntimeError("Install project dependencies to run XGBoost") from exc
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            **settings["xgboost"],
        )
    raise ValueError(f"Unknown classifier {name}")


def _candidate_mask(features: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    _, pvalues = f_classif(features, labels)
    mask = np.isfinite(pvalues) & (pvalues < threshold)
    return mask if mask.any() else np.ones(features.shape[1], dtype=bool)


def _lasso_transform(
    train: np.ndarray, test: np.ndarray, labels: np.ndarray, config: dict, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    model = LogisticRegression(
        solver=str(config["machine_learning"]["lasso_solver"]),
        penalty=str(config["machine_learning"]["lasso_penalty"]),
        C=float(config["machine_learning"]["lasso_c"]),
        max_iter=int(config["machine_learning"]["lasso_max_iter"]),
        random_state=seed,
    )
    model.fit(train, labels)
    mask = np.abs(model.coef_[0]) > 1e-12
    if not mask.any():
        mask[np.argmax(np.abs(model.coef_[0]))] = True
    return train[:, mask], test[:, mask], mask, {"explained_variance": np.nan}


def _pca_transform(
    train: np.ndarray, test: np.ndarray, config: dict, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    pca = PCA(n_components=float(config["machine_learning"]["pca_variance"]), random_state=seed)
    transformed_train = pca.fit_transform(train)
    transformed_test = pca.transform(test)
    return (
        transformed_train,
        transformed_test,
        np.ones(train.shape[1], dtype=bool),
        {
            "explained_variance": float(pca.explained_variance_ratio_.sum()),
            "pca_components": int(pca.n_components_),
        },
    )


def _paper_target(config: dict, strategy: str, group: str, classifier: str) -> dict:
    return config["paper_targets"].get(strategy, {}).get(group, {}).get(classifier, {})


def loocv_manifest(ids: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    rows = []
    for fold, test_index in enumerate(range(len(ids))):
        for index, subject in enumerate(ids):
            rows.append(
                {
                    "fold": fold,
                    "participant_id": subject,
                    "label": int(labels[index]),
                    "role": "test" if index == test_index else "train",
                }
            )
    frame = pd.DataFrame(rows)
    for fold, group in frame.groupby("fold"):
        train = set(group.loc[group.role == "train", "participant_id"])
        test = set(group.loc[group.role == "test", "participant_id"])
        if train & test or len(test) != 1:
            raise AssertionError(f"Subject leakage in fold {fold}")
    return frame


def run_ml(config: dict, protocol: str = "audited") -> tuple[pd.DataFrame, pd.DataFrame]:
    if protocol not in {"audited", "paper_style"}:
        raise ValueError("protocol must be audited or paper_style")
    from imblearn.over_sampling import SMOTE

    cache = load_feature_cache(config)
    all_matrices, all_names = flatten_feature_groups(cache)
    all_labels = cache["labels"].astype(int)
    all_ids = cache["participant_ids"].astype(str)
    task = np.isin(all_labels, [0, 1])
    labels, ids = all_labels[task], all_ids[task]
    if len(ids) != 59 or np.bincount(labels).tolist() != [36, 23]:
        raise ValueError("AD/FTD task must contain 36/23 subjects")
    settings = config["machine_learning"]
    seed = int(settings["random_state"])
    feature_protocol = protocol_hash(config)
    full_analysis = analysis_hash(config)
    result_dir = Path(config["paths"]["results_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)
    manifest = loocv_manifest(ids, labels)
    manifest.to_csv(result_dir / "loocv_subject_manifest.csv", index=False)
    prediction_rows, fold_rows, selection_rows, metric_rows = [], [], [], []
    for feature_group in settings["feature_groups"]:
        full_matrix = all_matrices[feature_group]
        names = np.asarray(all_names[feature_group])
        global_mask = np.ones(full_matrix.shape[1], dtype=bool)
        if protocol == "paper_style":
            global_mask = _candidate_mask(
                full_matrix,
                all_labels,
                float(settings["paper_style_global_prefilter_p"]),
            )
        matrix = full_matrix[task][:, global_mask]
        candidate_names = names[global_mask]
        for strategy in settings["strategies"]:
            for classifier_name in settings["classifiers"]:
                key = f"{protocol}/{feature_group}/{strategy}/{classifier_name}"
                print(key, flush=True)
                combo_predictions = []
                for fold, test_index in enumerate(range(len(ids))):
                    train_index = np.delete(np.arange(len(ids)), test_index)
                    if ids[test_index] in set(ids[train_index]):
                        raise AssertionError("Test subject entered training set")
                    scaler = StandardScaler()
                    train_scaled = scaler.fit_transform(matrix[train_index])
                    test_scaled = scaler.transform(matrix[[test_index]])
                    smote = SMOTE(
                        random_state=seed + fold,
                        k_neighbors=int(settings["smote_k_neighbors"]),
                    )
                    train_balanced, labels_balanced = smote.fit_resample(
                        train_scaled, labels[train_index]
                    )
                    local_candidate = np.ones(train_balanced.shape[1], dtype=bool)
                    if protocol == "audited":
                        local_candidate = _candidate_mask(
                            train_balanced,
                            labels_balanced,
                            float(settings["paper_style_global_prefilter_p"]),
                        )
                    train_candidate = train_balanced[:, local_candidate]
                    test_candidate = test_scaled[:, local_candidate]
                    local_names = candidate_names[local_candidate]
                    if strategy == "lasso":
                        train_final, test_final, selected, details = _lasso_transform(
                            train_candidate,
                            test_candidate,
                            labels_balanced,
                            config,
                            seed + fold,
                        )
                    else:
                        train_final, test_final, selected, details = _pca_transform(
                            train_candidate, test_candidate, config, seed + fold
                        )
                    model = _classifier(classifier_name, config, seed + fold)
                    model.fit(train_final, labels_balanced)
                    column = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
                    probability = float(model.predict_proba(test_final)[0, column])
                    prediction = int(probability >= 0.5)
                    row = {
                        "protocol": protocol,
                        "feature_group": feature_group,
                        "strategy": strategy,
                        "classifier": classifier_name,
                        "fold": fold,
                        "participant_id": ids[test_index],
                        "protocol_sha256": feature_protocol,
                        "analysis_sha256": full_analysis,
                        "y_true": int(labels[test_index]),
                        "p_ftd": probability,
                        "y_pred": prediction,
                    }
                    prediction_rows.append(row)
                    combo_predictions.append(row)
                    fold_rows.append(
                        {
                            **{k: row[k] for k in ("protocol", "feature_group", "strategy", "classifier", "fold", "participant_id", "protocol_sha256", "analysis_sha256")},
                            "n_train_subjects": len(train_index),
                            "n_train_ad_before_smote": int(np.sum(labels[train_index] == 0)),
                            "n_train_ftd_before_smote": int(np.sum(labels[train_index] == 1)),
                            "n_train_ad_after_smote": int(np.sum(labels_balanced == 0)),
                            "n_train_ftd_after_smote": int(np.sum(labels_balanced == 1)),
                            "n_input_features": matrix.shape[1],
                            "n_candidate_features": int(local_candidate.sum()),
                            "n_final_features": int(train_final.shape[1]),
                            **details,
                        }
                    )
                    if strategy == "lasso":
                        for feature in local_names[selected]:
                            selection_rows.append({**{k: row[k] for k in ("protocol", "feature_group", "strategy", "classifier", "fold")}, "feature": feature})
                combo = pd.DataFrame(combo_predictions)
                truth, probability = combo.y_true.to_numpy(), combo.p_ftd.to_numpy()
                predicted = (probability >= 0.5).astype(int)
                target = _paper_target(config, strategy, feature_group, classifier_name)
                metric_rows.append(
                    {
                        "protocol": protocol,
                        "feature_group": feature_group,
                        "strategy": strategy,
                        "classifier": classifier_name,
                        "analysis_sha256": full_analysis,
                        "n_subjects": len(combo),
                        "positive_class": "FTD",
                        "accuracy": accuracy_score(truth, predicted),
                        "roc_auc": roc_auc_score(truth, probability),
                        "f1_ftd": f1_score(truth, predicted, zero_division=0),
                        "confusion_matrix": json.dumps(confusion_matrix(truth, predicted, labels=[0, 1]).tolist()),
                        "paper_accuracy": target.get("accuracy", np.nan),
                        "paper_roc_auc": target.get("roc_auc", np.nan),
                    }
                )
                pd.DataFrame(prediction_rows).to_csv(result_dir / f"{protocol}_oof_predictions.csv", index=False)
                pd.DataFrame(fold_rows).to_csv(result_dir / f"{protocol}_fold_metrics.csv", index=False)
                pd.DataFrame(selection_rows).to_csv(result_dir / f"{protocol}_selected_features.csv", index=False)
                pd.DataFrame(metric_rows).to_csv(result_dir / f"{protocol}_summary_metrics.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics["accuracy_minus_paper"] = metrics.accuracy - metrics.paper_accuracy
    metrics["roc_auc_minus_paper"] = metrics.roc_auc - metrics.paper_roc_auc
    metrics.to_csv(result_dir / f"{protocol}_summary_metrics.csv", index=False)
    return metrics, pd.DataFrame(prediction_rows)


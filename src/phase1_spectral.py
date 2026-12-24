"""Regional spectral variants and leakage-safe nested evaluation for P1.2."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal
from scipy.integrate import trapezoid
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from src.biology_guided import _band_masks


REGIONS = ("frontal", "central", "temporal", "parietal", "occipital")
BANDS = ("delta", "theta", "alpha", "beta")
CLASS_NAMES = {0: "AD", 1: "FTD", 2: "HC"}


@dataclass
class SpectralVariants:
    e0: dict[str, np.ndarray]
    e1: dict[str, np.ndarray]
    e0_names: dict[str, tuple[str, ...]]
    e1_names: dict[str, tuple[str, ...]]
    diagnostics: dict[str, Any]


def extract_spectral_variants(
    epochs: np.ndarray,
    sfreq: float,
    config: dict[str, Any],
    region_indices: dict[str, np.ndarray],
) -> SpectralVariants:
    """Extract subject-level absolute, relative and log-relative features."""
    nperseg = min(int(round(4 * sfreq)), epochs.shape[-1])
    frequencies, density = signal.welch(
        epochs,
        fs=sfreq,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        axis=-1,
        detrend="constant",
        scaling="density",
    )
    mean_density = density.mean(axis=0)
    total_low, total_high = map(float, config["relative_power_total_band_hz"])
    total_mask = (frequencies >= total_low) & (frequencies <= total_high)
    band_masks = _band_masks(frequencies, config["bands_hz"])

    absolute = np.empty((len(REGIONS), len(BANDS)), dtype=float)
    relative = np.empty_like(absolute)
    for region_index, region in enumerate(REGIONS):
        spectrum = mean_density[region_indices[region]].mean(axis=0)
        total = float(trapezoid(spectrum[total_mask], frequencies[total_mask]))
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f"Invalid total power for {region}")
        for band_index, band in enumerate(BANDS):
            mask = band_masks[band]
            power = float(trapezoid(spectrum[mask], frequencies[mask]))
            absolute[region_index, band_index] = power
            relative[region_index, band_index] = power / total
    tiny = np.finfo(float).tiny
    matrices = {
        "absolute": absolute,
        "relative": relative,
        "log_relative": np.log(np.maximum(relative, tiny)),
    }

    posterior_indices = np.concatenate(
        [region_indices["parietal"], region_indices["occipital"]]
    )
    posterior_density = mean_density[posterior_indices].mean(axis=0)
    peak_low, peak_high = map(float, config["alpha_peak_search_hz"])
    peak_mask = (frequencies >= peak_low) & (frequencies <= peak_high)
    peak_frequencies = frequencies[peak_mask]
    peak_spectrum = posterior_density[peak_mask]
    peak_index = int(np.argmax(peak_spectrum))
    prominence = float(
        peak_spectrum[peak_index] / max(float(np.median(peak_spectrum)), tiny)
    )
    measurable = bool(
        np.isfinite(prominence)
        and prominence >= float(config["alpha_peak_min_prominence_ratio"])
    )
    paf = np.asarray(
        [
            float(peak_frequencies[peak_index]) if measurable else float("nan"),
            float(measurable),
            prominence,
        ]
    )

    e0: dict[str, np.ndarray] = {}
    e1: dict[str, np.ndarray] = {}
    e0_names: dict[str, tuple[str, ...]] = {}
    e1_names: dict[str, tuple[str, ...]] = {}
    for representation, matrix in matrices.items():
        base_names = tuple(
            f"{representation}_power_{region}_{band}"
            for region in REGIONS
            for band in BANDS
        )
        theta = matrix[:, BANDS.index("theta")]
        alpha = matrix[:, BANDS.index("alpha")]
        if representation == "log_relative":
            theta_alpha = theta - alpha
        else:
            theta_alpha = theta / np.maximum(alpha, tiny)
        theta_alpha_names = tuple(
            f"{representation}_theta_alpha_{region}" for region in REGIONS
        )
        posterior = (
            matrix[REGIONS.index("parietal")] + matrix[REGIONS.index("occipital")]
        ) / 2.0
        frontal = matrix[REGIONS.index("frontal")]
        frontal_posterior = frontal - posterior
        contrast_names = tuple(
            f"{representation}_frontal_minus_posterior_{band}" for band in BANDS
        )
        paf_names = (
            "posterior_alpha_peak_hz",
            "posterior_alpha_peak_measurable",
            "posterior_alpha_peak_prominence_ratio",
        )
        e0[representation] = matrix.reshape(-1)
        e1[representation] = np.concatenate(
            [matrix.reshape(-1), theta_alpha, frontal_posterior, paf]
        )
        e0_names[representation] = base_names
        e1_names[representation] = (
            base_names + theta_alpha_names + contrast_names + paf_names
        )
    return SpectralVariants(
        e0=e0,
        e1=e1,
        e0_names=e0_names,
        e1_names=e1_names,
        diagnostics={
            "posterior_alpha_peak_hz": float(peak_frequencies[peak_index]),
            "posterior_alpha_peak_measurable": measurable,
            "posterior_alpha_peak_prominence_ratio": prominence,
        },
    )


def _model(name: str, c_value: float, seed: int):
    if name == "logistic_regression":
        return LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=5000,
            solver="lbfgs",
            random_state=seed,
        )
    if name == "linear_svm":
        return LinearSVC(
            C=c_value,
            class_weight="balanced",
            dual="auto",
            max_iter=20000,
            random_state=seed,
        )
    if name == "rbf_svm":
        return SVC(
            C=c_value,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


def _transform(
    x_train: np.ndarray, x_evaluation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    imputer = SimpleImputer(strategy="mean", keep_empty_features=True)
    train_imputed = imputer.fit_transform(x_train)
    evaluation_imputed = imputer.transform(x_evaluation)
    scaler = StandardScaler()
    return scaler.fit_transform(train_imputed), scaler.transform(evaluation_imputed)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    recalls = np.diag(matrix) / np.maximum(matrix.sum(axis=1), 1)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_ad": float(recalls[0]),
        "recall_ftd": float(recalls[1]),
        "recall_hc": float(recalls[2]),
        "confusion_matrix": json.dumps(matrix.tolist()),
    }


def nested_spectral_benchmark(
    participant_ids: np.ndarray,
    labels: np.ndarray,
    feature_sets: dict[tuple[str, str], np.ndarray],
    evaluation: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    participant_ids = np.asarray(participant_ids).astype(str)
    labels = np.asarray(labels).astype(int)
    outer_splits = int(evaluation["outer_splits"])
    outer = RepeatedStratifiedKFold(
        n_splits=outer_splits,
        n_repeats=int(evaluation["outer_repeats"]),
        random_state=int(evaluation["split_seed"]),
    )
    metric_rows = []
    prediction_rows = []
    for split_number, (train_indices, test_indices) in enumerate(
        outer.split(np.zeros(len(labels)), labels)
    ):
        repeat = split_number // outer_splits
        fold = split_number % outer_splits
        seed = int(evaluation["split_seed"]) + split_number
        inner = StratifiedKFold(
            n_splits=int(evaluation["inner_splits"]), shuffle=True, random_state=seed
        )
        inner_splits = list(
            inner.split(np.zeros(len(train_indices)), labels[train_indices])
        )
        for (representation, experiment), features in feature_sets.items():
            for model_name, model_config in evaluation["models"].items():
                c_scores = {}
                for c_value in map(float, model_config["c_values"]):
                    oof = np.empty(len(train_indices), dtype=int)
                    for inner_train_local, inner_valid_local in inner_splits:
                        inner_train = train_indices[inner_train_local]
                        inner_valid = train_indices[inner_valid_local]
                        x_train, x_valid = _transform(
                            features[inner_train], features[inner_valid]
                        )
                        estimator = _model(model_name, c_value, seed)
                        estimator.fit(x_train, labels[inner_train])
                        oof[inner_valid_local] = estimator.predict(x_valid)
                    c_scores[c_value] = float(
                        balanced_accuracy_score(labels[train_indices], oof)
                    )
                selected_c = max(c_scores, key=lambda value: (c_scores[value], -value))
                x_train, x_test = _transform(
                    features[train_indices], features[test_indices]
                )
                estimator = _model(model_name, selected_c, seed + 100)
                estimator.fit(x_train, labels[train_indices])
                predicted = estimator.predict(x_test)
                common = {
                    "representation": representation,
                    "experiment": experiment,
                    "model": model_name,
                    "repeat": repeat,
                    "fold": fold,
                    "selected_c": selected_c,
                    "inner_balanced_accuracy_by_c": json.dumps(c_scores, sort_keys=True),
                    "feature_dimension": int(features.shape[1]),
                    "n_train_subjects": int(len(train_indices)),
                    "n_test_subjects": int(len(test_indices)),
                }
                metric_rows.append(
                    {**common, **_metrics(labels[test_indices], predicted)}
                )
                for index, subject_index in enumerate(test_indices):
                    prediction_rows.append(
                        {
                            **common,
                            "participant_id": participant_ids[subject_index],
                            "true_label": int(labels[subject_index]),
                            "predicted_label": int(predicted[index]),
                        }
                    )
    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def paired_e1_e0(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["representation", "model", "repeat", "fold"]
    e0 = metrics.loc[metrics["experiment"] == "E0"].set_index(keys)
    e1 = metrics.loc[metrics["experiment"] == "E1"].set_index(keys)
    paired = e1.join(e0, lsuffix="_e1", rsuffix="_e0", validate="one_to_one")
    rows = []
    rng = np.random.default_rng(42)
    for (representation, model), group in paired.groupby(level=[0, 1]):
        for metric in ("balanced_accuracy", "macro_f1", "recall_ftd"):
            delta = (group[f"{metric}_e1"] - group[f"{metric}_e0"]).to_numpy()
            bootstrap = np.asarray(
                [rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(5000)]
            )
            rows.append(
                {
                    "representation": representation,
                    "model": model,
                    "metric": metric,
                    "paired_delta_e1_minus_e0_mean": float(delta.mean()),
                    "paired_delta_sd": float(delta.std(ddof=1)),
                    "bootstrap_ci_lower": float(np.quantile(bootstrap, 0.025)),
                    "bootstrap_ci_upper": float(np.quantile(bootstrap, 0.975)),
                    "n_paired_outer_folds": int(len(delta)),
                }
            )
    return pd.DataFrame(rows)

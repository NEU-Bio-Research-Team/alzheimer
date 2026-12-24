from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

from .features import flatten_feature_groups, load_feature_cache
from .ml import _candidate_mask, _classifier, _lasso_transform, _pca_transform


def run_shap(
    config: dict,
    feature_group: str = "combined",
    strategy: str = "lasso",
    classifier_name: str = "gnb",
) -> tuple[Path, Path]:
    """Exploratory full-data SHAP; never used for performance estimation."""
    import shap

    cache = load_feature_cache(config)
    matrices, names = flatten_feature_groups(cache)
    labels = cache["labels"].astype(int)
    task = np.isin(labels, [0, 1])
    x, y = matrices[feature_group][task], labels[task]
    feature_names = np.asarray(names[feature_group])
    settings = config["machine_learning"]
    seed = int(settings["random_state"])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x)
    balanced, balanced_y = SMOTE(
        random_state=seed, k_neighbors=int(settings["smote_k_neighbors"])
    ).fit_resample(scaled, y)
    candidate = _candidate_mask(
        balanced, balanced_y, float(settings["paper_style_global_prefilter_p"])
    )
    balanced, scaled = balanced[:, candidate], scaled[:, candidate]
    feature_names = feature_names[candidate]
    if strategy == "lasso":
        train, evaluation, selected, _ = _lasso_transform(
            balanced, scaled, balanced_y, config, seed
        )
        feature_names = feature_names[selected]
    elif strategy == "pca":
        train, evaluation, _, details = _pca_transform(balanced, scaled, config, seed)
        feature_names = np.asarray([f"PC{index + 1}" for index in range(details["pca_components"])])
    else:
        raise ValueError("strategy must be lasso or pca")
    model = _classifier(classifier_name, config, seed)
    model.fit(train, balanced_y)
    background = shap.sample(train, min(20, len(train)), random_state=seed)
    explainer = shap.PermutationExplainer(model.predict_proba, background, feature_names=feature_names)
    explanation = explainer(evaluation, max_evals=max(2 * evaluation.shape[1] + 1, 11))
    values = explanation.values[:, :, 1] if explanation.values.ndim == 3 else explanation.values
    importance = pd.DataFrame(
        {"feature": feature_names, "mean_absolute_shap_ftd": np.mean(np.abs(values), axis=0)}
    ).sort_values("mean_absolute_shap_ftd", ascending=False)
    result_dir = Path(config["paths"]["results_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exploratory_full_data_shap_{feature_group}_{strategy}_{classifier_name}"
    csv_path = result_dir / f"{stem}.csv"
    importance.to_csv(csv_path, index=False)
    shap_explanation = shap.Explanation(values=values, data=evaluation, feature_names=feature_names)
    shap.plots.beeswarm(shap_explanation, max_display=20, show=False)
    plt.title("Exploratory full-data SHAP (not cross-validated performance)")
    plt.tight_layout()
    figure_path = result_dir / f"{stem}.png"
    plt.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close()
    return csv_path, figure_path


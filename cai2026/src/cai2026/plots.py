from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from .features import load_feature_cache


def plot_ml_results(config: dict, protocol: str) -> list[Path]:
    result_dir = Path(config["paths"]["results_dir"])
    predictions = pd.read_csv(result_dir / f"{protocol}_oof_predictions.csv")
    selections_path = result_dir / f"{protocol}_selected_features.csv"
    outputs = []
    selected = predictions[(predictions.strategy == "lasso") & (predictions.classifier == "gnb")]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for group, frame in selected.groupby("feature_group"):
        RocCurveDisplay.from_predictions(frame.y_true, frame.p_ftd, name=group, ax=axes[0])
    axes[0].set_title(f"{protocol}: subject-level LOOCV ROC")
    graph = selected[selected.feature_group == "graph"]
    matrix = np.asarray(json.loads(
        pd.read_csv(result_dir / f"{protocol}_summary_metrics.csv").query(
            "feature_group == 'graph' and strategy == 'lasso' and classifier == 'gnb'"
        ).iloc[0].confusion_matrix
    ))
    ConfusionMatrixDisplay(matrix, display_labels=["AD", "FTD"]).plot(ax=axes[1], colorbar=False)
    axes[1].set_title("Graph + LASSO + GNB")
    figure.tight_layout()
    output = result_dir / f"{protocol}_roc_confusion.png"
    figure.savefig(output, dpi=180)
    plt.close(figure)
    outputs.append(output)
    if selections_path.is_file() and not pd.read_csv(selections_path).empty:
        selections = pd.read_csv(selections_path)
        counts = selections.feature.value_counts().head(20).sort_values()
        figure, axis = plt.subplots(figsize=(9, 6))
        counts.plot.barh(ax=axis)
        axis.set_xlabel("LOOCV folds selected")
        axis.set_title(f"{protocol}: most frequently selected LASSO features")
        figure.tight_layout()
        output = result_dir / f"{protocol}_selection_frequency.png"
        figure.savefig(output, dpi=180)
        plt.close(figure)
        outputs.append(output)
    folds_path = result_dir / f"{protocol}_fold_metrics.csv"
    if folds_path.is_file():
        folds = pd.read_csv(folds_path)
        pca = folds[(folds.strategy == "pca") & (folds.classifier == "gnb")]
        if not pca.empty:
            groups = list(config["machine_learning"]["feature_groups"])
            values = [pca.loc[pca.feature_group == group, "n_final_features"] for group in groups]
            figure, axis = plt.subplots(figsize=(8, 4.8))
            # Matplotlib 3.8 uses ``labels``; ``tick_labels`` was added later.
            axis.boxplot(values, labels=groups, showmeans=True)
            axis.set_ylabel("PCA components retained (95% variance)")
            axis.set_title(f"{protocol}: train-fold PCA dimensionality")
            figure.tight_layout()
            output = result_dir / f"{protocol}_pca_components.png"
            figure.savefig(output, dpi=180)
            plt.close(figure)
            outputs.append(output)
    return outputs


def plot_feature_topographies(config: dict) -> list[Path]:
    """Plot locally derived subject-group means; no paper image is reused."""
    import mne

    cache = load_feature_cache(config)
    labels = cache["labels"].astype(int)
    channels = cache["channels"].astype(str).tolist()
    bands = cache["bands"].astype(str).tolist()
    info = mne.create_info(channels, float(config["signal"]["sampling_rate_hz"]), ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"))
    families = {
        "spectral": cache["spectral"],
        "permutation_entropy": cache["permutation_entropy"],
        "clustering": cache["clustering"],
        "efficiency": cache["efficiency"],
    }
    names = {0: "AD", 1: "FTD", 2: "HC"}
    result_dir = Path(config["paths"]["results_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for family, tensor in families.items():
        figure, axes = plt.subplots(3, len(bands), figsize=(15, 8))
        for band_index, band in enumerate(bands):
            means = [tensor[labels == label, band_index].mean(axis=0) for label in range(3)]
            low = min(float(value.min()) for value in means)
            high = max(float(value.max()) for value in means)
            if np.isclose(low, high):
                high = low + np.finfo(float).eps
            for label, values in enumerate(means):
                mne.viz.plot_topomap(
                    values,
                    info,
                    axes=axes[label, band_index],
                    show=False,
                    sensors=True,
                    vlim=(low, high),
                    cmap="viridis",
                )
                if label == 0:
                    axes[label, band_index].set_title(band)
                if band_index == 0:
                    axes[label, band_index].set_ylabel(names[label])
        figure.suptitle(f"Local group means: {family}")
        figure.tight_layout()
        output = result_dir / f"group_topographies_{family}.png"
        figure.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(figure)
        outputs.append(output)
    return outputs


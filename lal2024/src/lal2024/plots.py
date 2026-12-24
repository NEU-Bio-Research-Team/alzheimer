from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd


LEGACY_TO_MODERN = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def _channel_from_feature(name: str) -> str:
    return name.rsplit("__", maxsplit=1)[-1]


def plot_channel_importance(config: dict) -> None:
    """Plot one best-tree channel-importance map per overlap and feature family."""
    results_dir = Path(config["paths"]["results_dir"])
    metrics = pd.read_csv(results_dir / "per_seed_metrics.csv")
    importance = pd.read_csv(results_dir / "feature_importance.csv")
    output_dir = results_dir / "topomaps"
    output_dir.mkdir(parents=True, exist_ok=True)
    channels = list(config["signal"]["channels"])
    modern = [LEGACY_TO_MODERN.get(channel, channel) for channel in channels]
    info = mne.create_info(modern, config["signal"]["sampling_rate_hz"], ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"))

    test = metrics[(metrics.stage == "test") & (metrics.level == "subject")]
    tree_models = ["rf", "extra_trees", "xgboost"]
    for overlap in config["signal"]["overlaps"]:
        for feature in config["features"]["names"]:
            candidates = test[
                (np.isclose(test.overlap, overlap))
                & (test.feature == feature)
                & (test.classifier.isin(tree_models))
            ]
            if candidates.empty:
                continue
            best = candidates.groupby("classifier").accuracy.mean().idxmax()
            selected = importance[
                (np.isclose(importance.overlap, overlap))
                & (importance.feature == feature)
                & (importance.classifier == best)
            ].copy()
            selected["channel"] = selected.feature_name.map(_channel_from_feature)
            values = selected.groupby("channel").importance.mean().reindex(channels).to_numpy()
            fig, axis = plt.subplots(figsize=(5.2, 4.5))
            image, _ = mne.viz.plot_topomap(values, info, axes=axis, show=False, contours=6)
            axis.set_title(f"{feature} | {best} | overlap {int(overlap * 100)}%")
            fig.colorbar(image, ax=axis, shrink=0.75, label="mean feature importance")
            fig.tight_layout()
            fig.savefig(
                output_dir / f"{feature}_{best}_overlap-{int(overlap * 100):02d}.png", dpi=180
            )
            plt.close(fig)


from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from scipy.stats import f as f_distribution
from scipy.stats import f_oneway, t as t_distribution, ttest_ind

from .features import load_feature_cache


GROUP_NAMES = {0: "AD", 1: "FTD", 2: "HC"}


def mixed_anova(values: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Balanced-within, unbalanced-between mixed ANOVA from sums of squares."""
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_subjects, n_electrodes = values.shape
    groups = np.unique(labels)
    grand = values.mean()
    subject_mean = values.mean(axis=1)
    electrode_mean = values.mean(axis=0)
    group_mean = {group: values[labels == group].mean() for group in groups}
    ge_mean = {group: values[labels == group].mean(axis=0) for group in groups}
    ss_group = n_electrodes * sum(
        np.sum(labels == group) * (group_mean[group] - grand) ** 2 for group in groups
    )
    ss_subject = n_electrodes * sum(
        (subject_mean[index] - group_mean[label]) ** 2 for index, label in enumerate(labels)
    )
    ss_electrode = n_subjects * np.sum((electrode_mean - grand) ** 2)
    ss_interaction = sum(
        np.sum(labels == group)
        * np.sum((ge_mean[group] - group_mean[group] - electrode_mean + grand) ** 2)
        for group in groups
    )
    residual = np.empty_like(values)
    for index, label in enumerate(labels):
        residual[index] = values[index] - subject_mean[index] - ge_mean[label] + group_mean[label]
    ss_error = float(np.sum(residual**2))
    df_group = len(groups) - 1
    df_subject = n_subjects - len(groups)
    df_electrode = n_electrodes - 1
    df_interaction = df_group * df_electrode
    df_error = df_subject * df_electrode

    def statistic(ss_effect, df_effect, ss_denominator, df_denominator):
        value = (ss_effect / df_effect) / (ss_denominator / df_denominator)
        return float(value), float(f_distribution.sf(value, df_effect, df_denominator))

    group_f, group_p = statistic(ss_group, df_group, ss_subject, df_subject)
    electrode_f, electrode_p = statistic(ss_electrode, df_electrode, ss_error, df_error)
    interaction_f, interaction_p = statistic(ss_interaction, df_interaction, ss_error, df_error)
    return {
        "f_group": group_f,
        "p_group": group_p,
        "df_group_num": df_group,
        "df_group_den": df_subject,
        "f_electrode": electrode_f,
        "p_electrode": electrode_p,
        "df_electrode_num": df_electrode,
        "df_electrode_den": df_error,
        "f_interaction": interaction_f,
        "p_interaction": interaction_p,
        "df_interaction_num": df_interaction,
        "df_interaction_den": df_error,
    }


def electrode_adjacency(channels: np.ndarray) -> np.ndarray:
    import mne

    montage = mne.channels.make_standard_montage("standard_1020")
    positions = montage.get_positions()["ch_pos"]
    points = np.asarray([positions[str(channel)] for channel in channels])[:, :2]
    triangulation = Delaunay(points)
    adjacency = np.zeros((len(channels), len(channels)), dtype=bool)
    for triangle in triangulation.simplices:
        for first, second in combinations(triangle, 2):
            adjacency[first, second] = adjacency[second, first] = True
    return adjacency


def _welch_t(values: np.ndarray, labels: np.ndarray, first: int, second: int) -> tuple[np.ndarray, np.ndarray]:
    a, b = values[labels == first], values[labels == second]
    mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
    var_a, var_b = a.var(axis=0, ddof=1), b.var(axis=0, ddof=1)
    se2 = var_a / len(a) + var_b / len(b)
    statistic = np.divide(mean_a - mean_b, np.sqrt(se2), out=np.zeros_like(mean_a), where=se2 > 0)
    numerator = se2**2
    denominator = (var_a / len(a)) ** 2 / (len(a) - 1) + (var_b / len(b)) ** 2 / (len(b) - 1)
    df = np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator > 0)
    pvalue = 2 * t_distribution.sf(np.abs(statistic), df)
    return statistic, pvalue


def _clusters(statistic: np.ndarray, pvalue: np.ndarray, adjacency: np.ndarray, threshold: float, minimum: int):
    visited = np.zeros(len(statistic), dtype=bool)
    output = []
    active = pvalue < threshold
    for start in np.flatnonzero(active):
        if visited[start]:
            continue
        sign = np.sign(statistic[start])
        stack, members = [int(start)], []
        visited[start] = True
        while stack:
            node = stack.pop()
            members.append(node)
            neighbours = np.flatnonzero(adjacency[node] & active & ~visited)
            for neighbour in neighbours:
                if np.sign(statistic[neighbour]) == sign:
                    visited[neighbour] = True
                    stack.append(int(neighbour))
        if len(members) >= minimum:
            output.append((members, float(np.sum(statistic[members]))))
    return output


def cluster_permutation(
    values: np.ndarray,
    labels: np.ndarray,
    first: int,
    second: int,
    adjacency: np.ndarray,
    permutations: int,
    seed: int,
    forming_p: float = 0.05,
    minimum: int = 2,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    selected = np.isin(labels, [first, second])
    data, binary = values[selected], labels[selected]
    statistic, pvalue = _welch_t(data, binary, first, second)
    observed = _clusters(statistic, pvalue, adjacency, forming_p, minimum)
    rng = np.random.default_rng(seed)
    null = np.zeros(permutations, dtype=float)
    for index in range(permutations):
        shuffled = rng.permutation(binary)
        perm_t, perm_p = _welch_t(data, shuffled, first, second)
        clusters = _clusters(perm_t, perm_p, adjacency, forming_p, minimum)
        null[index] = max((abs(score) for _, score in clusters), default=0.0)
    rows = []
    for cluster_index, (members, score) in enumerate(observed):
        corrected = (1 + np.sum(null >= abs(score))) / (permutations + 1)
        rows.append(
            {
                "cluster": cluster_index,
                "cluster_statistic": score,
                "p_cluster": float(corrected),
                "electrode_indices": members,
            }
        )
    return rows, statistic, pvalue


def run_statistics(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cache = load_feature_cache(config)
    labels = cache["labels"].astype(int)
    subjects = cache["participant_ids"].astype(str)
    channels = cache["channels"].astype(str)
    bands = cache["bands"].astype(str)
    adjacency = electrode_adjacency(channels)
    families = {
        "spectral": cache["spectral"],
        "permutation_entropy": cache["permutation_entropy"],
        "clustering": cache["clustering"],
        "efficiency": cache["efficiency"],
    }
    anova_rows, posthoc_rows, cluster_rows = [], [], []
    settings = config["statistics"]
    pairs = [(0, 1), (0, 2), (1, 2)]
    for family, tensor in families.items():
        for band_index, band in enumerate(bands):
            values = tensor[:, band_index, :]
            anova_rows.append({"feature_family": family, "band": band, **mixed_anova(values, labels)})
            for first, second in pairs:
                for electrode_index, electrode in enumerate(channels):
                    result = ttest_ind(
                        values[labels == first, electrode_index],
                        values[labels == second, electrode_index],
                        equal_var=False,
                    )
                    posthoc_rows.append(
                        {
                            "feature_family": family,
                            "band": band,
                            "comparison": f"{GROUP_NAMES[first]}_vs_{GROUP_NAMES[second]}",
                            "electrode": electrode,
                            "t_statistic": float(result.statistic),
                            "p_uncorrected": float(result.pvalue),
                            "bonferroni_significant": bool(result.pvalue < settings["posthoc_alpha"]),
                        }
                    )
                clusters, statistic, point_p = cluster_permutation(
                    values,
                    labels,
                    first,
                    second,
                    adjacency,
                    int(settings["permutations"]),
                    int(settings["random_state"]) + band_index + 100 * first + 1000 * second,
                    float(settings["cluster_forming_p"]),
                    int(settings["min_cluster_electrodes"]),
                )
                for cluster in clusters:
                    for electrode_index in cluster.pop("electrode_indices"):
                        cluster_rows.append(
                            {
                                "feature_family": family,
                                "band": band,
                                "comparison": f"{GROUP_NAMES[first]}_vs_{GROUP_NAMES[second]}",
                                **cluster,
                                "electrode": channels[electrode_index],
                                "t_statistic": statistic[electrode_index],
                                "p_pointwise": point_p[electrode_index],
                                "significant": cluster["p_cluster"] < settings["cluster_alpha"],
                            }
                        )
    for band_index, band in enumerate(bands):
        groups = [cache["omega"][labels == label, band_index] for label in (0, 1, 2)]
        result = f_oneway(*groups)
        anova_rows.append(
            {
                "feature_family": "omega_global",
                "band": band,
                "f_group": float(result.statistic),
                "p_group": float(result.pvalue),
            }
        )
    results = Path(config["paths"]["results_dir"])
    results.mkdir(parents=True, exist_ok=True)
    frames = pd.DataFrame(anova_rows), pd.DataFrame(posthoc_rows), pd.DataFrame(cluster_rows)
    for filename, frame in zip(("mixed_anova.csv", "electrode_posthoc.csv", "cluster_permutation.csv"), frames):
        frame.to_csv(results / filename, index=False)
    return frames


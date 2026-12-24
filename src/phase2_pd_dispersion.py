"""Within-subject AIRM dispersion and subject-resampled reliability statistics."""

import numpy as np
from scipy.linalg import eigvalsh
from scipy.stats import spearmanr


def dispersion(covariances, mean):
    """Mean squared AIRM distance computed from generalized SPD eigenvalues."""
    eigenvalues = np.stack([eigvalsh(epoch, mean) for epoch in covariances])
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
        raise FloatingPointError("Nonpositive or nonfinite generalized eigenvalues in dispersion")
    return float(np.square(np.log(eigenvalues)).sum(axis=1).mean())


def icc_absolute_agreement(values):
    """Single-measure two-way random-effects absolute-agreement ICC(A,1)."""
    n, k = values.shape
    grand = values.mean()
    subjects = values.mean(axis=1)
    occasions = values.mean(axis=0)
    residual = values - subjects[:, None] - occasions + grand
    ms_subject = k * np.square(subjects - grand).sum() / (n - 1)
    ms_occasion = n * np.square(occasions - grand).sum() / (k - 1)
    ms_error = np.square(residual).sum() / ((n - 1) * (k - 1))
    denominator = ms_subject + (k - 1) * ms_error + k / n * (ms_occasion - ms_error)
    return float((ms_subject - ms_error) / denominator) if denominator > 0 else np.nan


def bootstrap_statistic(values, groups, statistic, rng, draws):
    by_group = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    estimate = statistic(values)
    distribution = np.array([
        statistic(values[np.concatenate([rng.choice(part, len(part), replace=True) for part in by_group])])
        for _ in range(draws)
    ])
    usable = distribution[np.isfinite(distribution)]
    return {
        "estimate": float(estimate) if np.isfinite(estimate) else None,
        "interval_95": np.quantile(usable, [0.025, 0.975]).tolist() if len(usable) else None,
        "bootstrap_valid": len(usable),
        "n": len(values),
    }


def spearman_pair(values):
    if np.any(np.ptp(values, axis=0) == 0):
        return np.nan
    return float(spearmanr(values[:, 0], values[:, 1]).statistic)


def paired_ba_interval(b0, b2, subjects, rng, draws):
    """Apply the same subject multipliers to both models and every repeat."""
    index = {subject: i for i, subject in enumerate(subjects)}
    weights = rng.exponential(size=(draws, len(subjects)))
    samples = np.zeros(draws)
    classes = sorted({label for row in b2 for label in row["y_true"]})
    for baseline, candidate in zip(b0, b2):
        truth = np.asarray(candidate["y_true"])
        gain = (np.asarray(candidate["y_pred"]) == truth).astype(float)
        gain -= np.asarray(baseline["y_pred"]) == truth
        aligned = weights[:, [index[key] for key in candidate["test_subjects"]]]
        for label in classes:
            group = truth == label
            samples += (aligned[:, group] @ gain[group]) / aligned[:, group].sum(axis=1)
    samples /= len(classes) * len(b2)
    return np.quantile(samples, [0.025, 0.975]).tolist()

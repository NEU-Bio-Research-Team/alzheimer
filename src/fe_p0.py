"""Fold-level routines for FE-P0."""

import numpy as np

from src.phase0_b0 import evaluate


def replay_b0(means, labels, folds, reference, strengths, seed, classes=None):
    """Recompute B0 and require exact predictions on the locked folds."""
    rows = evaluate(means, labels, folds, strengths, seed, diagnostics=True, classes=classes)
    probability = "pd_probability" if classes is None else "class_probabilities"
    differences = []
    for row, expected in zip(rows, reference, strict=True):
        for key in ("repeat", "fold", "test_subjects", "y_true", "y_pred", "C"):
            if row[key] != expected[key]:
                raise ValueError(f"B0 replay mismatch in {key} on fold {row['repeat']}/{row['fold']}")
        differences.append(np.max(np.abs(np.asarray(row[probability]) - expected[probability])))
    maximum = float(max(differences))
    if maximum != 0:
        raise ValueError(f"B0 replay maximum probability difference: {maximum}")
    return rows, {"max_abs_probability_difference": maximum, "label_mismatches": 0, "C_mismatches": 0}


def correlation(matrices):
    """Convert covariances to correlations in their current coordinates."""
    standard_deviation = np.sqrt(np.diagonal(matrices, axis1=-2, axis2=-1))
    return matrices / (standard_deviation[..., :, None] * standard_deviation[..., None, :])


def representation(branch, means, epochs, basis=None):
    """Build subject-local inputs for the existing nested B0 evaluator."""
    if branch == "L4":
        return means, None
    if branch == "L5":
        return {key: m / np.trace(m, axis1=-2, axis2=-1)[..., None, None]
                for key, m in means.items()}, None
    if branch == "L2x":
        return {key: correlation(m) for key, m in means.items()}, None
    features = {}
    for key, matrix in means.items():
        if branch in {"L0s", "L1s", "L1s+Rs"}:
            matrix = basis @ (epochs[key] if branch == "L0s" else matrix) @ basis.T
        elif branch == "L0":
            matrix = epochs[key]
        diagonal = np.log(np.diagonal(matrix, axis1=-2, axis2=-1))
        if branch in {"L0", "L0s"}:
            diagonal = diagonal.mean(axis=1)
        if branch in {"L1+R", "L1s+Rs"}:
            i, j = np.triu_indices(matrix.shape[-1], k=1)
            diagonal = np.concatenate((diagonal, correlation(matrix)[..., i, j]), axis=-1)
        features[key] = diagonal.ravel()
    return None, features


def fold_metrics(row, classes):
    """Recompute all reported fold metrics from predictions."""
    from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, recall_score, roc_auc_score

    y, prediction = row["y_true"], row["y_pred"]
    if "pd_probability" in row:
        positive = np.asarray(row["pd_probability"])
        probabilities = np.column_stack((1 - positive, positive))
    else:
        probabilities = np.asarray(row["class_probabilities"])
    auc = (roc_auc_score(y, probabilities[:, 1]) if len(classes) == 2 else
           roc_auc_score(y, probabilities, labels=classes, multi_class="ovr", average="macro"))
    return dict(ba=balanced_accuracy_score(y, prediction), auc=auc,
                log_loss=log_loss(y, probabilities, labels=classes),
                macro_f1=f1_score(y, prediction, average="macro"),
                recall=dict(zip(map(str, classes), recall_score(y, prediction, labels=classes, average=None))))


def paired_interval_975(baseline, candidate, subjects, seed, draws):
    """Use the same fold BA and shared subject weights as paired_ba_interval."""
    index = {subject: i for i, subject in enumerate(subjects)}
    weights = np.random.default_rng(seed).exponential(size=(draws, len(subjects)))
    samples = np.zeros(draws)
    for a, b in zip(baseline, candidate, strict=True):
        truth = np.asarray(b["y_true"])
        gain = (np.asarray(b["y_pred"]) == truth).astype(float)
        gain -= np.asarray(a["y_pred"]) == truth
        aligned = weights[:, [index[key] for key in b["test_subjects"]]]
        for label in np.unique(truth):
            group = truth == label
            samples += (aligned[:, group] @ gain[group]) / aligned[:, group].sum(axis=1)
    samples /= len(candidate) * len(set(candidate[0]["y_true"]))
    return np.quantile(samples, (0.0125, 0.9875)).tolist()


def nested_custom(features, labels, folds, strengths, seed, classes):
    """Evaluate fold-local features using the B0 scaler, classifier and selection rule."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler

    def fit(split, candidates):
        xt, xv = features(split["train"], split["test"])
        scaler = StandardScaler().fit(xt)
        xt, xv = scaler.transform(xt), scaler.transform(xv)
        yt = [labels[key] for key in split["train"]]
        models = [LogisticRegression(C=c, class_weight="balanced", max_iter=2000,
                                     random_state=seed).fit(xt, yt) for c in candidates]
        return models, xv

    rows = []
    for fold in folds:
        scores = np.zeros(len(strengths))
        for inner in fold["inner"]:
            models, xv = fit(inner, strengths)
            truth = [labels[key] for key in inner["test"]]
            scores += [balanced_accuracy_score(truth, model.predict(xv)) for model in models]
        scores /= len(fold["inner"])
        chosen = strengths[int(np.argmax(scores))]
        (model,), xv = fit(fold, [chosen])
        row = dict(repeat=fold["repeat"], fold=fold["fold"], C=chosen, n_features=xv.shape[1],
                   test_subjects=fold["test"], y_true=[labels[key] for key in fold["test"]],
                   y_pred=model.predict(xv).tolist(), class_probabilities=model.predict_proba(xv).tolist(),
                   inner_mean_ba=dict(zip(map(str, strengths), scores.tolist())))
        row["metrics"] = fold_metrics(row, classes)
        row["ba"] = row["metrics"]["ba"]
        rows.append(row)
    return rows

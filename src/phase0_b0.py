"""Nested, subject-level B0 evaluation."""

import hashlib

import numpy as np
from pyriemann.geometry.mean import mean_riemann
from pyriemann.geometry.tangentspace import tangent_space
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def _riemannian_mean(matrices):
    mean = mean_riemann(matrices)
    scale = np.max(np.abs(mean))
    roundoff = 64 * np.finfo(mean.dtype).eps * scale
    if not np.isfinite(mean).all() or np.max(np.abs(mean - mean.T)) > roundoff:
        raise FloatingPointError("Riemannian mean failed symmetry or finiteness check")
    # The exact mean is symmetric. Remove only verified floating-point roundoff.
    mean = (mean + mean.T) / 2
    if np.linalg.eigvalsh(mean)[0] <= 0:
        raise FloatingPointError("Riemannian mean is not positive definite")
    return mean


def subject_means(covariances):
    return np.stack([_riemannian_mean(band) for band in covariances])


def tangent_features(means, references):
    return np.concatenate([
        tangent_space(means[:, band], reference, metric="riemann")
        for band, reference in enumerate(references)
    ], axis=1)


def fit_features(training, extra=None):
    references = None
    if training is not None:
        references = np.stack([_riemannian_mean(training[:, band]) for band in range(training.shape[1])])
    scaler = StandardScaler().fit(_feature_matrix(training, references, extra))
    return references, scaler


def _feature_matrix(means, references, extra):
    if means is None:
        return extra
    tangent = tangent_features(means, references)
    return tangent if extra is None else np.column_stack((tangent, extra))


def _fit_digest(references, scaler, classifier):
    digest = hashlib.sha256()
    for values in (references, scaler.mean_, scaler.scale_, classifier.coef_, classifier.intercept_):
        if values is not None:
            digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def evaluate(means, labels, folds, strengths, seed, *, ba_only=False, diagnostics=False, extra=None, classes=None):
    binary_pd = classes is None
    classes = (0, 1) if binary_pd else classes
    def subject_rows(ids):
        tangent_inputs = None if means is None else np.stack([means[key] for key in ids])
        extra_inputs = None if extra is None else np.stack([extra[key] for key in ids])
        return tangent_inputs, extra_inputs

    def fit_training(ids):
        training, extra_training = subject_rows(ids)
        refs, scaler = fit_features(training, extra_training)
        x = scaler.transform(_feature_matrix(training, refs, extra_training))
        if not np.isfinite(x).all():
            raise FloatingPointError("Nonfinite training tangent features")
        return refs, scaler, x, [labels[key] for key in ids]

    def transform(ids, references, scaler):
        values, extras = subject_rows(ids)
        x = scaler.transform(_feature_matrix(values, references, extras))
        if not np.isfinite(x).all():
            raise FloatingPointError("Nonfinite held-out tangent features")
        return x

    def model(strength, x, y):
        return LogisticRegression(C=strength, class_weight="balanced", max_iter=2000,
                                  random_state=seed).fit(x, y)

    rows = []
    for fold in folds:
        scores = np.zeros(len(strengths))
        for inner in fold["inner"]:
            refs, scaler, x, y = fit_training(inner["train"])
            xv = transform(inner["test"], refs, scaler)
            yv = [labels[key] for key in inner["test"]]
            scores += [balanced_accuracy_score(yv, model(c, x, y).predict(xv)) for c in strengths]
        scores /= len(fold["inner"])
        strength = strengths[int(np.argmax(scores))]
        refs, scaler, x, y = fit_training(fold["train"])
        trained = model(strength, x, y)
        xt = transform(fold["test"], refs, scaler)
        yt = [labels[key] for key in fold["test"]]
        prediction = trained.predict(xt)
        row = {"repeat": fold["repeat"], "fold": fold["fold"], "C": strength,
               "ba": balanced_accuracy_score(yt, prediction)}
        if not ba_only or diagnostics:
            probabilities = trained.predict_proba(xt)
            probability = probabilities[:, 1] if binary_pd else probabilities
            if not np.isfinite(probability).all():
                raise FloatingPointError("Nonfinite outer test probabilities")
            recalls = recall_score(yt, prediction, labels=classes, average=None)
            row["macro_f1"] = f1_score(yt, prediction, average="macro")
            if binary_pd:
                row.update(recall_hc=recalls[0], recall_pd=recalls[1], roc_auc=roc_auc_score(yt, probability))
            else:
                row["recall_by_class"] = dict(zip(map(str, classes), recalls))
        if diagnostics:
            row.update(
                inner_mean_ba={str(c): float(score) for c, score in zip(strengths, scores)},
                fit_sha256=_fit_digest(refs, scaler, trained),
                n_features=int(trained.n_features_in_),
                test_subjects=fold["test"],
                y_true=yt,
                y_pred=prediction.tolist(),
                **{"pd_probability" if binary_pd else "class_probabilities": probability.tolist()},
            )
        rows.append(row)
    return rows

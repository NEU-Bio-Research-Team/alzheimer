#!/usr/bin/env python3
"""FE-P1 replay, expanded regularization, and covariance sensitivity."""

import argparse
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from fcntl import flock, LOCK_EX
import sys
import warnings

import numpy as np
import yaml
from pyriemann.geometry.base import logm
from pyriemann.geometry.tangentspace import upper, tangent_space
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from scripts.run_fe_p0 import ROOT, protected_inputs, tasks, zero_sum_basis
from scripts.run_dispersion_followup import read_json
from scripts.run_phase0_p0 import write_json
from scripts.run_phase2_pd_b2 import assert_snapshot, snapshot
from src.fe_p0 import fold_metrics, replay_b0, representation, paired_interval_975
from src.phase0_b0 import evaluate, _riemannian_mean
from src.phase2_pd_dispersion import paired_ba_interval

OUT = ROOT / "results/fe_p1"
REPORT = ROOT / "reports/fe_p1"
CONFIG = ROOT / "config/fe_p1.yaml"
TASKS = ("PD/HC", "AD/FTD/HC", "AD/FTD")
P0 = ROOT / "results/fe_p0"


@contextmanager
def guard():
    with protected_inputs():
        p0 = read_json(P0 / "manifest.json")["sha256"]
        pd_inputs = read_json(ROOT / "results/p2_pd_b2_ds004584.json")["input_hashes"]
        hashes = snapshot([P0 / "manifest.json", *P0.rglob("*.json")])
        assert_snapshot(p0)
        assert_snapshot(pd_inputs)
        try:
            yield
        finally:
            assert_snapshot(p0)
            assert_snapshot(hashes)
            assert_snapshot(pd_inputs)


def register():
    paths = [CONFIG, REPORT / "ke_hoach.md"]
    path = OUT / "registration.json"
    if path.exists():
        assert_snapshot(read_json(path)["sha256"])
        return
    packages = read_json(ROOT / "results/p3/manifest.json")["versions"]
    packages.update({k: read_json(P0 / "manifest.json")["versions"][k] for k in ("pyarrow", "mne-bids")})
    installed = {k: version(k) for k in packages}
    if installed != packages or sys.version_info[:2] != (3, 11):
        raise RuntimeError(f"Replay environment mismatch: {installed}")
    write_json(path, {"sha256": snapshot(paths), "packages": installed, "python": sys.version})


def compare(a, b, labels, config, primary=False):
    seed, draws = config["seed"], config["bootstrap_draws"]
    for x, y in zip(a, b, strict=True):
        for key in ("repeat", "fold", "test_subjects", "y_true"):
            assert x[key] == y[key]
    out = {"delta_ba": float(np.mean([y["ba"] - x["ba"] for x, y in zip(a, b, strict=True)])),
           "interval_95": paired_ba_interval(a, b, sorted(labels), np.random.default_rng(seed), draws)}
    if primary:
        out["interval_975"] = paired_interval_975(a, b, sorted(labels), seed, draws)
    return out


def replay(config):
    grid = yaml.safe_load((ROOT / "config/fe_p0.yaml").read_text())["classification_C"]
    checks = {}
    for name, labels, means, _, folds, reference, classes in tasks():
        _, checks[name] = replay_b0(means, labels, folds, reference, grid, config["seed"], classes)
        print(name, "exact replay", flush=True)
    write_json(OUT / "replay.json", checks)


def require_replay():
    checks = read_json(OUT / "replay.json")
    assert set(checks) == set(TASKS)
    assert all(not any(check.values()) for check in checks.values())


def log_epochs(epochs):
    return {key: logm(cov).mean(axis=1) for key, cov in epochs.items()}


def geometric_features(values, train, test, metric):
    training = np.stack([values[key] for key in train])
    if metric == "Log-Euclidean":
        reference = training.mean(axis=0)
        return (*[np.stack([upper(values[key] - reference).ravel() for key in ids])
                  for ids in (train, test)], None)
    refs, ref_warnings = [], []
    for band in range(training.shape[1]):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            refs.append(_riemannian_mean(training[:, band]))
        ref_warnings.append(sum("Convergence not reached" in str(w.message) for w in caught))
    n = refs[0].shape[0]
    i, j = np.triu_indices(n)
    subset = (i < max(1, n // 4)) | (j < max(1, n // 4))
    stats = []
    outputs = []
    for ids in (train, test):
        matrix = np.stack([values[key] for key in ids])
        bands = [tangent_space(matrix[:, band], ref, metric="riemann")
                 for band, ref in enumerate(refs)]
        outputs.append(np.concatenate(bands, axis=1))
        if ids is test:
            for band, ref in enumerate(refs):
                eig, basis = np.linalg.eigh(ref)
                vector = tangent_space(basis.T @ matrix[:, band] @ basis, np.diag(eig), metric="riemann")
                total = np.square(vector).sum(axis=1)
                fraction = np.divide(np.square(vector[:, subset]).sum(axis=1), total,
                                     out=np.zeros_like(total), where=total > 0)
                stats.append({"reference_min": float(eig[0]), "reference_condition": float(eig[-1]/eig[0]),
                              "median_tangent_fraction": float(np.median(fraction))})
    return (*outputs, {"bands": stats, "reference_warnings_by_band": ref_warnings})


def evaluate_geometry(value_by_lambda, labels, folds, grid, seed, classes, metric):
    """Fit each reference and scaler once per split and shrinkage level."""
    names = list(value_by_lambda)
    fixed = {name: [] for name in names}
    selected = []

    def fit(split, name, candidates):
        train, test = split["train"], split["test"]
        x, z, diagnostic = geometric_features(value_by_lambda[name], train, test, metric)
        scale = StandardScaler().fit(x)
        x, z = scale.transform(x), scale.transform(z)
        truth, target = [labels[k] for k in train], [labels[k] for k in test]
        models = [LogisticRegression(C=c, class_weight="balanced", random_state=seed, max_iter=2000)
                  .fit(x, truth) for c in candidates]
        return z, target, models, diagnostic

    for fold in folds:
        scores = np.zeros((len(names), len(grid)))
        inner_diagnostics = {name: [] for name in names}
        for inner in fold["inner"]:
            for i, name in enumerate(names):
                z, target, models, diagnostic = fit(inner, name, grid)
                if diagnostic is not None:
                    inner_diagnostics[name].append(diagnostic["reference_warnings_by_band"])
                scores[i] += [balanced_accuracy_score(target, model.predict(z)) for model in models]
        scores /= len(fold["inner"])
        for i, name in enumerate(names):
            j = int(np.argmax(scores[i]))
            z, target, (model,), diagnostic = fit(fold, name, [grid[j]])
            row = dict(repeat=fold["repeat"], fold=fold["fold"], test_subjects=fold["test"],
                       y_true=target, y_pred=model.predict(z).tolist(),
                       class_probabilities=model.predict_proba(z).tolist(), C=grid[j], shrinkage=name,
                       n_features=z.shape[1], inner_mean_ba=dict(zip(map(str, grid), scores[i].tolist())))
            row["metrics"] = fold_metrics(row, classes)
            row["ba"] = row["metrics"]["ba"]
            if diagnostic is not None:
                row["spectral_diagnostic"] = {**diagnostic, "inner_reference_warnings_by_band": inner_diagnostics[name]}
            fixed[name].append(row)
        i = max(range(len(names)), key=lambda n: (float(scores[n].max()), -int(np.argmax(scores[n])), -n))
        selected.append({**fixed[names[i]][-1], "joint_inner_mean_ba":
                         {name: dict(zip(map(str, grid), scores[n].tolist())) for n, name in enumerate(names)}})
    return {**fixed, "selected": selected}


def grid_run(config):
    require_replay()
    prior = read_json(P0 / "ablation.json")
    estimator = read_json(P0 / "estimator_aggregation.json")["tasks"]
    base_grid = config["C"]
    chosen_grid = base_grid

    def evaluate_grid(grid, name):
        checkpoint = OUT / f"grid_{name}.json"
        results = read_json(checkpoint) if checkpoint.exists() else {}
        lower, upper_edge = Counter(), Counter()
        for task, labels, means, epochs, folds, _, classes in tasks():
            if task in results:
                assert results[task]["grid"] == grid
                for branch, rows in results[task]["models"].items():
                    lower[task, branch] = sum(row["C"] == grid[0] for row in rows)
                    upper_edge[task, branch] = sum(row["C"] == grid[-1] for row in rows)
                continue
            classes_eval = classes or (0, 1)
            models = {}
            for branch in ["L1", "L1+R", "L4", "L2x"] + (["L1s", "L1s+Rs"] if classes is None else []):
                tangent, extra = representation(branch, means, epochs, zero_sum_basis())
                rows = evaluate(tangent, labels, folds, grid, config["seed"], extra=extra,
                                diagnostics=True, classes=classes)
                for row in rows:
                    row["metrics"] = fold_metrics(row, classes_eval)
                models[branch] = rows
                print(task, name, branch, flush=True)
            models["Log-Euclidean"] = evaluate_geometry(
                {"LW": log_epochs(epochs)}, labels, folds, grid, config["seed"],
                classes_eval, "Log-Euclidean")["LW"]
            changes, counts = {}, {}
            for branch, rows in models.items():
                original = (estimator[task]["models"]["Log-Euclidean"] if branch == "Log-Euclidean"
                            else prior[task]["models"][branch])
                changes[branch] = compare(original, rows, labels, config)
                counts[branch] = dict(Counter(str(row["C"]) for row in rows))
                lower[task, branch] = sum(row["C"] == grid[0] for row in rows)
                upper_edge[task, branch] = sum(row["C"] == grid[-1] for row in rows)
            spatial_a, spatial_b = ("L1s", "L1s+Rs") if classes is None else ("L1", "L1+R")
            pairs = [("L1", "L4"), (spatial_a, spatial_b)]
            results[task] = {"fold_manifest": folds, "models": models, "grid": grid,
                             "C_counts": counts, "new_minus_original": changes,
                             "contrasts": {f"{b} - {a}": compare(models[a], models[b], labels, config,
                                                                 primary=task != "AD/FTD") for a, b in pairs}}
            write_json(checkpoint, results)
        return any(lower.values()), any(upper_edge.values())

    low, high = evaluate_grid(base_grid, "initial")
    if low or high:
        chosen_grid = ([1e-6, 1e-5] if low else []) + base_grid + ([1000, 10000] if high else [])
        evaluate_grid(chosen_grid, "expanded")
    write_json(OUT / "grid_decision.json", {"lower": low, "upper": high, "final_grid": chosen_grid})


def scm_epochs(task, epochs, labels, direct):
    if task != "PD/HC":
        return {key: direct[key][0] for key in labels}
    from scripts.run_fe_p0 import PD_CONFIG, recover_covariances
    settings = yaml.safe_load(PD_CONFIG.read_text())
    path = ROOT / settings["paths"]["cache"]
    result = {}
    for key in labels:
        with np.load(path / f"{key}_cov.npz") as data:
            fixed = np.isin(data["epoch_indices"], data["fixed_epoch_indices"])
            result[key], _, _ = recover_covariances(epochs[key], data["shrinkage"][:, fixed])
    return result


def subject_means_audit(epochs, ids):
    means = {}
    counts = np.zeros(next(iter(epochs.values())).shape[0], dtype=int)
    for key in ids:
        values = []
        for band, matrices in enumerate(epochs[key]):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                values.append(_riemannian_mean(matrices))
            counts[band] += sum("Convergence not reached" in str(w.message) for w in caught)
        means[key] = np.stack(values)
    return means, {"total_by_band": [len(means)] * len(counts), "not_converged_by_band": counts.tolist()}


def spectrum_task(item, direct, grid, config):
    task, labels, _, epochs, folds, _, classes = item
    classes = classes or (0, 1)
    epochs = {key: epochs[key] for key in labels}
    scm = scm_epochs(task, epochs, labels, direct)
    unit_means, unit_audit = {}, {}
    for unit, scale in (("V2", 1), ("uV2", 1e12)):
        unit_means[unit], unit_audit[unit] = subject_means_audit(
            {key: value * scale for key, value in epochs.items()}, labels)
    difference = max(np.linalg.norm(unit_means["V2"][k] - unit_means["uV2"][k]/1e12) /
                     np.linalg.norm(unit_means["V2"][k]) for k in labels)
    unit_rows = {unit: evaluate_geometry({"LW": values}, labels, folds, grid, config["seed"], classes,
                                         "AIRM")["LW"] for unit, values in unit_means.items()}
    tangent_diff = 0.0
    for fold in folds:
        _, a, _ = geometric_features(unit_means["V2"], fold["train"], fold["test"], "AIRM")
        _, b, _ = geometric_features(unit_means["uV2"], fold["train"], fold["test"], "AIRM")
        tangent_diff = max(tangent_diff, float(np.max(np.abs(a-b))))
    unit = {"diagnostics": unit_audit, "max_relative_mean_difference": float(difference),
            "max_tangent_difference": tangent_diff,
            "max_probability_difference": float(max(np.max(np.abs(np.asarray(a["class_probabilities"]) -
                                                                     b["class_probabilities"]))
                                                    for a, b in zip(*unit_rows.values(), strict=True))),
            "models": unit_rows}
    sets = {"LW": {k: v * 1e12 for k, v in epochs.items()}}
    for level in config["shrinkage"][1:]:
        sets[str(level)] = {k: ((1-level) * v + level * np.trace(v, axis1=-2, axis2=-1)[..., None, None]
                                / v.shape[-1] * np.eye(v.shape[-1])) * 1e12 for k, v in scm.items()}
    matrices = {"LW": unit_means["uV2"]}
    diagnostics = {"LW": unit_audit["uV2"]}
    for name, covariance in sets.items():
        if name != "LW":
            matrices[name], diagnostics[name] = subject_means_audit(covariance, labels)
    epoch_spectrum = {}
    for name, covariance in sets.items():
        eig = np.linalg.eigvalsh(np.stack(list(covariance.values())))
        epoch_spectrum[name] = {"median_min_eigenvalue_by_band": np.median(eig[..., 0], axis=(0, 2)).tolist(),
                                "median_condition_by_band": np.median(eig[..., -1] / eig[..., 0], axis=(0, 2)).tolist()}
    logged = {name: log_epochs(value) for name, value in sets.items()}
    models, contrasts = {}, {}
    for metric, inputs in (("AIRM", matrices), ("Log-Euclidean", logged)):
        models[metric] = evaluate_geometry(inputs, labels, folds, grid, config["seed"], classes, metric)
        baseline = models[metric]["LW"]
        contrasts[metric] = {name: compare(baseline, rows, labels, config)
                             for name, rows in models[metric].items() if name != "LW"}
        print(task, metric, "shrinkage complete", flush=True)
    return {"fold_manifest": folds, "unit": unit, "models": models, "contrasts": contrasts,
                    "subject_mean_warnings": diagnostics, "epoch_spectrum_uV2": epoch_spectrum}


def spectrum_grid(config):
    decision = OUT / "grid_decision.json"
    if decision.exists():
        return read_json(decision)["final_grid"]
    # Once both edges have been selected, the one allowed extension is determined.
    original = config["C"]
    partial = read_json(OUT / "grid_initial.json")
    choices = [row["C"] for entry in partial.values() for rows in entry["models"].values() for row in rows]
    if original[0] in choices and original[-1] in choices:
        return [1e-6, 1e-5, *original, 1000, 10000]
    raise RuntimeError("The final classification grid has not been determined yet")


def spectrum_run(config):
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from scripts.run_fe_p0 import estimator_inputs

    require_replay()
    with (OUT / ".spectrum.lock").open("w") as lock:
        flock(lock, LOCK_EX)
        grid = spectrum_grid(config)
        destination = OUT / "spectrum.json"
        result = read_json(destination) if destination.exists() else {}
        if set(result) == set(TASKS):
            return
        _, _, direct = estimator_inputs()
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(spectrum_task, item, direct, grid, config): item[0]
                    for item in tasks() if item[0] not in result}
            for job in as_completed(jobs):
                result[jobs[job]] = job.result()
                write_json(destination, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "grid", "spectrum", "core"))
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text())
    operations = {"replay": replay, "grid": grid_run, "spectrum": spectrum_run}
    with guard():
        register()
        for operation in (operations.values() if args.stage == "core" else [operations[args.stage]]):
            operation(config)

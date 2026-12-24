#!/usr/bin/env python3
"""Evaluate regularization selection and preprocessing on the frozen FE folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from importlib.metadata import version
import sys

import mne
import numpy as np
import yaml
from scipy.signal import butter, sosfiltfilt
from sklearn.covariance import LedoitWolf, empirical_covariance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

from scripts.run_fe_p0 import PD_CONFIG, tasks, zero_sum_basis
from scripts.run_fe_p1 import ROOT, guard, log_epochs, scm_epochs
from scripts.run_dispersion_followup import read_json
from scripts.run_phase0_p0 import write_json
from scripts.run_phase2_pd_b2 import assert_snapshot, snapshot
from src.fe_p0 import fold_metrics, representation
from src.phase0_b0 import _riemannian_mean, subject_means, tangent_features
from src.phase0_qc import evenly_spaced
from pyriemann.geometry.tangentspace import upper

OUT = ROOT / "results/fe_p2"
REPORT = ROOT / "reports/fe_p2"
CONFIG = ROOT / "config/fe_p2.yaml"
P1 = ROOT / "results/fe_p1"
SETTINGS = yaml.safe_load(CONFIG.read_text())
CRITERIA = ("ba", "log_loss")
MODES = ("native", "average_projection", "average_projection_fir")


@contextmanager
def frozen():
    with guard():
        hashes = read_json(P1 / "manifest.json")["sha256"]
        manifests = snapshot([P1 / "manifest.json", *ROOT.glob("mlinaric2026/results/*")])
        assert_snapshot(hashes)
        try:
            yield
        finally:
            assert_snapshot(hashes)
            assert_snapshot(manifests)


def register():
    safe = snapshot([CONFIG, REPORT / "todo_agent.md", REPORT / "ke_hoach.md"])
    path = OUT / "registration.json"
    if path.exists():
        assert_snapshot(read_json(path)["sha256"])
        return
    p1 = read_json(P1 / "registration.json")
    if sys.version_info[:2] != (3, 11) or {key: version(key) for key in p1["packages"]} != p1["packages"]:
        raise RuntimeError("FE-P1 environment is required")
    assert SETTINGS["classification_grid"] == read_json(P1 / "grid_decision.json")["final_grid"]
    write_json(path, {"sha256": safe, "versions": p1["packages"], "python": sys.version,
                      "seed": SETTINGS["seed"]})


def ad_covariances(people):
    """Compute matched native, average-projected, and projected/FIR covariance inputs."""

    prep = yaml.safe_load((ROOT / "config/phase1_p1_4.yaml").read_text())["preprocessing"]
    fir_plan = yaml.safe_load(PD_CONFIG.read_text())
    assert list(prep["bands_hz"]) == list(fir_plan["bands"])
    root = ROOT / prep["raw_root"]
    channels = prep["channels"]
    basis = zero_sum_basis(len(channels))
    np.testing.assert_allclose(basis.T @ np.ones(len(channels)), 0, atol=1e-14)
    rate = prep["sampling_rate_hz"]
    assert rate == fir_plan["preproc"]["fs_target"]
    n_samples = 4 * rate
    filters = [butter(4, band, btype="bandpass", fs=rate, output="sos")
               for band in prep["bands_hz"].values()]
    output = {mode: {} for mode in MODES}
    starts = {}
    for key in people:
        path = root / key / "eeg" / f"{key}_task-{prep['task']}_eeg.set"
        record = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
        if record.info["sfreq"] != rate:
            record.resample(rate, npad="auto", verbose="ERROR")
        if not set(channels) <= set(record.ch_names) or len(set(channels)) != 19:
            raise ValueError(f"Montage does not match at {key}")
        native = record.get_data(picks=channels)[:, round(prep["settling_seconds"] * rate):]
        projected = basis.T @ (native - native.mean(axis=0))
        selected = evenly_spaced(np.arange(native.shape[1] // n_samples), 10)
        starts[key] = (selected * 4 + prep["settling_seconds"]).tolist()
        for mode, values in (("native", native), ("average_projection", projected),
                             ("average_projection_fir", projected)):
            if mode == "average_projection_fir":
                filtered = [mne.filter.filter_data(values, rate, low, high, phase="zero", verbose=False)
                            for low, high in fir_plan["bands"].values()]
            else:
                filtered = [sosfiltfilt(filt, values, axis=-1) for filt in filters]
            epochs = [[band[:, i*n_samples:(i+1)*n_samples].T for i in selected] for band in filtered]
            lw = np.asarray([[LedoitWolf().fit(data).covariance_ for data in band] for band in epochs])
            scm = np.asarray([[empirical_covariance(data) for data in band] for band in epochs])
            output[mode][key] = (lw, scm)
    return output, {"channels": channels, "bands_hz": prep["bands_hz"], "fir_bands_hz": fir_plan["bands"],
                    "epoch_starts_s": starts, "epochs_per_subject": 10}


def shrink(scm, level):
    n = scm.shape[-1]
    return (1-level) * scm + (level/n) * np.trace(scm, axis1=-2, axis2=-1)[..., None, None] * np.eye(n)


def branches(epochs, scm, include_all, pd, means=None):
    if means is None:
        means = {key: subject_means(value) for key, value in epochs.items()}
    result = {"L4": ("airm", means)}
    names = ["L1"]
    if include_all:
        names.extend(("L2x", "L1s", "L1s+Rs") if pd else ("L2x", "L1+R"))
        result["Log-Euclidean"] = ("le", log_epochs(epochs))
    else:
        result["log trace"] = ("static", {key: np.log(np.trace(cov, axis1=-2, axis2=-1))
                                         for key, cov in means.items()})
    for name in names:
        geometry, static = representation(name, means, epochs, zero_sum_basis())
        result[name] = ("airm", geometry) if geometry is not None else ("static", static)
    for level in SETTINGS["shrinkage"]:
        result[f"AIRM λ={level}"] = ("airm", {key: subject_means(shrink(cov, level))
                                              for key, cov in scm.items()})
    return result


def features(values, geometry, train, test):
    joined = np.stack([values[key] for key in train + test])
    n = len(train)
    if geometry == "airm":
        refs = [_riemannian_mean(joined[:n, band]) for band in range(joined.shape[1])]
        matrix = tangent_features(joined, refs)
    elif geometry == "le":
        matrix = upper(joined - joined[:n].mean(axis=0)).reshape(len(joined), -1)
    else:
        matrix = joined
    scaler = StandardScaler().fit(matrix[:n])
    return scaler.transform(matrix[:n]), scaler.transform(matrix[n:])


def evaluate_branch(geometry, values, labels, folds, criteria):
    grid = SETTINGS["classification_grid"]
    seed = SETTINGS["seed"]
    classes = sorted(set(labels.values()))
    rows = {key: [] for key in criteria}

    def fit(x, truth, c):
        return LogisticRegression(C=c, class_weight="balanced", max_iter=2000,
                                  random_state=seed).fit(x, truth)

    for split in folds:
        scores = np.zeros((2, len(grid)))
        for inner in split["inner"]:
            x, z = features(values, geometry, inner["train"], inner["test"])
            truth, test = ([labels[key] for key in inner[side]] for side in ("train", "test"))
            for i, c in enumerate(grid):
                model = fit(x, truth, c)
                scores[0, i] += balanced_accuracy_score(test, model.predict(z))
                scores[1, i] += log_loss(test, model.predict_proba(z), labels=classes)
        scores /= len(split["inner"])
        candidates = {"ba": grid[int(np.argmax(scores[0]))], "log_loss": grid[int(np.argmin(scores[1]))]}
        x, z = features(values, geometry, split["train"], split["test"])
        truth, test = ([labels[key] for key in split[side]] for side in ("train", "test"))
        fits = {c: fit(x, truth, c) for c in {candidates[key] for key in criteria}}
        for criterion in criteria:
            c = candidates[criterion]
            model = fits[c]
            row = {"repeat": split["repeat"], "fold": split["fold"], "C": c, "n_features": x.shape[1],
                   "test_subjects": split["test"], "y_true": test, "y_pred": model.predict(z).tolist(),
                   "class_probabilities": model.predict_proba(z).tolist(),
                   "inner_mean_ba": dict(zip(map(str, grid), scores[0].tolist())),
                   "inner_mean_log_loss": dict(zip(map(str, grid), scores[1].tolist())),
                   "criterion": criterion}
            row["metrics"] = fold_metrics(row, classes)
            row["ba"] = row["metrics"]["ba"]
            rows[criterion].append(row)
    return rows


def diagnostics(epochs, scm):
    result = {}
    for name, values in [("LW", epochs), *[(str(level), {k: shrink(v, level) for k, v in scm.items()})
                                            for level in SETTINGS["shrinkage"]]]:
        eigen = np.linalg.eigvalsh(np.stack(list(values.values())))
        result[name] = {"median_min_eigenvalue_by_band": np.median(eigen[..., 0], axis=(0, 2)).tolist(),
                        "median_condition_by_band": np.median(eigen[..., -1]/eigen[..., 0], axis=(0, 2)).tolist(),
                        "subjects": len(values), "epochs_per_subject": next(iter(values.values())).shape[1]}
    return result


def run(workers):
    completed = OUT / "fold_predictions.json"
    predictions = read_json(completed) if completed.exists() else {}
    manifest = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}

        def submit(task, mode, variants, labels, folds, criteria):
            for name, (geometry, values) in variants.items():
                key = f"{task}|{mode}|{name}"
                if key not in predictions:
                    candidate_criteria = ("log_loss",) if name == "log trace" else criteria
                    future = pool.submit(evaluate_branch, geometry, values, labels, folds, candidate_criteria)
                    jobs[future] = key

        iterator = iter(tasks())
        task, labels, means, epochs, folds, _, _ = next(iterator)
        scm = scm_epochs(task, epochs, labels, {})
        submit(task, "selection", branches(epochs, scm, True, True, means), labels, folds, CRITERIA)
        manifest[task] = {"folds": folds, "labels": labels}
        full, binary = list(iterator)
        ad, handling = ad_covariances(sorted(full[1]))
        write_json(OUT / "preprocessing.json", handling)
        for key, covariance in full[3].items():
            np.testing.assert_array_equal(ad["native"][key][0], covariance)
        spectra = {}
        by_mode = {}
        for mode, pairs in ad.items():
            epochs = {k: item[0] for k, item in pairs.items()}
            scm = {k: item[1] for k, item in pairs.items()}
            spectra[mode] = diagnostics(epochs, scm)
            by_mode[mode] = branches(epochs, scm, mode == "native", False)
            if mode == "native":
                native_means = by_mode[mode]["L4"][1]
                by_mode[mode]["log trace"] = ("static", {key: np.log(np.trace(value, axis1=-2, axis2=-1))
                                                        for key, value in native_means.items()})
        write_json(OUT / "spectra.json", spectra)
        for task, labels, _, _, folds, _, _ in (full, binary):
            manifest[task] = {"folds": folds, "labels": labels}
            for mode, variants in by_mode.items():
                submit(task, mode, variants, labels, folds, CRITERIA if mode == "native" else ("log_loss",))
        write_json(OUT / "fold_manifest.json", manifest)
        for future in as_completed(jobs):
            key = jobs[future]
            predictions[key] = future.result()
            write_json(completed, predictions)
            print(key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    with frozen():
        register()
        run(args.workers)

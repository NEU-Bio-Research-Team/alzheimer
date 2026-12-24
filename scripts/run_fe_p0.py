#!/usr/bin/env python3
"""Run FE-P0 on the frozen cohort inputs."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager

import mne
import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, sosfiltfilt
from sklearn.covariance import LedoitWolf, OAS, empirical_covariance
from scipy.linalg import eigvalsh
from pyriemann.geometry.base import logm
from pyriemann.geometry.tangentspace import tangent_space, upper

from scripts.run_dispersion_followup import ad_features, read_json
from scripts.run_phase0_p0 import CONFIG as PD_CONFIG, split_labels, write_json
from scripts.run_phase1_pd_b0 import iter_subject_covariances
from scripts.run_phase2_pd_b2 import ROOT, assert_snapshot, snapshot
from src.fe_p0 import fold_metrics, nested_custom, paired_interval_975, replay_b0, representation
from src.phase0_b0 import _riemannian_mean, evaluate, fit_features, subject_means, tangent_features
from src.phase0_preproc import preprocess, zero_sum_basis
from src.phase0_io import read_recording, sidecars
from src.phase0_cov import check_covariances
from src.phase0_qc import evenly_spaced
from src.phase2_pd_dispersion import icc_absolute_agreement, paired_ba_interval
from scripts.run_phase3_eeg import clean_folds

OUT = ROOT / "results/fe_p0"
LOCKS = (
    "manifests/cache_lock.json",
    "manifests/dispersion_followup_freeze.json",
    "manifests/pd_primary_model_decision.json",
    "results/p3/manifest.json",
)


@contextmanager
def protected_inputs():
    """Validate reconcilable frozen hashes and detect changes during the run."""
    paths = {ROOT / name for name in LOCKS}
    for name in LOCKS:
        lock = read_json(ROOT / name)
        expected = lock.get("sha256", {})
        assert_snapshot(expected)
        paths.update(ROOT / path for path in expected)
        paths.update(ROOT / path for path in lock.get("source_files_sha256", {}))
    initial = snapshot(paths)
    assert_snapshot(initial)
    try:
        yield initial
    finally:
        assert_snapshot(initial)


def tasks():
    pd_plan = yaml.safe_load(PD_CONFIG.read_text())
    raw, cache = (ROOT / pd_plan["paths"][key] for key in ("raw", "cache"))
    labels = split_labels(raw, cache)
    epoch = pd.read_parquet(cache / "epoch_meta.parquet")
    epochs = {key: fixed for key, _, fixed in iter_subject_covariances(cache, labels, epoch, pd_plan)}
    means = {key: subject_means(fixed) for key, fixed in epochs.items()}
    folds = read_json(ROOT / "manifests/pd_ds004584_splits.json")["folds"]
    reference = read_json(ROOT / "results/p1_pd_b0_ds004584.json")["folds"]
    yield "PD/HC", labels, means, epochs, folds, reference, None

    prep = yaml.safe_load((ROOT / "config/phase1_p1_4.yaml").read_text())["preprocessing"]
    labels, means, epochs, _ = ad_features(prep, retain_epochs=True)
    locked = read_json(ROOT / "results/ds004504_b0_b2_dispersion.json")
    for task, classes in (("AD/FTD/HC", (0, 1, 2)), ("AD/FTD", (0, 1))):
        labels_task = {key: value for key, value in labels.items() if value in classes}
        yield task, labels_task, means, epochs, locked[task]["fold_manifest"], locked[task]["B0"], classes


def run_replay(config):
    checks = {}
    for task, labels, means, _, folds, reference, classes in tasks():
        _, checks[task] = replay_b0(means, labels, folds, reference, config["classification_C"],
                                    config["seed"], classes)
        print(f"{task} exact B0 replay", flush=True)
    write_json(OUT / "replay.json", checks)


def require_replay():
    checks = read_json(OUT / "replay.json")
    if set(checks) != {"PD/HC", "AD/FTD/HC", "AD/FTD"} or any(
        check != {"max_abs_probability_difference": 0, "label_mismatches": 0, "C_mismatches": 0}
        for check in checks.values()
    ):
        raise ValueError("Complete exact B0 replay before comparisons")
    path = "reports/fe_p0/ke_hoach.md"
    assert_snapshot({path: read_json(OUT / "manifest.json")["sha256"][path]})


def run_ablation(config, *, refresh_l0=False):
    require_replay()
    result = read_json(OUT / "ablation.json") if refresh_l0 else {}
    raw_power = l0_covariances()
    seed, draws = config["seed"], config["bootstrap_draws"]
    strengths = config["classification_C"]
    for task, labels, means, epochs, folds, reference, classes in tasks():
        models = result[task]["models"] if refresh_l0 else {}
        branches = ["L4", "L1", "L1+R", "L5", "L2x", "L0"]
        primary = {("L1", "L4"), ("L1", "L1+R")} if task == "AD/FTD/HC" else set()
        if classes is None:
            branches.extend(("L1s", "L1s+Rs", "L0s"))
            primary = {("L1", "L4"), ("L1s", "L1s+Rs")}
        for branch in branches:
            if refresh_l0 and branch not in {"L0", "L0s"}:
                continue
            if branch == "L4":
                rows, _ = replay_b0(means, labels, folds, reference, strengths, seed, classes)
            else:
                power_epochs = raw_power[task == "PD/HC"] if branch in {"L0", "L0s"} else epochs
                tangent, extra = representation(branch, means, power_epochs, zero_sum_basis())
                rows = evaluate(tangent, labels, folds, strengths, seed, diagnostics=True, extra=extra,
                                classes=classes)
            for row in rows:
                row["metrics"] = fold_metrics(row, classes or (0, 1))
            models[branch] = rows
            print(f"{task} {branch} complete", flush=True)
        contrasts = {}
        pairs = {(baseline, branch) for baseline in ("L1", "L4")
                 for branch in branches if baseline != branch} | primary
        for baseline, branch in sorted(pairs):
            a, b = models[baseline], models[branch]
            record = {
                "primary": (baseline, branch) in primary,
                "delta_ba": float(np.mean([y["ba"] - x["ba"] for x, y in zip(a, b, strict=True)])),
                "interval_95": paired_ba_interval(a, b, sorted(labels), np.random.default_rng(seed), draws),
            }
            if record["primary"]:
                record["interval_975"] = paired_interval_975(a, b, sorted(labels), seed, draws)
            contrasts[f"{branch} - {baseline}"] = record
        result[task] = {"fold_manifest": folds, "models": models, "contrasts": contrasts}
        write_json(OUT / "ablation.json", result)


def diagnostic_cohorts(raw_estimators=None):
    pd_plan = yaml.safe_load(PD_CONFIG.read_text())
    raw, cache = (ROOT / pd_plan["paths"][key] for key in ("raw", "cache"))
    labels = split_labels(raw, cache)
    epoch = pd.read_parquet(cache / "epoch_meta.parquet")
    for subject, covariance, _ in iter_subject_covariances(cache, labels, epoch, pd_plan):
        with np.load(cache / f"{subject}_cov.npz") as data:
            shrinkage = data["shrinkage"]
        starts = epoch.loc[(epoch.subject == subject) & ~epoch.rejected, "start_s"].to_numpy()
        yield ("ds004584", subject, ("HC", "PD")[labels[subject]], list(pd_plan["bands"]),
               covariance, shrinkage, starts)

    prep = yaml.safe_load((ROOT / "config/phase1_p1_4.yaml").read_text())["preprocessing"]
    raw = ROOT / prep["raw_root"]
    people = pd.read_csv(raw / "participants.tsv", sep="\t")
    rate = prep["sampling_rate_hz"]
    samples = rate * 4
    filters = [butter(4, bounds, btype="bandpass", fs=rate, output="sos")
               for bounds in prep["bands_hz"].values()]
    for subject, group in zip(people.participant_id, people.Group, strict=True):
        path = raw / subject / "eeg" / f"{subject}_task-{prep['task']}_eeg.set"
        recording = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
        if recording.info["sfreq"] != rate:
            recording.resample(rate, npad="auto", verbose="ERROR")
        data = recording.get_data(picks=prep["channels"])[:, round(prep["settling_seconds"] * rate):]
        count = data.shape[1] // samples
        covariance, shrinkage = [], []
        scm, oas = [], []
        for filt in filters:
            band = sosfiltfilt(filt, data, axis=-1)
            estimates = [LedoitWolf().fit(band[:, i*samples:(i+1)*samples].T) for i in range(count)]
            if raw_estimators is not None:
                selected = evenly_spaced(np.arange(count), 10)
                windows = [band[:, i*samples:(i+1)*samples].T for i in selected]
                scm.append([empirical_covariance(window) for window in windows])
                oas.append([OAS().fit(window).covariance_ for window in windows])
            covariance.append([fit.covariance_ for fit in estimates])
            shrinkage.append([fit.shrinkage_ for fit in estimates])
        if raw_estimators is not None:
            raw_estimators[subject] = np.asarray(scm), np.asarray(oas)
        yield ("ds004504", subject, {"A": "AD", "F": "FTD", "C": "HC"}[group],
               list(prep["bands_hz"]), np.asarray(covariance), np.asarray(shrinkage),
               prep["settling_seconds"] + np.arange(count) * 4)


def quantiles(values):
    return dict(zip(("min", "p05", "median", "p95", "max"),
                    np.quantile(values, (0, 0.05, 0.5, 0.95, 1)).tolist()))


def run_diagnostics(_config):
    groups = defaultdict(lambda: {"subjects": {}, "band_records": defaultdict(list)})
    for dataset, subject, label, bands, covariance, shrinkage, _ in diagnostic_cohorts():
        group = groups[dataset, label]
        group["subjects"][subject] = covariance.shape[1]
        eig = np.linalg.eigvalsh(covariance)
        for name, lam, eig_band in zip(bands, shrinkage, eig, strict=True):
            group["band_records"][name].append(np.stack((lam, eig_band[:, -1] / eig_band[:, 0],
                                                         eig_band[:, 0])))
    result = {}
    for (dataset, label), record in groups.items():
        counts = list(record["subjects"].values())
        bands = {}
        for band, records in record["band_records"].items():
            bands[band] = {name: quantiles(values) for name, values in
                           zip(("shrinkage", "condition_number", "smallest_eigenvalue"),
                               np.concatenate(records, axis=1), strict=True)}
        result.setdefault(dataset, {})[label] = {
            "subject_epochs": record["subjects"], "epoch_distribution": quantiles(counts),
            "threshold_counts": {str(n): sum(count >= n for count in counts) for n in (20, 40, 80)},
            "bands": bands,
        }
    write_json(OUT / "diagnostics.json", result)


def reliability(partitions):
    if len(partitions) < 2:
        return None
    first, second = np.moveaxis(np.stack(list(partitions.values())), 1, 0)
    refs, _ = fit_features(np.concatenate((first, second)))
    a, b = (tangent_features(values, refs) for values in (first, second))
    icc = [icc_absolute_agreement(np.column_stack((x, y))) for x, y in zip(a.T, b.T, strict=True)]
    n = len(a)
    similarity = np.corrcoef(a, b)[:n, n:]
    same = float(np.mean(np.diag(similarity)))
    different = float(np.mean(similarity[~np.eye(n, dtype=bool)]))
    return {"median_icc_a1": float(np.nanmedian(icc)), "same_person": same,
            "different_people": different, "identifiability": same - different}


def run_epoch_curve(config):
    require_replay()
    levels = (5, 10, 20, 40, "all")
    features = defaultdict(lambda: defaultdict(dict))
    coverage = defaultdict(dict)
    split_means = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    groups = defaultdict(dict)
    for dataset, subject, label, _, covariance, _, starts in diagnostic_cohorts():
        groups[dataset][subject] = label
        n = covariance.shape[1]
        for level in levels:
            count = n if level == "all" else level
            if count > n:
                continue
            selected = evenly_spaced(np.arange(n), count)
            values = covariance[:, selected]
            features[dataset][level][subject] = subject_means(values)
            coverage[dataset].setdefault(str(level), {})[subject] = {
                "seconds_used": count * 4, "start_s": float(starts[selected[0]]),
                "end_s": float(starts[selected[-1]] + 4),
            }
            half = count // 2
            for name, a, b in (("time", values[:, :half], values[:, half:]),
                               ("alternating", values[:, ::2], values[:, 1::2])):
                split_means[dataset][level][name][subject] = [subject_means(a), subject_means(b)]

    ad_lock = read_json(ROOT / "results/ds004504_b0_b2_dispersion.json")
    pd_folds = read_json(ROOT / "manifests/pd_ds004584_splits.json")["folds"]
    result = {}
    for task, dataset, names, folds in (
        ("PD/HC", "ds004584", ("HC", "PD"), pd_folds),
        ("AD/FTD/HC", "ds004504", ("AD", "FTD", "HC"), ad_lock["AD/FTD/HC"]["fold_manifest"]),
        ("AD/FTD", "ds004504", ("AD", "FTD"), ad_lock["AD/FTD"]["fold_manifest"]),
    ):
        classes = tuple(range(len(names)))
        full = {key: names.index(group) for key, group in groups[dataset].items() if group in names}
        if dataset == "ds004584":
            raw = ROOT / "data/raw/ds004584"
            age, gender = "AGE", "GENDER"
        else:
            raw = ROOT / "data/01_raw/ds004504"
            age, gender = "Age", "Gender"
        demographics = pd.read_csv(raw / "participants.tsv", sep="\t").set_index("participant_id")

        def eligible(level):
            return {key: y for key, y in full.items() if key in features[dataset][level]}

        def cohort_summary(ids):
            frame = demographics.loc[list(ids)]
            return {"n_by_class": {name: sum(full[key] == i for key in ids)
                                     for i, name in enumerate(names)},
                    "age": quantiles(frame[age].dropna()) if frame[age].notna().any() else None,
                    "gender": frame[gender].dropna().value_counts().to_dict(),
                    "valid_epochs": quantiles([coverage[dataset]["all"][key]["seconds_used"] // 4
                                                for key in ids]) if ids else None}

        def usable(labels):
            restricted = clean_folds(folds, labels)
            groups_required = set(classes)
            for fold in restricted:
                partitions = [fold["train"], fold["test"]]
                partitions.extend(inner[side] for inner in fold["inner"] for side in ("train", "test"))
                if any({labels[key] for key in ids} != groups_required for ids in partitions):
                    return None
            return restricted

        maximum = next((level for level in (40, 20)
                        if all(Counter(eligible(level).values())[i] >= 20 for i in classes)
                        and usable(eligible(level)) is not None), None)
        record = {"common_E_max": maximum, "primary": {}, "secondary": {}}
        if maximum is not None:
            common = eligible(maximum)
            record["retained"] = cohort_summary(common)
            record["excluded"] = cohort_summary(sorted(set(full) - set(common)))
        for analysis in ("primary", "secondary"):
            if analysis == "primary" and maximum is None:
                continue
            for level in levels:
                if analysis == "primary" and level != "all" and level > maximum:
                    continue
                labels = common if analysis == "primary" else eligible(level)
                filtered = usable(labels)
                entry = {"subjects": cohort_summary(labels), "fold_manifest": filtered,
                         "coverage": {key: coverage[dataset][str(level)][key] for key in labels}}
                if filtered is not None:
                    rows = evaluate(features[dataset][level], labels, filtered, config["classification_C"],
                                    config["seed"], diagnostics=True, classes=classes)
                    for row in rows:
                        row["metrics"] = fold_metrics(row, classes)
                    entry["folds"] = rows
                entry["reliability"] = {
                    method: reliability({key: parts[key] for key in labels})
                    for method, parts in split_means[dataset][level].items()}
                record[analysis][str(level)] = entry
        result[task] = record
        write_json(OUT / "epoch_curve.json", result)
        print(f"{task} epoch curve complete", flush=True)


def pd_raw_scm_check():
    plan = yaml.safe_load(PD_CONFIG.read_text())
    raw, cache = (ROOT / plan["paths"][key] for key in ("raw", "cache"))
    canonical = read_json(ROOT / "config/canonical_channels.json")
    labels = split_labels(raw, cache)
    audited = {row["subject"]: row for row in read_json(cache / "audit_pass.json")}
    results = {}
    for key in sorted(labels)[:3]:
        row = audited[key]
        path = raw / row["path"]
        _, _, events = sidecars(path)
        _, projected, _, _, _ = preprocess(read_recording(raw, path), canonical, row["reference"],
                                           events, plan["preproc"], zero_sum_basis(), row["source_names"])
        with np.load(cache / f"{key}_cov.npz") as data:
            positions = np.flatnonzero(np.isin(data["epoch_indices"], data["fixed_epoch_indices"]))[:2]
            lw = data["covariances"][:, positions]
            shrinkage = data["shrinkage"][:, positions]
            indices = data["epoch_indices"][positions]
        reconstructed, _, _ = recover_covariances(lw, shrinkage)
        rate = plan["preproc"]["fs_target"]
        n = rate * 4
        reference = []
        for low, high in plan["bands"].values():
            band = mne.filter.filter_data(projected, rate, low, high, phase="zero", verbose=False)
            reference.append([empirical_covariance(band[:, i*n:(i+1)*n].T) for i in indices])
        reference = np.asarray(reference)
        np.testing.assert_allclose(reconstructed, reference, rtol=1e-10, atol=1e-24)
        results[key] = {"epoch_indices": indices.tolist(),
                        "max_abs_error": float(np.max(np.abs(reconstructed - reference)))}
    return results


def recover_covariances(lw, shrinkage):
    if np.any(shrinkage >= 1 - 1e-6):
        raise ValueError("LW shrinkage is too close to one for inversion")
    if np.any(shrinkage > 0.5):
        raise ValueError("Estimator comparison includes epochs with LW shrinkage above 0.5")
    lam = shrinkage[..., None, None]
    d = lw.shape[-1]
    mu = np.trace(lw, axis1=-2, axis2=-1) / d
    target = mu[..., None, None] * np.eye(d)
    scm = (lw - lam * target) / (1 - lam)
    conditions = check_covariances(scm, 1e-10)
    if np.any(conditions >= 1e8):
        raise ValueError("Estimator comparison includes ill-conditioned reconstructed SCM")
    error = float(np.max(np.abs((1 - lam) * scm + lam * target - lw)))
    if error > 1e-10:
        raise ValueError("LW reconstruction error exceeds tolerance")
    alpha = np.square(scm).mean(axis=(-2, -1))
    denominator = 1001 * (alpha - np.square(mu) / d)
    numerator = alpha + np.square(mu)
    ratio = np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator != 0)
    weight = np.minimum(ratio, 1)[..., None, None]
    return scm, (1 - weight) * scm + weight * target, error


def estimator_inputs():
    fixed_covariances = defaultdict(dict)
    shrinkages = defaultdict(dict)
    pd_plan = yaml.safe_load(PD_CONFIG.read_text())
    cache = ROOT / pd_plan["paths"]["cache"]
    direct = {}
    for dataset, key, _, _, covariance, shrinkage, _ in diagnostic_cohorts(direct):
        if dataset == "ds004584":
            with np.load(cache / f"{key}_cov.npz") as data:
                selected = np.flatnonzero(np.isin(data["epoch_indices"], data["fixed_epoch_indices"]))
        else:
            selected = evenly_spaced(np.arange(covariance.shape[1]), 10)
        fixed_covariances[dataset][key] = covariance[:, selected]
        shrinkages[dataset][key] = shrinkage[:, selected]
    return fixed_covariances, shrinkages, direct


def l0_covariances():
    """Obtain empirical epoch variances in the same windows as B0."""
    covariance, shrinkage, ad_direct = estimator_inputs()
    pd = {key: recover_covariances(lw, shrinkage["ds004584"][key])[0]
          for key, lw in covariance["ds004584"].items()}
    ad = {key: scm for key, (scm, _) in ad_direct.items()}
    return {True: pd, False: ad}


def run_estimators(config):
    require_replay()
    raw_check = pd_raw_scm_check()
    covariances, shrinkage, direct = estimator_inputs()
    result = {"pd_independent_raw_check": raw_check, "tasks": {}}
    for task, labels, means, epochs, folds, reference, classes in tasks():
        dataset = "ds004584" if classes is None else "ds004504"
        scm_means, oas_means = {}, {}
        distances, subject_distances, scm_condition, lw_condition, errors = [], [], [], [], []
        for key in labels:
            lw = covariances[dataset][key]
            np.testing.assert_array_equal(lw, epochs[key])
            if dataset == "ds004584":
                scm, oas, error = recover_covariances(lw, shrinkage[dataset][key])
            else:
                scm, oas = direct[key]
                check_covariances(scm, 1e-10)
                error = 0.0
            scm_means[key], oas_means[key] = subject_means(scm), subject_means(oas)
            errors.append(error)
            scm_condition.extend(np.linalg.cond(scm).ravel())
            lw_condition.extend(np.linalg.cond(lw).ravel())
            distances.extend(np.linalg.norm(np.log(eigvalsh(x, y))) for x, y in
                             zip(scm.reshape(-1, *scm.shape[-2:]), lw.reshape(-1, *lw.shape[-2:]), strict=True))
            subject_distances.extend(np.linalg.norm(np.log(eigvalsh(x, y))) for x, y in
                                     zip(scm_means[key], means[key], strict=True))
        strengths, seed = config["classification_C"], config["seed"]
        baseline, _ = replay_b0(means, labels, folds, reference, strengths, seed, classes)
        classes = classes or (0, 1)
        models = {"LW/Fréchet/AIRM": baseline}
        for row in baseline:
            row["metrics"] = fold_metrics(row, classes)
        arithmetic = {key: epochs[key].mean(axis=1) for key in labels}
        for name, features in (("SCM", scm_means), ("OAS", oas_means), ("arithmetic", arithmetic)):
            rows = evaluate(features, labels, folds, strengths, seed, diagnostics=True, classes=classes)
            for row in rows:
                row["metrics"] = fold_metrics(row, classes)
            models[name] = rows

        def epoch_tangent(train, test):
            training = np.stack([means[key] for key in train])
            refs = [_riemannian_mean(training[:, band]) for band in range(training.shape[1])]

            def transform(ids):
                return np.stack([np.concatenate([
                    tangent_space(epoch, ref, metric="riemann").mean(axis=0)
                    for epoch, ref in zip(epochs[key], refs, strict=True)]) for key in ids])

            return transform(train), transform(test)

        logged = {key: logm(epochs[key]).mean(axis=1) for key in labels}

        def log_euclidean(train, test):
            center = np.stack([logged[key] for key in train]).mean(axis=0)
            return tuple(np.stack([upper(logged[key] - center).ravel() for key in ids])
                         for ids in (train, test))

        for name, transform in (("T0", epoch_tangent), ("Log-Euclidean", log_euclidean)):
            models[name] = nested_custom(transform, labels, folds, strengths, seed, classes)
        comparisons = {}
        for name, rows in models.items():
            if rows is baseline:
                continue
            comparisons[name] = {
                "delta_ba": float(np.mean([a["ba"] - b["ba"] for a, b in zip(baseline, rows, strict=True)])),
                "interval_95": paired_ba_interval(rows, baseline, sorted(labels),
                                                  np.random.default_rng(seed), config["bootstrap_draws"]),
            }

        def positive(row):
            if "pd_probability" in row:
                p = np.asarray(row["pd_probability"])
                return np.column_stack((1-p, p))
            return np.asarray(row["class_probabilities"])

        result["tasks"][task] = {"fold_manifest": folds, "models": models, "baseline_minus_branch": comparisons,
                                  "condition_scm": quantiles(scm_condition), "condition_lw": quantiles(lw_condition),
                                  "epoch_airm_distance": quantiles(distances),
                                  "subject_airm_distance": quantiles(subject_distances),
                                  "max_lw_reconstruction_error": max(errors),
                                  "max_scm_lw_probability_diff": max(float(np.max(np.abs(positive(a)-positive(b))))
                                     for a, b in zip(baseline, models["SCM"], strict=True))}
        write_json(OUT / "estimator_aggregation.json", result)
        print(f"{task} estimator comparisons complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["replay", "ablation", "refresh-l0", "diagnostics", "epoch-curve", "estimators"])
    args = parser.parse_args()
    with protected_inputs():
        runner = {"replay": run_replay, "ablation": run_ablation,
                  "refresh-l0": lambda config: run_ablation(config, refresh_l0=True),
                  "diagnostics": run_diagnostics,
                  "epoch-curve": run_epoch_curve, "estimators": run_estimators}[args.stage]
        runner(yaml.safe_load((ROOT / "config/fe_p0.yaml").read_text()))

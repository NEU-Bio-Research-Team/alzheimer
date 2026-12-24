#!/usr/bin/env python3
"""Run method-preserving wrappers on the common AD/FTD folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
import hashlib
from importlib.metadata import version
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from scripts.run_fe_p2 import ROOT, frozen, features, ad_covariances, branches, read_json, write_json
from scripts.run_phase2_pd_b2 import assert_snapshot, snapshot

OUT = ROOT / "results/p2_5"
REPORT = ROOT / "reports/p2_5"
CONFIG = ROOT / "config/p2_5.yaml"
SETTINGS = yaml.safe_load(CONFIG.read_text())
PROJECTS = ("cai2026", "lal2024", "mlinaric2026")
LOCKED = ROOT / "results/ds004504_b0_b2_dispersion.json"
LAL_INPUTS = None


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configs():
    from cai2026.config import load_config as cai
    from lal2024.config import load_config as lal
    from mlinaric2026.config import load_config as mlin

    return {key: load(ROOT / key / "config.yaml")
            for key, load in zip(PROJECTS, (cai, lal, mlin), strict=True)}


def split_manifest():
    record = read_json(LOCKED)["AD/FTD"]
    folds = record["fold_manifest"]
    labels = {}
    for row, fold in zip(record["B0"], folds, strict=True):
        assert (row["repeat"], row["fold"], row["test_subjects"]) == (fold["repeat"], fold["fold"], fold["test"])
        for key, y in zip(row["test_subjects"], row["y_true"], strict=True):
            assert key not in labels or labels[key] == y
            labels[key] = y
    assert len(labels) == 59 and sum(labels.values()) == 23
    for fold in folds:
        train, test = set(fold["train"]), set(fold["test"])
        assert not train & test and train | test == set(labels)
        inner_tests = []
        for inner in fold["inner"]:
            a, b = set(inner["train"]), set(inner["test"])
            assert not a & b and a | b == train
            inner_tests.extend(b)
        assert len(inner_tests) == len(set(inner_tests)) == len(train)
    for repeat in range(5):
        held = [k for fold in folds if fold["repeat"] == repeat for k in fold["test"]]
        assert len(held) == len(set(held)) == len(labels)
    return folds, labels, record["B0"]


def verify_source():
    from cai2026.features import load_feature_cache
    from lal2024.features import cache_path, load_cache

    folds, labels, _ = split_manifest()
    cfg = configs()
    versions = {"cai2026": "1.0.9", "lal2024": "1.0.9", "mlinaric2026": "1.0.5"}
    files = {}
    sources = {}
    for name, config in cfg.items():
        dataset = config["dataset"]
        raw = Path(dataset["root"])
        expected_path = Path(dataset["checksum_manifest"])
        expected = dict(line.split()[::-1] for line in expected_path.read_text().splitlines()
                        if line.strip() and not line.startswith("#"))
        participants = raw / dataset.get("participants_file", "participants.tsv")
        metadata = pd.read_csv(participants, sep="\t")
        by_id = dict(zip(metadata.participant_id, metadata.Group.map({"A": 0, "F": 1})))
        assert {k: int(by_id[k]) for k in labels} == labels
        sources[name] = {"version": versions[name], "checksums": {}, "dependencies": {},
                         "participants_sha256": digest(participants), "manifest_sha256": digest(expected_path)}
        for key in sorted(labels):
            rel = f"derivatives/{key}/eeg/{key}_task-eyesclosed_eeg.set"
            path = raw / rel
            if path not in files:
                files[path] = digest(path)
            assert files[path] == expected[rel], (name, key, files[path], expected[rel])
            sources[name]["checksums"][key] = files[path]
            if name == "cai2026":
                rec = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
                for dep in rec.filenames:
                    if dep and Path(dep) != path:
                        sources[name]["dependencies"][str(Path(dep).relative_to(ROOT))] = digest(dep)
    sources["FE"] = {"source": "native raw", "checksums": {}, "dependencies": {},
                     "participants_sha256": digest(ROOT / "data/01_raw/ds004504/participants.tsv")}
    raw_lock = read_json(ROOT / "manifests/cache_lock.json")["raw_inputs"]["ds004504"]
    for key in sorted(labels):
        rel = f"{key}/eeg/{key}_task-eyesclosed_eeg.set"
        path = ROOT / raw_lock["path"] / rel
        val = digest(path)
        assert val == raw_lock["files"][rel]["sha256"]
        sources["FE"]["checksums"][key] = val
        rec = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
        for dep in rec.filenames:
            if dep and Path(dep) != path:
                rel_dep = str(Path(dep).relative_to(ROOT / raw_lock["path"]))
                h = digest(dep)
                assert h == raw_lock["files"][rel_dep]["sha256"]
                sources["FE"]["dependencies"][rel_dep] = h
    cache = load_feature_cache(cfg["cai2026"])
    seen = {str(k): int(y) for k, y in zip(cache["participant_ids"], cache["labels"], strict=True) if y in (0, 1)}
    assert seen == labels
    path = Path(cfg["cai2026"]["paths"]["cache_dir"]) / "subject_features.npz"
    sources["cai2026"]["cache"] = {str(path.relative_to(ROOT)): digest(path)}
    sources["lal2024"]["cache"] = {}
    for spec in SETTINGS["lal"]:
        path = cache_path(cfg["lal2024"], spec["overlap"], spec["feature"])
        cache = load_cache(cfg["lal2024"], spec["overlap"], spec["feature"])
        assert dict(zip(cache["subject"].astype(str), cache["y"].astype(int))) == labels
        sources["lal2024"]["cache"][str(path.relative_to(ROOT))] = digest(path)
    directory = Path(cfg["mlinaric2026"]["paths"]["cache_dir"])
    inventory = pd.read_csv(directory / "manifest.csv")
    assert dict(zip(inventory.subject, inventory.label)) == labels
    from mlinaric2026.cache import protocol_fingerprint
    assert set(inventory.protocol_sha256) == {protocol_fingerprint(cfg["mlinaric2026"])}
    sources["mlinaric2026"]["cache"] = {
        str(path.relative_to(ROOT)): digest(path) for path in
        [directory / "manifest.csv", *(directory / file for file in inventory.cache_file)]}
    derivatives = [sources[name]["checksums"] for name in PROJECTS]
    assert derivatives[0] == derivatives[1] == derivatives[2]
    write_json(OUT / "sources.json", {"sources": sources, "derivative_files_matched": len(derivatives[0]),
                                     "derivative_files_different": [], "derivative_files_missing": []})
    write_json(OUT / "splits.json", {"labels": labels, "folds": folds})


@contextmanager
def guard():
    with frozen():
        fe = read_json(ROOT / "results/fe_p2/manifest.json")["sha256"]
        history = snapshot([path for project in PROJECTS for path in
                            [ROOT / project / "config.yaml", *[p for p in (ROOT / project / "results").glob("*")
                                                               if p.is_file()]]])
        assert_snapshot(fe)
        try:
            yield
        finally:
            assert_snapshot(fe)
            assert_snapshot(history)


def register():
    frozen_paths = [CONFIG, REPORT / "ke_hoach.md", REPORT / "todo_agent.md", LOCKED,
                    *[ROOT / item / "config.yaml" for item in PROJECTS]]
    newly = snapshot(frozen_paths)
    registration = OUT / "registration.json"
    if registration.exists():
        assert_snapshot(read_json(registration)["sha256"])
        return
    versions = read_json(ROOT / "results/fe_p2/registration.json")["versions"].copy()
    for name in ("imbalanced-learn", "xgboost"):
        versions[name] = version(name)
    assert {name: version(name) for name in versions} == versions
    write_json(registration, {"sha256": newly, "versions": versions, "seed": SETTINGS["seed"]})


def pack(fold, labels, scores, **metadata):
    assert set(scores) == set(fold["test"])
    p = np.asarray([scores[key] for key in fold["test"]], dtype=float)
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    return {"repeat": fold["repeat"], "fold": fold["fold"], "test_subjects": fold["test"],
            "y_true": [labels[key] for key in fold["test"]], "p_ftd": p.tolist(),
            "threshold": 0.5, "y_pred": (p >= 0.5).astype(int).tolist(), **metadata}


def mlinaric(workers):
    from pyriemann.geometry.base import logm
    from scripts import run_fe_p1_mlinaric as original

    folds, labels, _ = split_manifest()
    cfg = configs()["mlinaric2026"]
    original.SETTINGS = cfg
    original.MATRICES, y, original.SUBJECTS = original.stack._load_candidates(cfg)
    assert dict(zip(original.SUBJECTS, y, strict=True)) == labels
    seed = cfg["evaluation"]["random_state"]
    plans = [dict(protocol="project_5x5", index=i, repeat=fold["repeat"], held=fold["test"],
                  labels=labels, seed=seed+i, kinds=["original"]) for i, fold in enumerate(folds)]
    original.LOGGED = {name: logm(matrix) for name, matrix in original.MATRICES.items()}
    # Check the equivalent implementation on this benchmark's first split.
    verification = OUT / "mlinaric_backend_check.json"
    if not verification.exists():
        from scripts.fe_p1_fast_stack import fgmdm, distinctiveness
        subjects = original.SUBJECTS
        test = np.isin(subjects, plans[0]["held"])
        weights = original.stack.subject_sample_weights(subjects[~test])
        checks = {}
        for name, matrix in original.MATRICES.items():
            logged = original.LOGGED[name]
            ref = original.stack.fgmdm_fit_predict(matrix[~test], y[~test], subjects[~test], matrix[test],
                                                   "logeuclid", cfg["evaluation"]["spd_floor_relative"])
            alt = fgmdm(logged[~test], y[~test], weights, logged[test], cfg["evaluation"]["spd_floor_relative"])
            d = original.stack.class_distinctiveness(matrix[~test], y[~test], subjects[~test], "logeuclid")
            np.testing.assert_allclose(d, distinctiveness(logged[~test], y[~test], weights), atol=1e-7, rtol=0)
            np.testing.assert_allclose(ref, alt, atol=1e-7, rtol=0)
            checks[name] = float(np.max(np.abs(ref - alt)))
        write_json(verification, checks)
    output = OUT / "mlinaric"
    output.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(original.outer_fold, plan): plan["index"] for plan in plans
                if not (output / f"{plan['index']:02}.json").exists()}
        for result in as_completed(jobs):
            i = jobs[result]
            item = result.result()
            assert item["train"] == sorted(folds[i]["train"])
            predictions = item["predictions"]["original"]
            assert all(labels[r["subject"]] == r["y_true"] for r in predictions)
            write_json(output / f"{i:02}.json", pack(folds[i], labels,
                       {r["subject"]: r["p_ftd"] for r in predictions},
                       inner_test=item["inner_test"], train_prior=item["training_prior"],
                       features=predictions[0]["features"], seed=plans[i]["seed"]))
            print(f"Mlinarič fold {i} complete", flush=True)


def cai():
    from cai2026.features import load_feature_cache, flatten_feature_groups
    from cai2026 import ml
    from imblearn.over_sampling import SMOTE

    folds, labels, _ = split_manifest()
    cfg = configs()["cai2026"]
    settings = cfg["machine_learning"]
    spec = SETTINGS["cai"]
    cache = load_feature_cache(cfg)
    x = flatten_feature_groups(cache)[0][spec["group"]]
    index = {key: i for i, key in enumerate(cache["participant_ids"])}
    result = []
    for i, split in enumerate(folds):
        seed = settings["random_state"] + i
        a, b = ([index[k] for k in split[role]] for role in ("train", "test"))
        y = np.asarray([labels[k] for k in split["train"]])
        scaler = StandardScaler().fit(x[a])
        balanced, yb = SMOTE(random_state=seed, k_neighbors=settings["smote_k_neighbors"]).fit_resample(
            scaler.transform(x[a]), y)
        test = scaler.transform(x[b])
        candidate = ml._candidate_mask(balanced, yb, settings["paper_style_global_prefilter_p"])
        a, b, selected, _ = ml._lasso_transform(balanced[:, candidate], test[:, candidate], yb, cfg, seed)
        model = ml._classifier(spec["classifier"], cfg, seed).fit(a, yb)
        positive = int(np.flatnonzero(model.classes_ == 1)[0])
        result.append(pack(split, labels, dict(zip(split["test"], model.predict_proba(b)[:, positive], strict=True)),
                           n_features=int(selected.sum()), candidate_features=int(candidate.sum()), seed=seed))
    write_json(OUT / "cai.json", result)


def lal_fold(fold, labels):
    from lal2024.evaluation import make_training_pipeline, aggregate_subject_probabilities

    def fit(spec, cache, train, test, seed):
        x, y, subjects = (cache[k] for k in ("X", "y", "subject"))
        a, b = np.isin(subjects, train), np.isin(subjects, test)
        assert not np.any(a & b)
        pipe = make_training_pipeline(spec["classifier"], settings, seed)
        pipe.fit(x[a], y[a])
        positive = int(np.flatnonzero(pipe.classes_ == 1)[0])
        result = aggregate_subject_probabilities(y[b], pipe.predict_proba(x[b])[:, positive], subjects[b])
        assert all(labels[row.subject] == row.y_true for row in result.itertuples())
        return dict(zip(result.subject, result.p_ftd, strict=True))

    settings, matrices = LAL_INPUTS
    seed = settings["evaluation"]["seeds"][fold["repeat"]]
    scores = []
    for spec, cache in zip(SETTINGS["lal"], matrices, strict=True):
        aucs = []
        for i, inner in enumerate(fold["inner"]):
            p = fit(spec, cache, inner["train"], inner["test"], seed * 100 + i)
            aucs.append(float(roc_auc_score([labels[k] for k in inner["test"]], [p[k] for k in inner["test"]])))
        scores.append(aucs)
    winner = int(np.argmax(np.mean(scores, axis=1)))
    spec = SETTINGS["lal"][winner]
    p = fit(spec, matrices[winner], fold["train"], fold["test"], seed)
    return pack(fold, labels, p, candidate=spec, inner_auc=scores, seed=seed)


def lal(workers, start=0, stop=None, directory="lal"):
    from lal2024.features import load_cache

    global LAL_INPUTS
    folds, labels, _ = split_manifest()
    settings = deepcopy(configs()["lal2024"])
    for spec in SETTINGS["lal"]:
        settings["classifiers"][spec["classifier"]]["n_jobs"] = 1
    LAL_INPUTS = settings, [load_cache(settings, spec["overlap"], spec["feature"]) for spec in SETTINGS["lal"]]
    output = OUT / directory
    output.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(lal_fold, fold, labels): i for i, fold in enumerate(folds)
                if start <= i < (stop if stop is not None else len(folds))
                and not (OUT / "lal" / f"{i:02}.json").exists()
                and not (output / f"{i:02}.json").exists()}
        for future in as_completed(jobs):
            i = jobs[future]
            write_json(output / f"{i:02}.json", future.result())
            print(f"Lal fold {i} complete", flush=True)


def fe():
    folds, labels, b0 = split_manifest()
    historical = read_json(ROOT / "results/fe_p2/fold_predictions.json")
    assert read_json(ROOT / "results/fe_p2/fold_manifest.json")["AD/FTD"]["folds"] == folds
    candidates = SETTINGS["fe_candidates"]
    history = [historical[f"AD/FTD|{mode}|{branch}"]["log_loss"] for mode, branch in candidates]
    grid = yaml.safe_load((ROOT / "config/fe_p2.yaml").read_text())["classification_grid"]
    selections = []
    for i, fold in enumerate(folds):
        losses = {}
        for j, rows in enumerate(history):
            row = rows[i]
            assert row["test_subjects"] == fold["test"] and row["y_true"] == [labels[k] for k in fold["test"]]
            losses[j] = row["inner_mean_log_loss"]
        _, c, j = min((losses[j][str(c)], c, j) for j in range(len(candidates)) for c in grid)
        assert c == history[j][i]["C"]
        selections.append((j, c, losses))
    ad, _ = ad_covariances(sorted(labels))
    all_features = {}
    for mode in sorted({candidates[j][0] for j, _, _ in selections}):
        lw, scm = ({key: pair[index] for key, pair in ad[mode].items()} for index in (0, 1))
        for branch, values in branches(lw, scm, False, False).items():
            all_features[mode, branch] = values
    reference, adaptive = [], []
    for i, (fold, old, selection) in enumerate(zip(folds, b0, selections, strict=True)):
        j, c, losses = selection
        mode, branch = candidates[j]
        reference.append(pack(fold, labels, dict(zip(fold["test"], np.asarray(old["class_probabilities"])[:, 1])),
                              C=old["C"], source="locked B0"))
        geometry, values = all_features[mode, branch]
        x, z = features(values, geometry, fold["train"], fold["test"])
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000,
                                  random_state=SETTINGS["seed"]).fit(x, [labels[k] for k in fold["train"]])
        score = model.predict_proba(z)[:, 1]
        expected = np.asarray(history[j][i]["class_probabilities"])[:, 1]
        np.testing.assert_allclose(score, expected, atol=1e-10, rtol=0)
        adaptive.append(pack(fold, labels, dict(zip(fold["test"], score, strict=True)),
                             branch=f"{mode}/{branch}", C=c,
                             inner_mean_log_loss={f"{m}/{b}": losses[k] for k, (m, b) in enumerate(candidates)},
                             refit_max_diff=float(np.max(np.abs(score-expected)))))
    write_json(OUT / "b0.json", reference)
    write_json(OUT / "fe_nested.json", adaptive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "cai", "lal", "fe", "mlinaric"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--directory", choices=("lal", "lal_shard"), default="lal")
    args = parser.parse_args()
    with guard():
        register()
        if args.stage == "verify":
            verify_source()
        else:
            registration = read_json(OUT / "registration.json")
            assert_snapshot(registration["sha256"])
            files = read_json(OUT / "sources.json")["sources"]
            for source in files.values():
                for filename, expected in source.get("cache", {}).items():
                    assert digest(ROOT / filename) == expected
            methods = {"cai": cai, "fe": fe, "lal": lambda: lal(args.workers, args.start, args.stop, args.directory),
                       "mlinaric": lambda: mlinaric(args.workers)}
            methods[args.stage]()

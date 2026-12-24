#!/usr/bin/env python3
"""Evaluate original and class-balanced Mlinarič stack on locked FE-P1 protocols."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from time import monotonic

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
import yaml

from mlinaric2026 import evaluation as stack
from mlinaric2026.config import load_config
from scripts.run_fe_p1 import ROOT, OUT, CONFIG, guard, register, read_json, write_json
from scripts.run_phase2_pd_b2 import assert_snapshot, snapshot

DIR = OUT / "mlinaric"
PROJECT = ROOT / "mlinaric2026"
SETTINGS = None
MATRICES = None
SUBJECTS = None
LOGGED = None


@contextmanager
def original_outputs():
    frozen = snapshot([*PROJECT.joinpath("results").glob("*"), PROJECT / "config.yaml"])
    try:
        yield
    finally:
        assert_snapshot(frozen)


def meta_weights(y, subjects, balanced):
    weights = stack.subject_sample_weights(subjects)
    if balanced:
        for label in (0, 1):
            mask = y == label
            weights[mask] *= len(y) / (2 * weights[mask].sum())
    return weights


def balanced_wrapper(x, y, subjects, settings, seed):
    folds = stack.subject_stratified_folds(y, subjects, settings["evaluation"]["inner_folds"], seed)
    required = settings["evaluation"]["selection_min_improvement"]
    selected, remaining, best = [], list(range(x.shape[1])), -np.inf
    while remaining:
        ranked = []
        for candidate in remaining:
            columns = selected + [candidate]
            subject_scores = []
            for index, (train, test) in enumerate(folds):
                model = stack._logistic(settings, seed + index)
                model.fit(x[train][:, columns], y[train], sample_weight=meta_weights(y[train], subjects[train], True))
                probability = model.predict_proba(x[test][:, columns])[:, 1]
                subject_scores.append(stack.aggregate_subject_probabilities(y[test], probability, subjects[test]))
            truth = np.concatenate([rows.y_true for rows in subject_scores])
            scores = np.concatenate([rows.p_ftd for rows in subject_scores])
            ranked.append((float(roc_auc_score(truth, scores)), candidate))
        score, candidate = max(ranked, key=lambda item: (item[0], -item[1]))
        if selected and score <= best + required:
            break
        selected.append(candidate)
        remaining.remove(candidate)
        best = score
    return selected


def outer_fold(plan):
    """Fit base models once for each outer fold, then compare meta learners."""
    settings, matrices, subjects = SETTINGS, MATRICES, SUBJECTS
    y = np.asarray([plan["labels"][key] for key in subjects])
    test = np.isin(subjects, plan["held"])
    train = ~test
    train_subject, train_y = subjects[train], y[train]
    geometry = settings["evaluation"]["stacking_distance"]
    floor = float(settings["evaluation"]["spd_floor_relative"])
    n_inner = settings["evaluation"]["inner_folds"]
    seed = plan["seed"]
    keep = int(np.ceil(len(matrices) * settings["evaluation"]["filter_keep_fraction"]))
    if LOGGED is None:
        distinct = {name: stack.class_distinctiveness(matrix[train], train_y, train_subject, geometry)
                    for name, matrix in matrices.items()}
        retained = sorted(distinct, key=lambda name: (-distinct[name], name))[:keep]
        train_meta = np.column_stack([stack.oof_base_predictions(matrices[name][train], train_y,
                                      train_subject, geometry, n_inner, seed, floor) for name in retained])
        test_meta = np.column_stack([stack.fgmdm_fit_predict(matrices[name][train], train_y, train_subject,
                                     matrices[name][test], geometry, floor) for name in retained])
    else:
        from scripts.fe_p1_fast_stack import distinctiveness, fgmdm
        weights = stack.subject_sample_weights(train_subject)
        distinct = {name: distinctiveness(logs[train], train_y, weights) for name, logs in LOGGED.items()}
        retained = sorted(distinct, key=lambda name: (-distinct[name], name))[:keep]
        train_meta = np.empty((len(train_y), keep))
        test_meta = np.empty((test.sum(), keep))
        inner_folds = stack.subject_stratified_folds(train_y, train_subject, n_inner, seed)
        for i, name in enumerate(retained):
            logs = LOGGED[name][train]
            for inner_train, inner_test in inner_folds:
                train_meta[inner_test, i] = fgmdm(
                    logs[inner_train], train_y[inner_train], stack.subject_sample_weights(train_subject[inner_train]),
                    logs[inner_test], floor)
            test_meta[:, i] = fgmdm(logs, train_y, weights, LOGGED[name][test], floor)
    output = {}
    for kind in plan["kinds"]:
        balanced = kind == "balanced"
        columns = (balanced_wrapper(train_meta, train_y, train_subject, settings, seed) if balanced else
                   stack.greedy_forward_selection(train_meta, train_y, train_subject, settings, seed)[0])
        meta = stack._logistic(settings, seed)
        meta.fit(train_meta[:, columns], train_y, sample_weight=meta_weights(train_y, train_subject, balanced))
        probability = meta.predict_proba(test_meta[:, columns])[:, 1]
        rows = stack.aggregate_subject_probabilities(y[test], probability, subjects[test])
        output[kind] = rows.to_dict("records")
        for row in output[kind]:
            row["features"] = [retained[i] for i in columns]
    inner = stack.subject_stratified_folds(train_y, train_subject, n_inner, seed)
    return {**plan, "backend": "cached-logeuclid" if LOGGED is not None else "reference", "predictions": output, "training_prior": float(np.average(
        train_y, weights=meta_weights(train_y, train_subject, False))),
        "train": sorted(set(train_subject)), "inner_test": [
            sorted(set(train_subject[validation])) for _, validation in inner]}


def intercept_only(labels):
    y = np.asarray(list(labels.values()))
    native = (y.sum() - y) / (len(y) - 1)
    return {"native_auc": float(roc_auc_score(y, native)), "balanced_auc": float(roc_auc_score(y, y*0 + 0.5)),
            "predictions": [{"subject": key, "y_true": int(label), "native": float(score), "balanced": 0.5}
                            for (key, label), score in zip(labels.items(), native, strict=True)]}


def make_loso(labels, name, seed):
    return [dict(protocol=name, index=i, repeat=0, held=[key], labels=labels,
                 seed=seed+i, kinds=["original", "balanced"]) for i, key in enumerate(labels)]


def summarize(name, rows):
    kinds = rows[0]["kinds"]
    result = {}
    for kind in kinds:
        summaries = []
        for repeat in sorted({row["repeat"] for row in rows}):
            predictions = [prediction for row in rows if row["repeat"] == repeat
                           for prediction in row["predictions"][kind]]
            assert len({p["subject"] for p in predictions}) == len(predictions) == 59
            summary = stack.binary_metrics(np.asarray([p["y_true"] for p in predictions]),
                                           np.asarray([p["p_ftd"] for p in predictions]))
            summaries.append(summary)
        result[kind] = {"repeats": summaries, "mean_auc": float(np.mean([s["roc_auc"] for s in summaries]))}
    write_json(DIR / f"{name}_summary.json", result)
    return result


def run_protocol(name, plan, pool):
    destination = DIR / name
    destination.mkdir(parents=True, exist_ok=True)
    protocol = destination / "plan.json"
    if protocol.exists():
        assert read_json(protocol) == plan
    else:
        write_json(protocol, plan)
    rows = {}
    pending = []
    for fold in plan:
        path = destination / f"fold_{fold['index']:03}.json"
        if path.exists():
            rows[fold["index"]] = read_json(path)
        else:
            pending.append(fold)
    from concurrent.futures import as_completed
    pending_futures = [pool.submit(outer_fold, fold) for fold in pending]
    for future in as_completed(pending_futures):
        row = future.result()
        write_json(destination / f"fold_{row['index']:03}.json", row)
        rows[row["index"]] = row
        print(name, f"{len(rows)}/{len(plan)}", flush=True)
    return summarize(name, list(rows.values()))


def null_summary(permutations):
    kinds = ("original", "balanced")
    output = {}
    arrays = []
    for kind in kinds:
        x = np.asarray([row[kind]["mean_auc"] for row in permutations])
        arrays.append(x)
        output[kind] = {"aucs": x.tolist(), "mean": float(x.mean()),
                        "median": float(np.median(x)), "quantiles": np.quantile(x, [.025, .975]).tolist(),
                        "mcse": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None}
    delta = arrays[1] - arrays[0]
    output["paired_balanced_minus_original"] = {
        "mean": float(delta.mean()), "quantiles": np.quantile(delta, [.025, .975]).tolist(),
        "mcse": float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else None,
    }
    return output


def run(args):
    global SETTINGS, MATRICES, SUBJECTS, LOGGED
    config = yaml.safe_load(CONFIG.read_text())
    SETTINGS = load_config(PROJECT / "config.yaml")
    MATRICES, y, SUBJECTS = stack._load_candidates(SETTINGS)
    labels = dict(sorted((str(key), int(y[SUBJECTS == key][0])) for key in np.unique(SUBJECTS)))
    ids = np.asarray(list(labels))
    target = np.asarray(list(labels.values()))
    seed = SETTINGS["evaluation"]["random_state"]
    intercept = intercept_only(labels)
    assert intercept["native_auc"] == 0 and intercept["balanced_auc"] == 0.5
    write_json(DIR / "intercept_only.json", intercept)
    if args.fast:
        from pyriemann.geometry.base import logm
        from scripts.fe_p1_fast_stack import distinctiveness, fgmdm
        assert SETTINGS["evaluation"]["stacking_distance"] == "logeuclid"
        LOGGED = {name: logm(matrix) for name, matrix in MATRICES.items()}
        examples = {}
        test = SUBJECTS == ids[0]
        weights = stack.subject_sample_weights(SUBJECTS[~test])
        floor = SETTINGS["evaluation"]["spd_floor_relative"]
        for name in MATRICES:
            matrix, logged = MATRICES[name], LOGGED[name]
            a = stack.fgmdm_fit_predict(matrix[~test], y[~test], SUBJECTS[~test], matrix[test], "logeuclid", floor)
            b = fgmdm(logged[~test], y[~test], weights, logged[test], floor)
            d1 = stack.class_distinctiveness(matrix[~test], y[~test], SUBJECTS[~test], "logeuclid")
            d2 = distinctiveness(logged[~test], y[~test], weights)
            np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)
            np.testing.assert_allclose(d1, d2, atol=1e-7, rtol=0)
            examples[name] = {"max_probability_difference": float(np.max(np.abs(a - b))),
                              "distinctiveness_difference": abs(d1-d2)}
        write_json(DIR / "fast_path_verification.json", examples)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.protocol in ("true", "all"):
            stratified = RepeatedStratifiedKFold(n_repeats=config["mlinaric"]["repeats"],
                                                n_splits=config["mlinaric"]["folds"], random_state=seed)
            plans = [dict(protocol="stratified", repeat=i//config["mlinaric"]["folds"], index=i,
                          held=ids[test].tolist(), labels=labels, seed=seed+i, kinds=["original"])
                     for i, (_, test) in enumerate(stratified.split(ids, target))]
            run_protocol("loso", make_loso(labels, "loso", seed), pool)
            run_protocol("stratified", plans, pool)
        if args.protocol in ("null", "all"):
            rng = np.random.default_rng(config["seed"])
            def permutation(index):
                shuffled = dict(zip(ids.tolist(), rng.permutation(target).tolist(), strict=True))
                name = f"null_{index:03}"
                return run_protocol(name, make_loso(shuffled, name, seed), pool)

            start = monotonic()
            pilot = permutation(0)
            elapsed = monotonic() - start
            plan_path = DIR / "null_design.json"
            if not plan_path.exists():
                # Allocation is based on elapsed time only, never on pilot AUC.
                count = max(3, min(20, 1 + int(600 / max(elapsed, 1))))
                write_json(plan_path, {"pilot_seconds": elapsed, "pilot_included": True, "permutations": count,
                                       "seed": config["seed"], "workers": args.workers})
            count = read_json(plan_path)["permutations"]
            results = [pilot]
            for i in range(1, count):
                results.append(permutation(i))
                write_json(DIR / "null_summary.json", null_summary(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=("true", "null", "all"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fast", action="store_true", help="Use the verified cached Log-Euclidean calculation")
    args = parser.parse_args()
    with guard(), original_outputs():
        register()
        run(args)

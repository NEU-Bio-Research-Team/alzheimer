"""Verify historical comparators and evaluate the published Lal configuration."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.run_p2_5 import ROOT, OUT as P25, configs, guard, pack, split_manifest, read_json, write_json, digest
from scripts.run_phase2_pd_b2 import snapshot, assert_snapshot

OUT = ROOT / "results/p2_6"
REPORT = ROOT / "reports/p2_6"
CACHE = None
LAL = None


def history(labels):
    from cai2026.config import analysis_hash, protocol_hash
    from cai2026.features import load_feature_cache

    config = configs()["cai2026"]
    cache = load_feature_cache(config)
    assert str(cache["protocol_sha256"]) == protocol_hash(config)
    assert cache["channels"].tolist() == config["signal"]["channels"]
    assert {str(k): int(y) for k, y in zip(cache["participant_ids"], cache["labels"]) if y in (0, 1)} == labels
    cai = {}
    for method in ("paper_style", "audited"):
        directory = ROOT / "cai2026/results"
        summary = pd.read_csv(directory / f"{method}_summary_metrics.csv")
        row = summary.query("feature_group == 'graph' and strategy == 'lasso' and classifier == 'gnb'").iloc[0]
        assert row.analysis_sha256 == analysis_hash(config)
        predictions = pd.read_csv(directory / f"{method}_oof_predictions.csv")
        selected = predictions.query("feature_group == 'graph' and strategy == 'lasso' and classifier == 'gnb'")
        assert len(selected) == 59 and dict(zip(selected.participant_id, selected.y_true)) == labels
        assert abs(roc_auc_score(selected.y_true, selected.p_ftd) - row.roc_auc) < 1e-14
        matrix = np.asarray(read_json_string(row.confusion_matrix))
        truth, guess = selected.y_true.to_numpy(), selected.y_pred.to_numpy()
        np.testing.assert_array_equal(matrix, [[np.sum((truth == a) & (guess == b)) for b in (0, 1)] for a in (0, 1)])
        recall = matrix.diagonal()/matrix.sum(axis=1)
        cai[method] = {"auc": float(row.roc_auc), "ba": float(recall.mean()),
                       "specificity": float(recall[0]), "sensitivity": float(recall[1]),
                       "confusion": matrix.tolist(), "analysis_sha256": row.analysis_sha256}
    pred = pd.read_csv(ROOT / "lal2024/results/subject_predictions.csv")
    runs = []
    for spec in ("dfa/extra_trees", "hfd/rf"):
        feature, clf = spec.split("/")
        selected = pred[(pred.feature == feature) & (pred.classifier == clf) & (pred.overlap == .5)]
        runs.append(selected.set_index(["seed", "subject"]).sort_index())
    a, b = runs
    assert a.index.is_unique and a.index.equals(b.index)
    assert a.y_true.equals(b.y_true)
    diff = np.abs(a.p_ftd.to_numpy() - b.p_ftd.to_numpy())
    hist_auc = [float(np.mean([roc_auc_score(r.y_true, r.p_ftd) for _, r in x.groupby(level=0)])) for x in runs]
    assert np.any(diff > 0) and abs(hist_auc[0]-hist_auc[1]) < 1e-14
    return {"cai": cai, "lal": {"rows": len(a), "scores_different": int(np.count_nonzero(diff)),
                                "max_abs_difference": float(diff.max()), "historical_auc": hist_auc}}


def read_json_string(value):
    import json
    return json.loads(value)


def lal_probability(fold, train, test, seed):
    from lal2024.evaluation import make_training_pipeline, aggregate_subject_probabilities

    x, y, subject = (CACHE[k] for k in ("X", "y", "subject"))
    a, b = np.isin(subject, train), np.isin(subject, test)
    assert not (a & b).any()
    model = make_training_pipeline("knn", LAL, seed)
    model.fit(x[a], y[a])
    p = model.predict_proba(x[b])[:, list(model.classes_).index(1)]
    return aggregate_subject_probabilities(y[b], p, subject[b])


def work(index, fold, labels):
    from lal2024.evaluation import subject_cv_splits

    seed = LAL["evaluation"]["seeds"][fold["repeat"]]
    result = lal_probability(fold, fold["train"], fold["test"], seed)
    if index == 0:
        group = np.asarray(fold["train"])
        _, splits = subject_cv_splits(group, CACHE["subject"], CACHE["y"], LAL["evaluation"]["requested_cv_folds"], seed)
        for i, (a, b) in enumerate(splits):
            lal_probability(fold, group[a], group[b], seed*100+i)
        repeated = lal_probability(fold, fold["train"], fold["test"], seed)
        np.testing.assert_array_equal(result.p_ftd, repeated.p_ftd)
        write_json(OUT / "lal_inner_check.json", {"fold": index, "max_subject_probability_difference": 0,
                                                 "inner_folds": i + 1})
    assert all(labels[k] == y for k, y in zip(result.subject, result.y_true))
    return pack(fold, labels, dict(zip(result.subject, result.p_ftd, strict=True)), seed=seed)


def main(workers):
    from lal2024.features import load_cache, cache_path

    global CACHE, LAL
    folds, labels, _ = split_manifest()
    LAL = configs()["lal2024"]
    path = cache_path(LAL, .90, "svd_entropy")
    source = read_json(P25 / "sources.json")["sources"]["lal2024"]
    root = Path(LAL["dataset"]["root"])
    for key, expected in source["checksums"].items():
        assert digest(root / "derivatives" / key / "eeg" / f"{key}_task-eyesclosed_eeg.set") == expected
    CACHE = load_cache(LAL, .90, "svd_entropy")
    assert dict(zip(CACHE["subject"], CACHE["y"])) == labels
    protected = snapshot([path, *P25.rglob("*.json"), ROOT / "lal2024/config.yaml",
                          ROOT / "cai2026/results/paper_style_summary_metrics.csv",
                          ROOT / "cai2026/results/paper_style_oof_predictions.csv",
                          ROOT / "cai2026/results/audited_summary_metrics.csv",
                          ROOT / "cai2026/results/audited_oof_predictions.csv",
                          ROOT / "lal2024/results/subject_predictions.csv"])
    saved = OUT / "registration.json"
    if saved.exists():
        assert_snapshot(read_json(saved)["inputs_sha256"])
    else:
        write_json(saved, {"inputs_sha256": protected, "configuration": ["svd_entropy", "knn", .90]})
    assert_snapshot(protected)
    write_json(OUT / "historical_audit.json", history(labels))
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(work, i, fold, labels): i for i, fold in enumerate(folds)
                    if not (OUT / f"lal_{i:02}.json").exists()}
            for future in as_completed(jobs):
                i = jobs[future]
                write_json(OUT / f"lal_{i:02}.json", future.result())
                print(f"Lal fold {i} complete", flush=True)
    finally:
        assert_snapshot(protected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=11)
    args = parser.parse_args()
    with guard():
        main(args.workers)

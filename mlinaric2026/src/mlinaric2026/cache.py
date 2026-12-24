from __future__ import annotations

import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .connectivity import (
    bandpass_epochs,
    connectivity_matrices_many,
    freedman_diaconis_edges,
    regularize_spd_batch,
)
from .data import load_participants, load_raw


def protocol_fingerprint(config: dict) -> str:
    relevant = {
        "dataset": {key: config["dataset"][key] for key in ("accession", "version", "snapshot_git_sha")},
        "signal": config["signal"],
        "autoreject": config["autoreject"],
        "connectivity": config["connectivity"],
    }
    payload = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def feature_key(band: str, metric: str) -> str:
    return f"{band}__{metric}"


def _epochs_for_subject(config: dict, subject: str) -> tuple[np.ndarray, np.ndarray]:
    import mne

    raw = load_raw(config, subject)
    duration = float(config["signal"]["epoch_seconds"])
    epochs = mne.make_fixed_length_epochs(
        raw, duration=duration, overlap=0.0, preload=True, reject_by_annotation=True, verbose="ERROR"
    )
    retained = np.ones(len(epochs), dtype=bool)
    if config["autoreject"]["enabled"]:
        try:
            from autoreject import AutoReject
        except ImportError as exc:
            raise RuntimeError("AutoReject is enabled; install the package with `pip install -e .`") from exc
        settings = config["autoreject"]
        cleaner = AutoReject(
            n_interpolate=np.asarray(settings["n_interpolate"], dtype=int),
            consensus=np.asarray(settings["consensus"], dtype=float),
            cv=int(settings["cv"]),
            random_state=int(settings["random_state"]),
            n_jobs=int(settings["n_jobs"]),
            verbose=False,
        )
        from sklearn.exceptions import ConvergenceWarning

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            epochs, log = cleaner.fit_transform(epochs, return_log=True)
        retained = ~np.asarray(log.bad_epochs, dtype=bool)
    data = epochs.get_data(copy=True).astype(np.float64)
    if not np.isfinite(data).all():
        raise ValueError(f"{subject}: non-finite epoched data")
    return data, retained


def _cache_directory(config: dict, subject_limit_per_class: int | None) -> Path:
    root = Path(config["paths"]["cache_dir"])
    return root if subject_limit_per_class is None else root / f"smoke-{subject_limit_per_class}"


def build_feature_cache(
    config: dict,
    subject_limit_per_class: int | None = None,
    bands: list[str] | None = None,
    metrics: list[str] | None = None,
) -> Path:
    table = load_participants(config)
    if subject_limit_per_class is not None:
        table = table.groupby("Group", group_keys=False).head(subject_limit_per_class)
    selected_bands = bands or list(config["signal"]["bands_hz"])
    selected_metrics = metrics or list(config["connectivity"]["metrics"])
    unknown_bands = set(selected_bands) - set(config["signal"]["bands_hz"])
    unknown_metrics = set(selected_metrics) - set(config["connectivity"]["metrics"])
    if unknown_bands or unknown_metrics:
        raise ValueError(f"Unknown bands={sorted(unknown_bands)}, metrics={sorted(unknown_metrics)}")
    output_dir = _cache_directory(config, subject_limit_per_class)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    fs = float(config["signal"]["sampling_rate_hz"])
    fingerprint = protocol_fingerprint(config)
    for record in table.itertuples(index=False):
        subject = str(record.participant_id)
        destination = output_dir / f"{subject}.npz"
        requested_keys = [
            feature_key(band, metric) for band in selected_bands for metric in selected_metrics
        ]
        archive: dict[str, np.ndarray] = {}
        if destination.is_file():
            with np.load(destination, allow_pickle=False) as existing:
                if str(existing["protocol_sha256"]) == fingerprint:
                    archive = {key: existing[key] for key in existing.files}
        if archive and all(key in archive for key in requested_keys):
            print(f"reuse subject={subject}", flush=True)
            rows.append(
                {
                    "subject": subject,
                    "group": record.Group,
                    "label": int(record.label),
                    "n_epochs": len(archive["epoch_index"]),
                    "cache_file": destination.name,
                    "protocol_sha256": fingerprint,
                }
            )
            continue
        print(f"extract subject={subject} group={record.Group}", flush=True)
        epochs, retained_mask = _epochs_for_subject(config, subject)
        if archive and len(archive["epoch_index"]) != len(epochs):
            raise ValueError(f"{subject}: deterministic preprocessing changed the epoch count")
        archive.update(
            {
                "label": np.asarray(int(record.label), dtype=np.int8),
                "subject": np.asarray(subject),
                "epoch_index": np.flatnonzero(retained_mask).astype(np.int32),
                "autoreject_retained_mask": retained_mask,
                "protocol_sha256": np.asarray(fingerprint),
            }
        )
        for band in selected_bands:
            missing_metrics = [
                metric for metric in selected_metrics if feature_key(band, metric) not in archive
            ]
            if not missing_metrics:
                continue
            limits = config["signal"]["bands_hz"][band]
            filtered = bandpass_epochs(
                epochs, fs, limits, order=int(config["signal"]["bandpass_order"])
            )
            edges = freedman_diaconis_edges(filtered)
            print(f"  {band}: {','.join(missing_metrics)}", flush=True)
            matrices = connectivity_matrices_many(
                filtered,
                missing_metrics,
                fs,
                limits,
                config["connectivity"],
                histogram_edges=edges,
            )
            for metric, values in matrices.items():
                archive[feature_key(band, metric)] = values
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **archive)
        temporary.replace(destination)
        rows.append(
            {
                "subject": subject,
                "group": record.Group,
                "label": int(record.label),
                "n_epochs": len(epochs),
                "cache_file": destination.name,
                "protocol_sha256": fingerprint,
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(output_dir / "manifest.csv", index=False)
    print(f"wrote {len(manifest)} subjects to {output_dir}", flush=True)
    return output_dir


def load_feature_cache(config: dict, band: str, metric: str) -> dict[str, np.ndarray]:
    cache_dir = Path(config["paths"]["cache_dir"])
    manifest_path = cache_dir / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run `mlinaric2026 extract` first: {manifest_path}")
    manifest = pd.read_csv(manifest_path, dtype={"subject": str})
    if len(manifest) != 59 or manifest.groupby("group").size().to_dict() != {"A": 36, "F": 23}:
        raise ValueError("Main cache must contain all 59 AD/FTD subjects")
    expected_fingerprint = protocol_fingerprint(config)
    if set(manifest["protocol_sha256"]) != {expected_fingerprint}:
        raise ValueError("Cache protocol fingerprint does not match config.yaml")
    matrices, labels, subjects, epoch_indices = [], [], [], []
    key = feature_key(band, metric)
    for row in manifest.itertuples(index=False):
        path = cache_dir / row.cache_file
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive:
                raise KeyError(f"{path} lacks {key}; rerun extraction with this feature")
            values = regularize_spd_batch(
                archive[key], float(config["evaluation"]["spd_floor_relative"])
            )
            matrices.append(values)
            labels.append(np.full(len(values), int(row.label), dtype=np.int8))
            subjects.append(np.repeat(str(row.subject), len(values)))
            epoch_indices.append(archive["epoch_index"])
    return {
        "X": np.concatenate(matrices),
        "y": np.concatenate(labels),
        "subject": np.concatenate(subjects),
        "epoch_index": np.concatenate(epoch_indices),
    }


def audit_epoch_counts(config: dict, cache_dir: str | Path | None = None) -> pd.DataFrame:
    directory = Path(cache_dir) if cache_dir is not None else Path(config["paths"]["cache_dir"])
    manifest = pd.read_csv(directory / "manifest.csv")
    actual = manifest.groupby("group")["n_epochs"].sum()
    targets = config["paper_targets"]["retained_epochs"]
    rows = []
    for group in ("A", "F"):
        value = int(actual.get(group, 0))
        target = int(targets[group])
        rows.append(
            {"group": group, "actual_epochs": value, "paper_epochs": target, "difference": value - target}
        )
    return pd.DataFrame(rows)


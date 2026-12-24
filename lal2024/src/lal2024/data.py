from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
from typing import Iterable
import urllib.request

import numpy as np
import pandas as pd


OPENNEURO_S3 = "https://s3.amazonaws.com/openneuro.org/ds004504"


def read_checksum_manifest(path: str | Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        digest, relative = line.split(maxsplit=1)
        entries[relative.strip()] = digest
    if len(entries) != 88:
        raise ValueError(f"Expected 88 derivative checksums, found {len(entries)}")
    return entries


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_derivatives(dataset_root: str | Path, manifest: str | Path) -> list[str]:
    root = Path(dataset_root)
    problems: list[str] = []
    for relative, expected in read_checksum_manifest(manifest).items():
        path = root / relative
        if not path.is_file():
            problems.append(f"MISSING {relative}")
        elif sha256_file(path) != expected:
            problems.append(f"CHECKSUM_MISMATCH {relative}")
    return problems


def _download_one(root: Path, relative: str, expected: str) -> None:
    destination = root / relative
    if destination.is_file() and sha256_file(destination) == expected:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(f"{OPENNEURO_S3}/{relative}", timeout=180) as response:
            with partial.open("wb") as handle:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(block)
                    handle.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch after download: {relative}")
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def download_derivatives(
    dataset_root: str | Path, manifest: str | Path, workers: int = 4
) -> None:
    root = Path(dataset_root)
    entries = read_checksum_manifest(manifest)
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 2_000_000_000:
        raise OSError("At least 2 GB free space is required")
    jobs = [(root, relative, digest) for relative, digest in entries.items()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, _ in enumerate(pool.map(lambda args: _download_one(*args), jobs), start=1):
            if done % 10 == 0 or done == len(jobs):
                print(f"downloaded/verified {done}/{len(jobs)}", flush=True)


def load_participants(config: dict) -> pd.DataFrame:
    dataset = config["dataset"]
    path = Path(dataset["root"]) / dataset["participants_file"]
    table = pd.read_csv(path, sep="\t", dtype={"participant_id": str})
    required = {"participant_id", "Group"}
    if not required.issubset(table.columns):
        raise ValueError(f"participants.tsv must contain {sorted(required)}")
    table = table[table["Group"].isin(dataset["classes"])].copy()
    table["label"] = table["Group"].map(dataset["label_mapping"]).astype(int)
    table = table.sort_values("participant_id").reset_index(drop=True)
    counts = table["Group"].value_counts().to_dict()
    if counts != {"A": 36, "F": 23}:
        raise ValueError(f"Expected AD=36 and FTD=23, got {counts}")
    return table


def derivative_path(config: dict, subject: str) -> Path:
    dataset = config["dataset"]
    return (
        Path(dataset["root"])
        / dataset["derivatives_dir"]
        / subject
        / "eeg"
        / f"{subject}_task-eyesclosed_eeg.set"
    )


def load_subject_signal(config: dict, subject: str) -> np.ndarray:
    """Load one derivative, enforce the canonical channels/fs, and filter if configured."""
    import mne

    path = derivative_path(config, subject)
    if not path.is_file():
        raise FileNotFoundError(f"Missing derivative: {path}")
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    expected = list(config["signal"]["channels"])
    missing = sorted(set(expected) - set(raw.ch_names))
    if missing:
        raise ValueError(f"{subject}: missing channels {missing}")
    if not np.isclose(raw.info["sfreq"], config["signal"]["sampling_rate_hz"]):
        raise ValueError(f"{subject}: expected 500 Hz, got {raw.info['sfreq']}")
    raw.pick(expected)
    raw.reorder_channels(expected)
    bandpass = config["signal"].get("analysis_bandpass_hz")
    if bandpass is not None:
        raw.filter(float(bandpass[0]), float(bandpass[1]), method="fir", verbose="ERROR")
    data = raw.get_data().astype(np.float64, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"{subject}: non-finite EEG samples")
    return data


def selected_subjects(table: pd.DataFrame, limit: int | None = None) -> Iterable[tuple[str, int]]:
    selected = table if limit is None else table.groupby("Group", group_keys=False).head(limit)
    return selected[["participant_id", "label"]].itertuples(index=False, name=None)


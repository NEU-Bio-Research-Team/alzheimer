from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import urllib.request

import numpy as np
import pandas as pd


OPENNEURO_S3 = "https://s3.amazonaws.com/openneuro.org/ds004504"


def read_checksum_manifest(path: str | Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        digest, relative = line.split(maxsplit=1)
        entries[relative.strip()] = digest
    if len(entries) != 88:
        raise ValueError(f"Expected 88 derivative checksums, found {len(entries)}")
    return entries


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_derivatives(config: dict) -> list[str]:
    root = Path(config["dataset"]["root"])
    problems = []
    for relative, expected in read_checksum_manifest(config["dataset"]["checksum_manifest"]).items():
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


def download_derivatives(config: dict, workers: int = 4) -> None:
    root = Path(config["dataset"]["root"])
    entries = read_checksum_manifest(config["dataset"]["checksum_manifest"])
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 2_000_000_000:
        raise OSError("At least 2 GB free space is required")
    jobs = [(root, relative, digest) for relative, digest in entries.items()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, _ in enumerate(pool.map(lambda args: _download_one(*args), jobs), start=1):
            if done % 10 == 0 or done == len(jobs):
                print(f"downloaded/verified {done}/{len(jobs)}", flush=True)


def load_participants(config: dict) -> pd.DataFrame:
    path = Path(config["dataset"]["root"]) / config["dataset"]["participants_file"]
    table = pd.read_csv(path, sep="\t", dtype={"participant_id": str})
    required = {"participant_id", "Group"}
    if not required.issubset(table.columns):
        raise ValueError(f"participants.tsv must contain {sorted(required)}")
    table = table[table["Group"].isin(config["dataset"]["classes"])].copy()
    table["label"] = table["Group"].map(config["dataset"]["label_mapping"]).astype(int)
    table = table.sort_values("participant_id").reset_index(drop=True)
    if table["Group"].value_counts().to_dict() != {"A": 36, "F": 23}:
        raise ValueError("Expected 36 AD and 23 FTD participants")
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


def load_raw(config: dict, subject: str):
    import mne

    path = derivative_path(config, subject)
    if not path.is_file():
        raise FileNotFoundError(f"Missing derivative: {path}")
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    channels = list(config["signal"]["channels"])
    missing = sorted(set(channels) - set(raw.ch_names))
    if missing:
        raise ValueError(f"{subject}: missing channels {missing}")
    raw.pick(channels).reorder_channels(channels)
    expected_fs = float(config["signal"]["sampling_rate_hz"])
    if not np.isclose(raw.info["sfreq"], expected_fs):
        raise ValueError(f"{subject}: expected {expected_fs} Hz, got {raw.info['sfreq']}")
    if config["signal"]["average_reference"]:
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    return raw


from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: str | Path) -> dict[str, str]:
    entries = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        digest, relative = line.split(maxsplit=1)
        entries[relative.strip()] = digest
    if len(entries) != 88:
        raise ValueError(f"Expected 88 derivatives, found {len(entries)}")
    return entries


def verify_dataset(config: dict) -> list[str]:
    dataset = config["dataset"]
    root = Path(dataset["root"])
    problems = []
    if sha256_file(dataset["checksum_manifest"]) != dataset["checksum_manifest_sha256"]:
        problems.append("CHECKSUM_MANIFEST_MISMATCH")
    for relative, expected in read_manifest(dataset["checksum_manifest"]).items():
        path = root / relative
        if not path.is_file():
            problems.append(f"MISSING {relative}")
        elif sha256_file(path) != expected:
            problems.append(f"CHECKSUM_MISMATCH {relative}")
    return problems


def load_participants(config: dict) -> pd.DataFrame:
    dataset = config["dataset"]
    table = pd.read_csv(
        Path(dataset["root"]) / dataset["participants_file"],
        sep="\t",
        dtype={"participant_id": str},
    )
    if not {"participant_id", "Group"}.issubset(table.columns):
        raise ValueError("participants.tsv lacks participant_id or Group")
    table = table[table.Group.isin(dataset["labels"])].copy()
    table["label"] = table.Group.map(dataset["labels"]).astype(int)
    table = table.sort_values("participant_id").reset_index(drop=True)
    if table.Group.value_counts().to_dict() != {"A": 36, "C": 29, "F": 23}:
        raise ValueError("Expected AD=36, FTD=23, HC=29")
    return table


def derivative_path(config: dict, subject: str) -> Path:
    return (
        Path(config["dataset"]["root"])
        / "derivatives"
        / subject
        / "eeg"
        / f"{subject}_task-eyesclosed_eeg.set"
    )


def load_signal(config: dict, subject: str) -> np.ndarray:
    import mne

    path = derivative_path(config, subject)
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    channels = list(config["signal"]["channels"])
    missing = set(channels) - set(raw.ch_names)
    if missing:
        raise ValueError(f"{subject}: missing channels {sorted(missing)}")
    raw.pick(channels).reorder_channels(channels)
    fs = float(config["signal"]["sampling_rate_hz"])
    if not np.isclose(raw.info["sfreq"], fs):
        raise ValueError(f"{subject}: expected {fs} Hz, got {raw.info['sfreq']}")
    signal = raw.get_data().astype(np.float64, copy=False)
    if config["signal"]["additional_broadband_filter"]:
        from .features import butter_bandpass

        signal = butter_bandpass(
            signal,
            fs,
            config["signal"]["broadband_hz"],
            int(config["signal"]["filter_order"]),
        )
    if not np.isfinite(signal).all():
        raise ValueError(f"{subject}: non-finite EEG")
    return signal


def scan_derivative_epochs(config: dict) -> pd.DataFrame:
    """Read headers only and count reproducible 2-second epochs for all subjects."""
    import mne

    fs = float(config["signal"]["sampling_rate_hz"])
    epoch_samples = int(round(fs * float(config["signal"]["epoch_seconds"])))
    channels = set(config["signal"]["channels"])
    rows = []
    for row in load_participants(config).itertuples(index=False):
        raw = mne.io.read_raw_eeglab(derivative_path(config, row.participant_id), preload=False, verbose="ERROR")
        if not np.isclose(raw.info["sfreq"], fs) or not channels.issubset(raw.ch_names):
            raise ValueError(f"{row.participant_id}: derivative metadata mismatch")
        rows.append(
            {
                "participant_id": row.participant_id,
                "group": row.Group,
                "label": int(row.label),
                "n_samples": int(raw.n_times),
                "n_epochs": int(raw.n_times // epoch_samples),
                "n_samples_discarded": int(raw.n_times % epoch_samples),
            }
        )
    return pd.DataFrame(rows)


def nonoverlapping_epochs(signal: np.ndarray, fs: float, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    length = int(round(fs * seconds))
    count = signal.shape[1] // length
    starts = np.arange(count, dtype=np.int64) * length
    epochs = np.stack([signal[:, start : start + length] for start in starts])
    return epochs, starts


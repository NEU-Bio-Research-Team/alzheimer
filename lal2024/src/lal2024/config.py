from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
from typing import Any

import yaml


EXPECTED_CHANNELS = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
    "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load, validate, and resolve paths relative to the YAML file."""
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config = deepcopy(config)
    base = config_path.parent
    config["_config_path"] = str(config_path)
    config["dataset"]["root"] = str((base / config["dataset"]["root"]).resolve())
    config["dataset"]["checksum_manifest"] = str(
        (base / config["dataset"]["checksum_manifest"]).resolve()
    )
    for key in ("cache_dir", "results_dir"):
        config["paths"][key] = str((base / config["paths"][key]).resolve())
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    dataset = config["dataset"]
    signal = config["signal"]
    evaluation = config["evaluation"]
    if dataset["accession"] != "ds004504" or str(dataset["version"]) != "1.0.9":
        raise ValueError("This reproduction is locked to ds004504 v1.0.9")
    if tuple(signal["channels"]) != EXPECTED_CHANNELS:
        raise ValueError("The canonical 19-channel order was changed")
    if int(signal["sampling_rate_hz"]) != 500:
        raise ValueError("Expected fs=500 Hz")
    if float(signal["window_seconds"]) != 1.0:
        raise ValueError("Expected one-second windows")
    if sorted(float(x) for x in signal["overlaps"]) != [0.5, 0.9]:
        raise ValueError("Expected overlap strategies 0.50 and 0.90")
    if int(evaluation["requested_cv_folds"]) != 15:
        raise ValueError("Expected requested_cv_folds=15")
    if len(evaluation["seeds"]) != 5 or len(set(evaluation["seeds"])) != 5:
        raise ValueError("Exactly five distinct seeds are required")
    manifest = Path(dataset["checksum_manifest"])
    actual_manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if actual_manifest_hash != dataset["checksum_manifest_sha256"]:
        raise ValueError("Derivative checksum manifest itself failed SHA-256 verification")


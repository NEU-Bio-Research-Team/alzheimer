from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import hashlib
import json

import yaml


def load_config(path: str | Path) -> dict:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    base = config_path.parent
    for key in ("root", "checksum_manifest"):
        value = Path(config["dataset"][key])
        config["dataset"][key] = str(value if value.is_absolute() else (base / value).resolve())
    for key in ("cache_dir", "results_dir", "logs_dir", "references_dir"):
        value = Path(config["paths"][key])
        config["paths"][key] = str(value if value.is_absolute() else (base / value).resolve())
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    if config["dataset"]["accession"] != "ds004504":
        raise ValueError("This reproduction is restricted to ds004504")
    if config["dataset"]["labels"] != {"A": 0, "F": 1, "C": 2}:
        raise ValueError("Canonical class mapping changed")
    if float(config["signal"]["epoch_seconds"]) != 2.0:
        raise ValueError("Cai et al. describe non-overlapping 2-second epochs")
    if config["machine_learning"]["outer_cv"] != "leave_one_subject_out":
        raise ValueError("Outer evaluation must remain subject-level LOOCV")


def protocol_hash(config: dict) -> str:
    selected = {key: config[key] for key in ("dataset", "signal", "spectral", "nonlinear", "graph")}
    return hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()


def analysis_hash(config: dict) -> str:
    """Fingerprint feature, statistics and ML choices (excluding output paths)."""
    selected = {
        key: config[key]
        for key in ("dataset", "signal", "spectral", "nonlinear", "graph", "statistics", "machine_learning")
    }
    return hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()


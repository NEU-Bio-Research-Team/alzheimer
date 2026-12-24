from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """Load YAML and resolve every local path relative to the YAML file."""
    config_path = Path(path).expanduser().resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = deepcopy(config)
    base = config_path.parent
    for key in ("root", "checksum_manifest"):
        value = Path(config["dataset"][key])
        config["dataset"][key] = str(value if value.is_absolute() else (base / value).resolve())
    for key in ("cache_dir", "results_dir"):
        value = Path(config["paths"][key])
        config["paths"][key] = str(value if value.is_absolute() else (base / value).resolve())
    _validate(config)
    return config


def _validate(config: dict) -> None:
    dataset = config["dataset"]
    if dataset["accession"] != "ds004504" or str(dataset["version"]) != "1.0.5":
        raise ValueError("This reproduction is locked to ds004504 v1.0.5")
    if dataset["classes"] != ["A", "F"] or dataset["label_mapping"] != {"A": 0, "F": 1}:
        raise ValueError("Task must remain AD=0 versus FTD=1")
    if float(config["signal"]["epoch_seconds"]) != 5.0:
        raise ValueError("The article uses non-overlapping 5-second epochs")
    bands = config["signal"]["bands_hz"]
    expected = {"delta", "theta", "alpha", "beta", "gamma"}
    if set(bands) != expected:
        raise ValueError(f"Expected frequency bands {sorted(expected)}")
    if config["evaluation"]["positive_class"] != "F":
        raise ValueError("The paper defines FTD as positive for FTD versus AD")


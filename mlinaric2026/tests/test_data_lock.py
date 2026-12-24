from pathlib import Path

from mlinaric2026.config import load_config
from mlinaric2026.data import read_checksum_manifest, sha256_file


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_is_locked_to_article_snapshot() -> None:
    config = load_config(ROOT / "config.yaml")
    dataset = config["dataset"]
    assert dataset["doi"].endswith("ds004504.v1.0.5")
    assert dataset["snapshot_git_sha"] == "9b09fc8c0d72b0e619653dde75d84f5c863ecf1d"
    assert sha256_file(dataset["checksum_manifest"]) == dataset["checksum_manifest_sha256"]
    entries = read_checksum_manifest(dataset["checksum_manifest"])
    assert len(entries) == 88
    assert all(len(value) == 64 for value in entries.values())


def test_task_is_ad_versus_ftd_with_ftd_positive() -> None:
    config = load_config(ROOT / "config.yaml")
    assert config["dataset"]["classes"] == ["A", "F"]
    assert config["dataset"]["label_mapping"] == {"A": 0, "F": 1}
    assert config["evaluation"]["positive_class"] == "F"
    assert config["evaluation"]["spd_floor_relative"] == 1.0e-6


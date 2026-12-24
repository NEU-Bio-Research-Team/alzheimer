from pathlib import Path

from lal2024.config import load_config
from lal2024.data import read_checksum_manifest


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_is_version_and_checksum_locked() -> None:
    config = load_config(ROOT / "config.yaml")
    assert config["dataset"]["doi"].endswith("ds004504.v1.0.9")
    assert config["dataset"]["snapshot_git_sha"] == "63b2ec152bc3cd4487d131124f10f767ebe543bc"
    assert config["dataset"]["checksum_manifest_sha256"] == (
        "4ef69150b9cc533e80fe9b18cb7666a582e0f90cdfc82a120f11e5a4d533d960"
    )
    checksums = read_checksum_manifest(config["dataset"]["checksum_manifest"])
    assert len(checksums) == 88
    assert all(len(digest) == 64 for digest in checksums.values())


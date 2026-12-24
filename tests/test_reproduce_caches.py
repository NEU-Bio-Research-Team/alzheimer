import hashlib
import importlib.util
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "reproduce_caches", Path(__file__).resolve().parents[1] / "scripts/reproduce_caches.py"
)
reproduce_caches = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reproduce_caches)


def _lock(tmp_path, content=b"phase1"):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "participants.tsv").write_bytes(content)
    record = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    lock = {
        "raw_inputs": {
            "ds004504": {
                "path": "raw",
                "source_url": "https://example.invalid/ds004504",
                "files": {"participants.tsv": record},
            }
        }
    }
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    return path


def test_raw_lock_accepts_exact_file(tmp_path, monkeypatch):
    monkeypatch.setattr(reproduce_caches, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(reproduce_caches, "LOCK_PATH", _lock(tmp_path))
    assert reproduce_caches.verify(full_hash=True) == 0


def test_raw_lock_detects_content_change_with_same_size(tmp_path, monkeypatch):
    monkeypatch.setattr(reproduce_caches, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(reproduce_caches, "LOCK_PATH", _lock(tmp_path))
    (tmp_path / "raw/participants.tsv").write_bytes(b"changed")
    assert reproduce_caches.verify(full_hash=True) == 1

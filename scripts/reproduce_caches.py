#!/usr/bin/env python3
"""Fetch and verify locked raw EEG inputs for Phase 1 and Parkinson P0."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any
import urllib.request
from urllib.parse import quote, urlencode
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT_ROOT / "manifests/cache_lock.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_lock() -> dict[str, Any]:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if set(lock["raw_inputs"]) != {"ds004504"}:
        raise ValueError("Raw lock must contain only the Phase 1 ds004504 dataset")
    return lock


def _raw_problems(lock: dict[str, Any], full_hash: bool, metadata_only: bool = False) -> list[str]:
    problems = []
    for dataset, expected in lock["raw_inputs"].items():
        root = PROJECT_ROOT / expected["path"]
        for relative, record in expected["files"].items():
            if metadata_only and "/" in relative:
                continue
            path = root / relative
            if not path.is_file():
                problems.append(f"{dataset}/{relative}: missing")
            elif path.stat().st_size != int(record["bytes"]):
                problems.append(f"{dataset}/{relative}: size differs")
            elif (full_hash or relative == "participants.tsv") and _sha256(path) != record["sha256"]:
                problems.append(f"{dataset}/{relative}: content differs")
    return problems


def _download(url: str, path: Path, expected: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    for attempt in range(3):
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as handle:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(block)
                    handle.write(block)
        except OSError:
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            continue
        if digest.hexdigest() != expected["sha256"]:
            partial.unlink(missing_ok=True)
            raise ValueError(f"Downloaded file does not match locked snapshot: {url}")
        partial.replace(path)
        return


def fetch(metadata_only: bool = False) -> int:
    lock = _load_lock()
    jobs = []
    expected = lock["raw_inputs"]["ds004504"]
    root = PROJECT_ROOT / expected["path"]
    for relative, record in expected["files"].items():
        if metadata_only and "/" in relative:
            continue
        path = root / relative
        if path.is_file() and path.stat().st_size == int(record["bytes"]) and _sha256(path) == record["sha256"]:
            continue
        jobs.append((f"{expected['source_url']}/{relative}", path, record))
    required = sum(int(record["bytes"]) for _, _, record in jobs)
    print(f"{len(jobs)} raw files to download ({required / 1e9:.2f} GB)")
    if not jobs:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    if required > shutil.disk_usage(root).free:
        raise OSError(f"Not enough disk space for {required / 1e9:.2f} GB")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for completed, _ in enumerate(pool.map(lambda job: _download(*job), jobs), start=1):
            if completed % 50 == 0 or completed == len(jobs):
                print(f"downloaded {completed}/{len(jobs)}", flush=True)
    return 0


def verify(full_hash: bool = True, metadata_only: bool = False) -> int:
    lock = _load_lock()
    problems = _raw_problems(lock, full_hash=full_hash, metadata_only=metadata_only)
    for problem in problems:
        print(f"[FAIL] {problem}")
    count = sum(
        1
        for entry in lock["raw_inputs"].values()
        for relative in entry["files"]
        if not metadata_only or "/" not in relative
    )
    print(f"Raw inputs: {count - len(problems)} of {count} files match")
    return int(bool(problems))


PD_SOURCE = "https://s3.amazonaws.com/openneuro.org"
PD_PREFIX = "ds004584/"


def pd_paths():
    return PROJECT_ROOT / "data/raw/ds004584", PROJECT_ROOT / "manifests/ds004584_sha256.json"


def pd_inventory(root):
    return {
        path.relative_to(root).as_posix(): {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def verify_pd():
    root, manifest = pd_paths()
    if not manifest.is_file():
        print(f"[FAIL] Missing lock {manifest}")
        return 1
    lock = json.loads(manifest.read_text())
    expected = lock["files"]
    current = pd_inventory(root)
    problems = [name for name in sorted(current.keys() | expected.keys())
                if current.get(name) != expected.get(name)]
    for name in problems:
        print(f"[FAIL] ds004584/{name}: missing, unexpected, or content differs")
    valid_totals = (lock["file_count"] == len(expected)
                    and lock["total_bytes"] == sum(row["bytes"] for row in expected.values()))
    if not valid_totals:
        print("[FAIL] Lock totals disagree with its file entries")
    print(f"ds004584 lock: {len(expected)} files, {lock['total_bytes']} bytes")
    return int(bool(problems) or not valid_totals)


def _pd_remote_files():
    query = {"list-type": 2, "prefix": PD_PREFIX}
    files = {}
    while True:
        with urllib.request.urlopen(f"{PD_SOURCE}/?{urlencode(query)}", timeout=120) as response:
            page = ET.parse(response)
        for entry in page.findall("{*}Contents"):
            key = entry.findtext("{*}Key")
            name = key.removeprefix(PD_PREFIX)
            if not key.startswith(PD_PREFIX) or not name or ".." in Path(name).parts or Path(name).is_absolute():
                raise ValueError(f"Unexpected S3 key {key!r}")
            files[name] = (int(entry.findtext("{*}Size")), entry.findtext("{*}ETag"))
        token = page.findtext("{*}NextContinuationToken")
        if not token:
            return files
        query["continuation-token"] = token


def _download_pd(job):
    root, name, size, etag = job
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    request = urllib.request.Request(
        f"{PD_SOURCE}/{PD_PREFIX}{quote(name)}", headers={"If-Match": etag}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
                if response.headers.get("ETag") != etag:
                    raise ValueError(f"Remote object changed during download: {name}")
                shutil.copyfileobj(response, handle, 1024 * 1024)
            if partial.stat().st_size != size:
                raise OSError(f"Incomplete object: {name}")
            partial.replace(path)
            return
        except Exception:
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise


def fetch_pd():
    root, manifest = pd_paths()
    if manifest.exists():
        return verify_pd()
    remote = _pd_remote_files()
    if not {"participants.tsv", "dataset_description.json", "CHANGES"} <= remote.keys():
        raise ValueError("OpenNeuro listing is missing required ds004584 metadata")
    root.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(remote)} files ({sum(row[0] for row in remote.values()) / 1e9:.2f} GB)", flush=True)
    if sum(row[0] for row in remote.values()) > shutil.disk_usage(root).free:
        raise OSError("Insufficient free space for ds004584")
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = ((root, name, *record) for name, record in remote.items())
        for completed, _ in enumerate(pool.map(_download_pd, jobs), 1):
            if completed % 50 == 0 or completed == len(remote):
                print(f"downloaded {completed}/{len(remote)}", flush=True)
    files = pd_inventory(root)
    if {key: value["bytes"] for key, value in files.items()} != {key: value[0] for key, value in remote.items()}:
        raise ValueError("Local ds004584 inventory differs from the complete OpenNeuro listing")
    if remote != _pd_remote_files():
        raise ValueError("OpenNeuro listing changed during download")
    lock = {
        "dataset": "ds004584", "source": f"{PD_SOURCE}/{PD_PREFIX}",
        "dataset_description": json.loads((root / "dataset_description.json").read_text()),
        "changes": (root / "CHANGES").read_text(),
        "file_count": len(files), "total_bytes": sum(row["bytes"] for row in files.values()),
        "files": files,
    }
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(lock, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return verify_pd()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    fetch_parser = subparsers.add_parser("fetch")
    fetch_parser.add_argument("--dataset", choices=["ds004504", "ds004584"], default="ds004504")
    fetch_parser.add_argument("--metadata-only", action="store_true")
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--dataset", choices=["ds004504", "ds004584"], default="ds004504")
    verify_parser.add_argument("--metadata-only", action="store_true")
    verify_parser.add_argument(
        "--quick", action="store_true", help="Check sizes and participants.tsv hash only"
    )
    args = parser.parse_args()
    if args.dataset == "ds004584":
        if args.metadata_only or getattr(args, "quick", False):
            parser.error("ds004584 requires full download and SHA-256 verification")
        raise SystemExit(fetch_pd() if args.command == "fetch" else verify_pd())
    if args.command == "fetch":
        raise SystemExit(fetch(metadata_only=args.metadata_only))
    raise SystemExit(verify(full_hash=not args.quick, metadata_only=args.metadata_only))


if __name__ == "__main__":
    main()

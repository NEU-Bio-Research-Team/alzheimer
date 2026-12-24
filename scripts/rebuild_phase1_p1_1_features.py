#!/usr/bin/env python3
"""Rebuild the P1.1 biology-guided feature cache from locked raw ds004504."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_phase1_p1_1 import load_archived_features
from src.biology_guided import (
    BiologyFeatures,
    load_feature_archive,
    prepare_task,
    save_feature_archive,
)


TASK_CONFIG = {
    "dataset": "ds004504",
    "raw_dir": "data/01_raw/ds004504",
    "task": "eyesclosed",
    "label_column": "Group",
    "label_map": {"A": 0, "F": 1, "C": 2},
    "class_names": {0: "AD", 1: "FTD", 2: "HC"},
}


def _digest(config_path: Path, participant_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for path in (config_path, PROJECT_ROOT / "src/biology_guided.py"):
        digest.update(path.read_bytes())
    digest.update(b"AD_FTD_HC")
    digest.update("\n".join(participant_ids).encode())
    return digest.hexdigest()


def _combine(chunks: list[BiologyFeatures]) -> BiologyFeatures:
    first = chunks[0]
    if any(
        chunk.spectral_names != first.spectral_names
        or chunk.connectivity_names != first.connectivity_names
        for chunk in chunks[1:]
    ):
        raise RuntimeError("Feature definitions changed while rebuilding subjects")
    return BiologyFeatures(
        participant_ids=np.concatenate([chunk.participant_ids for chunk in chunks]),
        labels=np.concatenate([chunk.labels for chunk in chunks]),
        spectral=np.vstack([chunk.spectral for chunk in chunks]),
        connectivity=np.vstack([chunk.connectivity for chunk in chunks]),
        spectral_names=first.spectral_names,
        connectivity_names=first.connectivity_names,
        diagnostics=pd.concat([chunk.diagnostics for chunk in chunks], ignore_index=True),
        metadata=pd.concat([chunk.metadata for chunk in chunks], ignore_index=True),
    )


def _comparison(rebuilt: BiologyFeatures, archived: BiologyFeatures) -> dict:
    spectral_finite = np.isfinite(rebuilt.spectral) & np.isfinite(archived.spectral)
    connectivity_finite = np.isfinite(rebuilt.connectivity) & np.isfinite(
        archived.connectivity
    )
    result = {
        "participant_ids_equal": bool(
            np.array_equal(rebuilt.participant_ids, archived.participant_ids)
        ),
        "labels_equal": bool(np.array_equal(rebuilt.labels, archived.labels)),
        "spectral_names_equal": rebuilt.spectral_names == archived.spectral_names,
        "connectivity_names_equal": rebuilt.connectivity_names
        == archived.connectivity_names,
        "spectral_nonfinite_mask_equal": bool(
            np.array_equal(np.isfinite(rebuilt.spectral), np.isfinite(archived.spectral))
        ),
        "connectivity_nonfinite_mask_equal": bool(
            np.array_equal(
                np.isfinite(rebuilt.connectivity), np.isfinite(archived.connectivity)
            )
        ),
        "spectral_max_absolute_difference": float(
            np.max(
                np.abs(
                    rebuilt.spectral[spectral_finite]
                    - archived.spectral[spectral_finite]
                )
            )
        ),
        "connectivity_max_absolute_difference": float(
            np.max(
                np.abs(
                    rebuilt.connectivity[connectivity_finite]
                    - archived.connectivity[connectivity_finite]
                )
            )
        ),
        "spectral_allclose_rtol_1e_6": bool(
            np.allclose(
                rebuilt.spectral,
                archived.spectral,
                rtol=1e-6,
                atol=1e-12,
                equal_nan=True,
            )
        ),
        "connectivity_allclose_rtol_1e_6": bool(
            np.allclose(
                rebuilt.connectivity,
                archived.connectivity,
                rtol=1e-6,
                atol=1e-12,
                equal_nan=True,
            )
        ),
    }
    result["status"] = (
        "PASS"
        if all(
            result[key]
            for key in (
                "participant_ids_equal",
                "labels_equal",
                "spectral_names_equal",
                "connectivity_names_equal",
                "spectral_nonfinite_mask_equal",
                "connectivity_nonfinite_mask_equal",
                "spectral_allclose_rtol_1e_6",
                "connectivity_allclose_rtol_1e_6",
            )
        )
        else "FAIL"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-config", default="config/phase1_p1_1.yaml")
    parser.add_argument("--feature-config", default="config/biology_guided.yaml")
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Reuse the already rebuilt local cache and only rerun comparisons",
    )
    args = parser.parse_args()
    phase_config = yaml.safe_load(
        (PROJECT_ROOT / args.phase_config).read_text(encoding="utf-8")
    )
    feature_config_path = PROJECT_ROOT / args.feature_config
    feature_config = yaml.safe_load(feature_config_path.read_text(encoding="utf-8"))
    raw_root = PROJECT_ROOT / TASK_CONFIG["raw_dir"]
    participants = pd.read_csv(raw_root / "participants.tsv", sep="\t")
    participant_ids = participants["participant_id"].astype(str).tolist()

    output = PROJECT_ROOT / phase_config["outputs"]["regenerated_feature_cache"]
    config_digest = _digest(feature_config_path, participant_ids)
    if args.compare_only:
        rebuilt = load_feature_archive(output, config_digest)
    else:
        chunks = []
        for index, participant_id in enumerate(participant_ids, start=1):
            chunks.append(
                prepare_task(
                    "ds004504",
                    raw_root,
                    participants,
                    TASK_CONFIG,
                    feature_config["preprocessing"],
                    [participant_id],
                )
            )
            print(f"rebuilt {index}/{len(participant_ids)} {participant_id}", flush=True)
        rebuilt = _combine(chunks)
        save_feature_archive(rebuilt, output, config_digest)
    archived, _ = load_archived_features(phase_config)
    comparison = _comparison(rebuilt, archived)

    comparison_path = PROJECT_ROOT / phase_config["outputs"]["regeneration_comparison"]
    comparison_path.write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2, sort_keys=True))
    if comparison["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

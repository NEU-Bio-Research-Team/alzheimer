#!/usr/bin/env python3
"""Run Parkinson P0 stages, stopping at the first failed gate."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml

from scripts.reproduce_caches import fetch_pd, verify_pd
from src.phase0_io import (GateError, LABELS, canonical_channels, eeglab_header, eye_condition, inspect_montage,
                           medication_states, read_recording, read_table, recordings, sidecars, verify_pz_reference)
from src.phase0_preproc import preprocess, zero_sum_basis
from src.phase0_qc import epoch_rows, evenly_spaced
from src.phase0_splits import make_splits

CONFIG = ROOT / "config/phase0_p0.yaml"
REPORT = ROOT / "reports/p0_audit_ds004584.md"
RESULT = ROOT / "results/p0_b0_ds004584.json"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def append_report(message):
    with REPORT.open("a") as stream:
        stream.write(f"\n{message}\n")


def describe(values):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if values.empty:
        return "unknown"
    return f"{values.mean():.2f} ± {values.std(ddof=1):.2f} [{values.min():.2f}, {values.max():.2f}]"


def cohort(raw):
    people = read_table(raw / "participants.tsv")
    people["medication"] = medication_states(people)
    people["GROUP"] = people.GROUP.replace({"Control": "HC"})
    return people


def audit(raw, cache, config):
    lock = json.loads((ROOT / config["paths"]["manifests"] / "ds004584_sha256.json").read_text())
    decision = config["gate_g1"]
    canonical, source = canonical_channels(ROOT / config["paths"]["canonical_source"])
    canonical_path = ROOT / "config/canonical_channels.json"
    if canonical_path.exists() and json.loads(canonical_path.read_text()) != canonical:
        raise GateError("Stored canonical order differs from the ds004504 order")
    if not canonical_path.exists():
        write_json(canonical_path, canonical)
    people = cohort(raw)
    lines = [
        "# Parkinson P0 audit", "",
        f"Locked dataset contains {lock['file_count']} files and {lock['total_bytes']} bytes.",
        f"Snapshot from CHANGES is {lock['changes'].strip()!r}.", "",
        "## Revised G1 decision", "",
        "The researcher approved medication ON for PD and eyes open at the study-protocol level. "
        "Individual evidence is recorded separately, with unknown used wherever evidence is missing.",
        f"Protocol sources are [Anjum et al. (2024)]({decision['publication']}) and the locked "
        "ds004584 README and dataset_description.json. The ds004504 protocol used eyes closed.",
        f"Allowed raw channel counts are {decision['allowed_raw_channel_counts']}. "
        "The preprocessing montage is the ordered ds004504 canonical scalp montage.",
        f"Canonical source is `{source.relative_to(ROOT)}`. Order is {', '.join(canonical)}.",
        "EEG typing is inferred only for canonical names confirmed in both original inventories. "
        "The metadata inferential record preserves the original names and types. "
        "The EEGLAB common reference field is nonspecific. EEG JSON identifies Pz.",
        "A zero-filled Pz is added only when Pz is confirmed as the original reference and absent.",
        "", "## Recordings", "",
        "| File | Subject | Session | Task | Hz | Raw / declared channels | EEG types inferred | Reference JSON / header | Pz decision | Duration s | Events | Line Hz | Eyes individual | Medication individual |",
        "|---|---|---|---|---:|---|---:|---|---|---:|---|---|---|---|",
    ]
    findings, failures, rows = [], [], []
    files = recordings(raw)
    individual = dict(zip(people.participant_id, people.medication))
    for path in files:
        subject = path.relative_to(raw).parts[0]
        try:
            meta, channels, events = sidecars(path)
            names, types, header_ref, electrode_refs = eeglab_header(path)
            reference = verify_pz_reference(meta.get("EEGReference"), header_ref, electrode_refs)
            source_names, add_pz, evidence = inspect_montage(names, types, channels, canonical, reference)
            loaded = read_recording(raw, path)
            if any(name not in loaded.ch_names for name in source_names):
                raise GateError("A canonical electrode verified in the raw header is absent from the reader")
            rate = loaded.info["sfreq"]
            duration = loaded.n_times / rate
            if not np.isfinite(duration) or duration <= 0:
                raise GateError(f"Failed duration integrity check: {duration}")
            raw_count = len(names)
            declared = meta.get("EEGChannelCount")
            if (raw_count not in decision["allowed_raw_channel_counts"]
                    or declared != raw_count or len(channels) != raw_count):
                findings.append(f"{path.name}: raw, declared, and channel table counts "
                                f"are {raw_count}, {declared}, and {len(channels)}.")
            if rate != 500 or meta.get("SamplingFrequency") != rate:
                findings.append(f"{path.name}: measured rate is {rate} Hz and metadata reports "
                                f"{meta.get('SamplingFrequency')}.")
            eyes = eye_condition(meta, events)
            if eyes != "open" and eyes != "closed":
                eyes = decision["individual_missing"]
            med_values = {str(meta[key]).strip().upper() for key in
                          ("MedicationState", "MedicationStatus", "Medication") if key in meta}
            med_values.add(individual.get(subject, "UNKNOWN"))
            med_values -= {"", "UNKNOWN", "N/A"}
            medication = med_values.pop() if len(med_values) == 1 else decision["individual_missing"]
            inferred = sum(field["inferred"] for field in evidence)
            session = next((part for part in path.stem.split("_") if part.startswith("ses-")), "none")
            row = dict(subject=subject, session=session, path=str(path.relative_to(raw)),
                       raw_channel_names=names, raw_channel_types=types,
                       channels_tsv=channels.to_dict("records"), source_names=source_names,
                       canonical_order=canonical, add_zero_pz=add_pz, channel_evidence=evidence,
                       reference=reference, reference_json=meta["EEGReference"],
                       reference_header=header_ref, electrode_references=electrode_refs,
                       sampling_rate=rate, duration_s=duration, individual_eyes=eyes,
                       individual_medication=medication, inferred_eeg_types=inferred,
                       protocol_eyes=decision["protocol_eyes"],
                       protocol_medication_pd=decision["protocol_medication_pd"],
                       raw_channel_count=raw_count, declared_eeg_count=declared)
            rows.append(row)
            lines.append(f"| {row['path']} | {subject} | {session} | {meta.get('TaskName')} | "
                         f"{rate:g} | {raw_count} / {declared} | {inferred} | "
                         f"{reference} / {header_ref} | {'zero added' if add_pz else 'recorded Pz'} | "
                         f"{duration:.3f} | {events is not None} | {meta.get('PowerLineFrequency')} | "
                         f"{eyes} | {medication} |")
        except Exception as error:
            failures.append(f"{path.name}: {type(error).__name__}: {error}")

    lines.extend(["", "## Cohort", "",
                  "| Group | N | Sex | Age mean ± SD [range] | MoCA available | UPDRS available | Medication individual |",
                  "|---|---:|---|---|---:|---:|---|"])
    frame = pd.DataFrame(rows)
    for group, members in people.groupby("GROUP"):
        def availability(column):
            return pd.to_numeric(members[column], errors="coerce").notna().sum()

        group_rows = frame[frame.subject.isin(members.participant_id)] if rows else frame
        med = group_rows.individual_medication.value_counts().to_dict() if rows else {}
        lines.append(f"| {group} | {len(members)} | {members.GENDER.value_counts().to_dict()} | "
                     f"{describe(members.AGE)} | {availability('MOCA')} | {availability('UPDRS')} | {med} |")
        if rows:
            findings.append(f"{group} duration {describe(group_rows.duration_s)} s and raw channel count "
                            f"{describe(group_rows.raw_channel_count)}.")
    counts = people.GROUP.value_counts().to_dict()
    if counts != config["expected_counts"]:
        findings.append(f"Observed cohort counts {counts} differ from expected {config['expected_counts']}.")
    if set(people.participant_id) != {row["subject"] for row in rows}:
        findings.append("The validated recording inventory and participant IDs differ.")
    if rows:
        findings.extend([
            f"{len(rows)} validated recordings from {frame.subject.nunique()} participants.",
            f"Duration range {frame.duration_s.min():.2f}–{frame.duration_s.max():.2f} s.",
            f"Raw channel counts by recording {frame.raw_channel_count.value_counts().sort_index().to_dict()}.",
            f"Individual eyes evidence {frame.individual_eyes.value_counts().to_dict()}.",
            f"EEG types inferred for {int(frame.inferred_eeg_types.sum())} recorded canonical entries.",
            f"Pz zero-filled in {int(frame.add_zero_pz.sum())} recordings.",
            "Per-channel evidence is available in `cache/ds004584/harmonization_provenance.json`.",
        ])
    lines.extend(["", "## Audit findings", ""] + [f"- {item}" for item in findings])
    if failures:
        lines.extend(["", "## Stop conditions", ""] + [f"- {item}" for item in failures])
    REPORT.write_text("\n".join(lines) + "\n")
    write_json(cache / "harmonization_provenance.json", {
        "decision": decision, "canonical_source": str(source.relative_to(ROOT)),
        "canonical_order": canonical, "recordings": rows, "failures": failures,
    })
    if failures:
        raise GateError(f"Revised G1 audit stopped with {len(failures)} integrity finding(s)")
    write_json(cache / "audit_pass.json", rows)
    append_report("Revised G1 passed.")


def prepare(raw, cache, config, audited):
    canonical = json.loads((ROOT / "config/canonical_channels.json").read_text())
    basis = zero_sum_basis(len(canonical))
    if not np.allclose(basis.T @ basis, np.eye(len(canonical) - 1), atol=1e-14, rtol=0):
        raise GateError("Projection basis failed orthonormality")
    np.save(cache / "zero_sum_basis.npy", basis)
    decisions = []
    for row in audited:
        path = raw / row["path"]
        _, _, events = sidecars(path)
        if row["canonical_order"] != canonical:
            raise GateError(f"{row['subject']}: canonical order differs from the locked montage")
        try:
            referenced, projected, offset, added, rule = preprocess(
                read_recording(raw, path), canonical, row["reference"], events, config["preproc"],
                basis, row["source_names"],
            )
        except GateError as error:
            raise GateError(f"{row['subject']}: {error}") from error
        if added != row["add_zero_pz"]:
            raise GateError(f"{row['subject']}: Pz handling differs from the audited decision")
        np.savez(cache / f"{row['subject']}_broadband.npz", referenced=referenced,
                 projected=projected, offset=offset)
        decisions.append(f"- {row['subject']} used {rule}, starting at {offset:.3f} s. "
                         f"Pz zero channel added: {added}.")
    append_report("## Preprocessing decisions\n\n" + "\n".join(decisions))


def qc(raw, cache, config, audited):
    rate = config["preproc"]["fs_target"]
    settings = config["epochs"]
    samples = round(rate * settings["epoch_s"])
    rows = []
    subjects = [row["subject"] for row in audited]
    for subject in subjects:
        with np.load(cache / f"{subject}_broadband.npz") as data:
            rows.extend(epoch_rows(subject, data["referenced"], samples, rate, float(data["offset"]),
                                   settings["reject_ptp_uv"], settings["flat_uv"]))
    if not rows:
        raise GateError("G2: no complete epochs in any recording")
    frame = pd.DataFrame(rows)
    valid = frame.loc[~frame.rejected].groupby("subject").size().reindex(subjects, fill_value=0)
    append_report(
        "## Label-blind epoch QC\n\n"
        f"- Max epoch peak-to-peak (µV): {describe(frame.max_ptp_uv)}.\n"
        f"- Min epoch peak-to-peak (µV): {describe(frame.min_ptp_uv)}.\n"
        f"- Valid epochs: {valid.describe().to_dict()}.\n"
        f"- Rejected epochs by reason: {frame.loc[frame.rejected, 'reason'].value_counts().to_dict()}."
    )
    # Freeze only after the outcome-independent QC distribution is available.
    minimum = settings["min_valid_epochs"]
    if minimum is None:
        minimum = max(10, int(valid.quantile(0.05)))
        settings["min_valid_epochs"] = minimum
    retained = valid[valid >= minimum]
    if retained.empty:
        raise GateError(f"G2: no subject meets the minimum of {minimum} valid epochs")
    if settings["n_epochs_fixed"] is None:
        settings["n_epochs_fixed"] = int(retained.min())
        settings["justification"] = (
            "Keep the prespecified 150 µV high and 1 µV flat thresholds. Exclude subjects below "
            "the floored fifth percentile of label-blind valid counts, with a floor of 10 epochs "
            "(40 s), and use the minimum retained count for equal temporal sampling."
        )
        tmp = CONFIG.with_suffix(".yaml.tmp")
        tmp.write_text(yaml.safe_dump(config, sort_keys=False))
        tmp.replace(CONFIG)
    fixed = settings["n_epochs_fixed"]
    if not minimum <= fixed <= retained.min():
        raise GateError(f"G2: fixed count {fixed} is incompatible with minimum {minimum} and valid counts")
    frame["selected_fixed"] = False
    for subject in retained.index:
        indices = frame.index[(frame.subject == subject) & ~frame.rejected]
        frame.loc[evenly_spaced(indices, fixed), "selected_fixed"] = True
    frame.to_parquet(cache / "epoch_meta.parquet", index=False)
    excluded = valid[valid < minimum]
    append_report(
        f"Frozen QC settings {settings}.\n\n"
        + "\n".join(f"- Excluded {subject}: {count} valid epochs below {minimum}."
                    for subject, count in excluded.items())
    )
    people = cohort(raw).set_index("participant_id")
    losses, rejection = {}, {}
    for group in LABELS:
        ids = people.index[people.GROUP == group]
        losses[group] = len(excluded.index.intersection(ids)) / len(ids)
        group_epochs = frame[frame.subject.isin(ids)]
        rejection[group] = float(group_epochs.rejected.mean())
        append_report(f"- {group}: excluded {round(losses[group] * len(ids))}/{len(ids)}, "
                      f"rejected {rejection[group]:.1%} of epochs, retained "
                      f"{describe(retained.loc[retained.index.intersection(ids)])} valid epochs per subject.")
    if abs(rejection["HC"] - rejection["PD"]) >= 0.10:
        append_report("Artifact confound flag: pooled group rejection rates differ by at least 10 percentage points.")
    if max(losses.values()) > 0.10 or abs(losses["HC"] - losses["PD"]) >= 0.10:
        append_report(f"QC flag for excessive or imbalanced exclusions: {losses}. The approved resume treats this as a finding.")
    write_json(cache / "qc_pass.json", {"subjects": retained.index.tolist(), "config_hash": config_hash()})


def config_hash():
    return hashlib.sha256(CONFIG.read_bytes()).hexdigest()


def cached_qc(cache):
    decision = json.loads((cache / "qc_pass.json").read_text())
    if decision["config_hash"] != config_hash():
        raise GateError("QC settings changed after freeze; rerun QC before using the cache")
    return decision["subjects"]


def covariances(cache, config):
    from scipy.signal import welch
    from src.phase0_cov import filter_bank

    frame = pd.read_parquet(cache / "epoch_meta.parquet")
    rate = config["preproc"]["fs_target"]
    count = round(rate * config["epochs"]["epoch_s"])
    conditions = []
    for subject in cached_qc(cache):
        epochs = frame.loc[(frame.subject == subject) & ~frame.rejected]
        indices = epochs.epoch_index.to_numpy()
        fixed = epochs.loc[epochs.selected_fixed, "epoch_index"].to_numpy()
        with np.load(cache / f"{subject}_broadband.npz") as data:
            try:
                cov, shrinkage, condition = filter_bank(data["projected"], rate, count, indices,
                                                       config["bands"], config["covariance"]["min_eig_tol"])
            except GateError as error:
                raise GateError(f"{subject}: {error}") from error
            hz, psd = welch(data["referenced"], fs=rate, nperseg=min(4 * rate, data["referenced"].shape[-1]))
        conditions.extend(condition.ravel())
        np.savez(cache / f"{subject}_cov.npz", covariances=cov, epoch_indices=indices,
                 fixed_epoch_indices=fixed, bands=list(config["bands"]),
                 shrinkage=shrinkage, config_hash=config_hash())
        wanted = (hz >= 0.5) & (hz <= 45)
        np.savez(cache / f"{subject}_psd.npz", hz=hz[wanted], psd=psd[:, wanted])
    append_report(f"## Covariance cache\n\nCondition number distribution: {describe(conditions)}.")
    write_json(cache / "cov_pass.json", {"config_hash": config_hash()})


def split_labels(raw, cache):
    people = cohort(raw).set_index("participant_id")
    return {subject: LABELS[people.at[subject, "GROUP"]] for subject in cached_qc(cache)}


def create_splits(raw, cache, config, manifest):
    require_covariances(cache)
    folds = make_splits(split_labels(raw, cache), seed=config["seed"], **config["splits"])
    payload = {"dataset": "ds004584", "seed": config["seed"], "folds": folds, "config_hash": config_hash()}
    if manifest.exists():
        if json.loads(manifest.read_text()) != payload:
            raise GateError("Existing split manifest differs from current P0 configuration")
    else:
        write_json(manifest, payload)


def require_covariances(cache):
    state = json.loads((cache / "cov_pass.json").read_text())
    if state["config_hash"] != config_hash():
        raise GateError("Covariance cache does not match the frozen configuration")


def smoke(raw, cache, config, manifest):
    from threadpoolctl import threadpool_limits
    from src.phase0_b0 import evaluate, subject_means
    from src.phase0_cov import check_covariances

    require_covariances(cache)
    labels = split_labels(raw, cache)
    stored = json.loads(manifest.read_text())
    if stored["config_hash"] != config_hash() or stored["folds"] != make_splits(
        labels, seed=config["seed"], **config["splits"]
    ):
        raise GateError("Split manifest does not match frozen configuration and cohort")
    folds = stored["folds"]
    seed, settings = config["seed"], config["smoke"]
    means = {}
    with threadpool_limits(limits=1):
        for subject in labels:
            with np.load(cache / f"{subject}_cov.npz") as data:
                if str(data["config_hash"]) != config_hash():
                    raise GateError(f"{subject}: covariance config hash differs")
                fixed = np.isin(data["epoch_indices"], data["fixed_epoch_indices"])
                check_covariances(data["covariances"], config["covariance"]["min_eig_tol"])
                means[subject] = subject_means(data["covariances"][:, fixed])
        observed = evaluate(means, labels, folds, settings["regularization"], seed)
        repeated = evaluate(means, labels, folds, settings["regularization"], seed)
        pd.testing.assert_frame_equal(pd.DataFrame(observed), pd.DataFrame(repeated),
                                      check_exact=False, atol=settings["reproducibility_atol"], rtol=0)
        rng = np.random.default_rng(seed)
        subjects = sorted(labels)
        permutation_ba = []
        for _ in range(settings["permutations"]):
            shuffled = dict(zip(subjects, rng.permutation([labels[subject] for subject in subjects])))
            shuffled_folds = make_splits(shuffled, seed=seed, **config["splits"])
            null = evaluate(means, shuffled, shuffled_folds, settings["regularization"], seed, ba_only=True)
            permutation_ba.append(float(np.mean([row["ba"] for row in null])))
    metrics = pd.DataFrame(observed).drop(columns=["C", "fold"])
    by_repeat = metrics.groupby("repeat").mean()
    null_mean = float(np.mean(permutation_ba))
    passed = null_mean <= settings["permutation_max_mean_ba"]
    write_json(RESULT, {"config_hash": config_hash(), "folds": observed,
                        "by_repeat": by_repeat.reset_index().to_dict("records"),
                        "mean": by_repeat.mean().to_dict(), "permutation_ba": permutation_ba,
                        "permutation_mean_ba": null_mean, "permutation_passed": passed,
                        "reproducibility_atol": settings["reproducibility_atol"]})
    if not passed:
        raise GateError(f"Permutation mean BA {null_mean:.4f} exceeds configured chance band")
    append_report(f"## B0 smoke\n\nReproducibility and permutation passed. Mean shuffled BA {null_mean:.4f}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["all", "download", "audit", "preprocess", "qc", "covariance", "splits", "smoke", "resume"])
    stage = parser.parse_args().stage
    config = yaml.safe_load(CONFIG.read_text())
    if config["labels"] != LABELS:
        raise ValueError("Parkinson label mapping must be HC=0 and PD=1")
    raw = ROOT / config["paths"]["raw"]
    cache = ROOT / config["paths"]["cache"]
    manifest = ROOT / config["paths"]["manifests"] / "pd_ds004584_splits.json"
    stages = ["download", "audit", "preprocess", "qc", "covariance", "splits", "smoke"]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if not REPORT.exists():
        REPORT.write_text("# Parkinson P0 audit\n")
    cache.mkdir(parents=True, exist_ok=True)
    try:
        if stage != "all" and stage != "download" and verify_pd():
            raise GateError("Locked raw dataset verification failed")
        selected = {"all": stages, "resume": stages[1:6]}.get(stage, [stage])
        for current in selected:
            print(f"Parkinson P0 {stages.index(current) + 1}/7 {current}", flush=True)
            if current == "download":
                if fetch_pd():
                    raise GateError("Locked raw dataset verification failed")
            elif current == "audit":
                (cache / "audit_pass.json").unlink(missing_ok=True)
                audit(raw, cache, config)
            else:
                audit_path = cache / "audit_pass.json"
                if not audit_path.exists():
                    raise GateError("G1 audit has no pass record")
                audited = json.loads(audit_path.read_text())
                if current == "preprocess":
                    for name in ("qc_pass.json", "cov_pass.json"):
                        (cache / name).unlink(missing_ok=True)
                    prepare(raw, cache, config, audited)
                elif current == "qc":
                    for name in ("qc_pass.json", "cov_pass.json"):
                        (cache / name).unlink(missing_ok=True)
                    qc(raw, cache, config, audited)
                elif current == "covariance":
                    (cache / "cov_pass.json").unlink(missing_ok=True)
                    covariances(cache, config)
                elif current == "splits":
                    create_splits(raw, cache, config, manifest)
                elif current == "smoke":
                    smoke(raw, cache, config, manifest)
    except Exception as error:
        append_report(f"## P0 stopped\n\n{type(error).__name__}: {error}")
        print(f"P0 stopped: {error}. Report: {REPORT}", file=sys.stderr)
        return 1
    print(f"P0 stage {stage} passed. Report: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

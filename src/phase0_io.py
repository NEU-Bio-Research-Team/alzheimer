"""Parkinson-specific BIDS metadata and montage handling."""

import json
from pathlib import Path

import pandas as pd

LABELS = {"HC": 0, "PD": 1}
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


class GateError(ValueError):
    """A P0 stop condition."""


def read_table(path):
    return pd.read_csv(path, sep="\t", keep_default_na=False, dtype=str)


def canonical_channels(root):
    paths = sorted(root.glob("sub-*/**/*_channels.tsv"))
    if not paths:
        raise GateError(f"No ds004504 channel tables under {root}")
    orders = set()
    for path in paths:
        if "eeg" in path.parts:
            rows = read_table(path)
            orders.add(tuple(rows.loc[rows.type.str.upper() == "EEG", "name"]))
    if len(orders) != 1 or len(next(iter(orders), ())) != 19:
        raise GateError("ds004504 does not have one consistent 19-channel EEG order")
    return list(orders.pop()), paths[0]


def channel_mapping(names, canonical, reference):
    if str(reference).strip().casefold() != "pz":
        raise GateError(f"Expected an unambiguous Pz recording reference, found {reference!r}")
    mapped = [ALIASES.get(name, name) for name in names]
    if len(mapped) != len(set(mapped)):
        raise GateError("Ambiguous channel aliases")
    add_pz = "Pz" in canonical and "Pz" not in mapped
    missing = set(canonical) - set(mapped) - ({"Pz"} if add_pz else set())
    if missing:
        raise GateError(f"Missing canonical EEG channels: {sorted(missing)}")
    return dict(zip(names, mapped)), add_pz


def read_recording(root, path):
    from mne_bids import get_bids_path_from_fname, read_raw_bids

    bids = get_bids_path_from_fname(path)
    return read_raw_bids(bids.update(root=root), verbose="ERROR")


def recordings(root):
    return sorted(
        path for path in root.glob("sub-*/**/*_eeg.*")
        if path.suffix in {".set", ".vhdr", ".edf", ".bdf"}
    )


def sidecars(path):
    prefix = str(path).rsplit("_eeg.", 1)[0]
    meta = json.loads(Path(prefix + "_eeg.json").read_text())
    channels = read_table(Path(prefix + "_channels.tsv"))
    event_path = Path(prefix + "_events.tsv")
    events = read_table(event_path) if event_path.is_file() else None
    return meta, channels, events


def eye_condition(meta, events):
    descriptions = [str(meta.get(key, "")) for key in
                    ("Eyes", "EyesCondition", "EyeCondition", "TaskName", "TaskDescription", "Instructions")]
    if events is not None:
        for key in ("trial_type", "value"):
            if key in events:
                descriptions.extend(events[key])
    matches = set()
    for value in descriptions:
        value = value.casefold().replace("_", " ").replace("-", " ")
        for state in ("open", "closed"):
            if value.strip() == state or f"eyes {state}" in value:
                matches.add(state)
    return next(iter(matches)) if len(matches) == 1 else "unknown or ambiguous"


def medication_states(people):
    columns = [col for col in people if col.casefold() in
               {"medication", "medication_state", "medication_status"}]
    if len(columns) == 1:
        return people[columns[0]].str.strip().str.upper().replace("", "UNKNOWN")
    return pd.Series("UNKNOWN", index=people.index)


def eeglab_header(path):
    """Read original EEGLAB channel names, types, and reference fields."""
    from pymatreader import read_mat

    payload = read_mat(path, variable_names=["EEG", "chanlocs", "ref"])
    header = payload.get("EEG", payload)
    channels = header["chanlocs"]
    names = list(channels["labels"])
    refs = [str(value) for value in channels.get("ref", [])]
    types = [str(value) for value in channels.get("type", [""] * len(names))]
    return names, types, str(header.get("ref", "")), refs


def verify_pz_reference(sidecar_ref, header_ref, electrode_refs):
    """Accept a named Pz sidecar with either matching or nonspecific header fields."""
    if str(sidecar_ref).strip().casefold() != "pz":
        raise GateError(f"Unresolved original reference in EEG JSON: {sidecar_ref!r}")
    nonspecific = {"", "[]", "n/a", "none", "common"}
    conflicting = sorted({ref for ref in [header_ref, *electrode_refs]
                          if ref.strip().casefold() not in nonspecific | {"pz"}})
    if conflicting:
        raise GateError(f"Reference conflict: EEG JSON Pz versus EEGLAB {conflicting}")
    return "Pz"


def inspect_montage(header_names, header_types, channels, canonical, reference):
    """Select channel names agreed by both original inventories, logging inferred EEG types."""
    side_names = channels.name.tolist()
    if len(header_names) != len(set(header_names)) or len(side_names) != len(set(side_names)):
        raise GateError("Duplicate names in an original channel inventory")

    def index_names(names):
        result = {}
        for name in names:
            mapped = ALIASES.get(name, name)
            if mapped in canonical:
                if mapped in result:
                    raise GateError(f"Duplicate mapping to canonical electrode {mapped}")
                result[mapped] = name
        return result

    header_map = index_names(header_names)
    side_map = index_names(side_names)
    if header_map != side_map:
        difference = sorted(key for key in header_map.keys() | side_map.keys()
                            if header_map.get(key) != side_map.get(key))
        raise GateError(f"Unresolved canonical electrode entries across header and channels.tsv: {difference}")
    available = list(header_map.values())
    _, add_pz = channel_mapping(available, canonical, reference)
    header_by_name = dict(zip(header_names, header_types))
    side_by_name = dict(zip(side_names, channels.type))
    unknown = {"", "[]", "n/a", "unknown"}
    evidence = []
    for mapped in canonical:
        if mapped not in header_map:
            continue
        name = header_map[mapped]
        raw_type, side_type = header_by_name[name], side_by_name[name]
        provided = {value.strip().casefold() for value in (raw_type, side_type)} - unknown
        if provided - {"eeg"}:
            raise GateError(f"Canonical EEG electrode {mapped} has incompatible types: {sorted(provided)}")
        evidence.append({
            "original_name": name, "canonical_name": mapped,
            "header_type": raw_type, "channels_tsv_type": side_type,
            "harmonized_type": "EEG", "inferred": not provided,
        })
    return available, add_pz, evidence

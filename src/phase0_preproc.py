"""Continuous FIR filtering, average reference and zero-sum projection."""

import numpy as np

from src.phase0_io import GateError, channel_mapping


def zero_sum_basis(n=19):
    # Helmert contrasts give a fixed orientation without a degenerate SVD.
    basis = np.zeros((n, n - 1))
    for index in range(1, n):
        scale = np.sqrt(index * (index + 1))
        basis[:index, index - 1] = 1 / scale
        basis[index, index - 1] = -index / scale
    return basis


def order_channels(data, names, canonical, reference):
    mapping, add_pz = channel_mapping(names, canonical, reference)
    if add_pz:
        data = np.vstack((data, np.zeros(data.shape[-1])))
        mapping["Pz"] = "Pz"
    positions = {name: index for index, name in enumerate(mapping.values())}
    return data[[positions[name] for name in canonical]], add_pz


def reference_project(data, basis):
    referenced = data - data.mean(axis=0)
    return referenced, basis.T @ referenced


def rest_window(events, duration, trim):
    segments = []
    if events is not None:
        for row in events.to_dict("records"):
            kind = row.get("trial_type", row.get("value", "")).casefold().replace("_", " ")
            if kind in {"rest", "resting state", "eyes open", "rest eyes open"} and row["duration"] not in {"", "n/a", "0"}:
                start = float(row["onset"])
                end = start + float(row["duration"])
                if end > start:
                    segments.append((start, end))
    if len(segments) > 1:
        raise GateError("Multiple marked rest segments require an explicit segmentation rule")
    start, end = segments[0] if segments else (trim, duration - trim)
    if not 0 <= start < end <= duration:
        raise GateError(f"Invalid rest interval [{start}, {end}) for duration {duration}")
    return start, end, "events" if segments else "trim edges"


def preprocess(raw, canonical, reference, events, settings, basis, source_names):
    from mne.filter import filter_data, resample

    data, add_pz = order_channels(raw.get_data(picks=source_names), source_names, canonical, reference)
    rate = raw.info["sfreq"]
    start, stop, rule = rest_window(events, raw.n_times / rate, settings["trim_edges_s"])
    first, last = round(start * rate), round(stop * rate)
    data = filter_data(data[:, first:last], rate, *settings["bandpass_hz"], phase="zero", verbose=False)
    data = resample(data, up=settings["fs_target"], down=rate, verbose=False)
    referenced, projected = reference_project(data, basis)
    if (not np.isfinite(projected).all() or not np.isfinite(referenced).all()
            or not np.allclose(referenced.sum(axis=0), 0, atol=1e-12, rtol=0)
            or not np.allclose(basis @ projected, referenced, atol=1e-12, rtol=1e-10)
            or np.linalg.matrix_rank(projected) != len(canonical) - 1):
        raise GateError("Numerical integrity failure after average reference and projection")
    return referenced, projected, first / rate, add_pz, rule

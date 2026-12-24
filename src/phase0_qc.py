"""Label-blind epoch QC and deterministic temporal subsampling."""

import numpy as np


def epoch_rows(subject, referenced, epoch_samples, rate, offset, reject_ptp_uv, flat_uv):
    for index, start in enumerate(range(0, referenced.shape[-1] - epoch_samples + 1, epoch_samples)):
        block = referenced[:, start:start + epoch_samples]
        ptp = np.ptp(block, axis=1) * 1e6
        reasons = []
        if not np.isfinite(ptp).all():
            reasons.append("nonfinite")
        if np.any(ptp > reject_ptp_uv):
            reasons.append("high peak-to-peak")
        if np.any(ptp < flat_uv):
            reasons.append("flat")
        yield {
            "subject": subject, "epoch_index": index, "start_s": offset + start / rate,
            "rejected": bool(reasons), "reason": "; ".join(reasons),
            "max_ptp_uv": float(ptp.max()), "min_ptp_uv": float(ptp.min()),
        }


def evenly_spaced(valid, count):
    if not 0 < count <= len(valid):
        raise ValueError("Fixed epoch count must be positive and no greater than valid count")
    return np.asarray(valid)[np.linspace(0, len(valid) - 1, count).round().astype(int)]

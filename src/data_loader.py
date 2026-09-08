from pathlib import Path


def load_bids_eeg(subject_path: str | Path) -> dict:
    """Validate subject path and return a lightweight descriptor placeholder."""
    path = Path(subject_path)
    if not path.exists():
        raise FileNotFoundError(f"BIDS subject path not found: {path}")
    return {"subject_path": str(path), "status": "ready"}

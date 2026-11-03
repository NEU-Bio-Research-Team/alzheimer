"""Shared QC and compact subject-level CNN evaluation for resting EEG."""

from __future__ import annotations

from dataclasses import dataclass
import copy
import json
from pathlib import Path
from typing import Any, Sequence

import mne
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.biology_guided import _channel_indices
from src.e2_epoch_aggregation import _usable_interval


@dataclass
class WindowTaskData:
    participant_ids: np.ndarray
    labels: np.ndarray
    windows: list[np.ndarray]
    diagnostics: pd.DataFrame
    metadata: pd.DataFrame


def _require_torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    except ImportError as error:
        raise ImportError(
            "The compact CNN requires PyTorch. Install the repository's declared "
            "torch dependency before running the benchmark."
        ) from error
    return torch, nn, DataLoader, Dataset, WeightedRandomSampler


def _window_qc(
    windows: np.ndarray, qc: dict[str, Any]
) -> tuple[np.ndarray, dict[str, int | float]]:
    if windows.ndim != 3:
        raise ValueError("Expected windows with shape (n_windows, n_channels, n_samples)")
    scale = 1e6
    rms_uv = np.sqrt(np.mean(np.square(windows), axis=-1)) * scale
    ptp_uv = np.ptp(windows, axis=-1) * scale
    std_uv = np.std(windows, axis=-1) * scale
    bad_channel = (
        (std_uv < float(qc["flat_channel_std_min_uv"]))
        | (rms_uv > float(qc["channel_rms_max_uv"]))
        | (ptp_uv > float(qc["channel_ptp_max_uv"]))
    )
    bad_window = np.any(bad_channel, axis=1)
    retained = windows[~bad_window]
    return retained, {
        "n_windows_input": int(len(windows)),
        "n_windows_rejected": int(bad_window.sum()),
        "n_windows_retained": int((~bad_window).sum()),
        "n_channels_rejected": int(bad_channel.sum()),
        "max_window_rms_uv": float(np.max(rms_uv)) if rms_uv.size else float("nan"),
        "median_window_rms_uv": float(np.median(rms_uv)) if rms_uv.size else float("nan"),
        "max_window_ptp_uv": float(np.max(ptp_uv)) if ptp_uv.size else float("nan"),
    }


def load_subject_windows(
    eeg_path: Path,
    events_path: Path | None,
    canonical_channels: Sequence[str],
    source_mapping: dict[str, str],
    preprocessing: dict[str, Any],
    qc: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
    picks = _channel_indices(raw.ch_names, canonical_channels, source_mapping)
    input_sfreq = float(raw.info["sfreq"])
    target_sfreq = float(preprocessing["sampling_rate_hz"])
    raw.pick(picks)
    if input_sfreq != target_sfreq:
        raw.resample(target_sfreq, npad="auto", verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    data = raw.get_data()
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite EEG input: {eeg_path}")
    low, high = map(float, preprocessing["filter_hz"])
    filtered = signal.sosfiltfilt(
        signal.butter(4, (low, high), btype="bandpass", fs=sfreq, output="sos"),
        data,
        axis=-1,
    )
    start, stop = _usable_interval(
        events_path, raw.n_times / sfreq, float(preprocessing["settling_seconds"])
    )
    samples = int(round(sfreq * float(preprocessing["epoch_duration_seconds"])))
    first = int(np.ceil(start * sfreq - 1e-10))
    last = int(np.floor(stop * sfreq + 1e-10))
    available = max(0, last - first)
    count = available // samples
    if count < 2:
        raise ValueError(f"Recording contains too few complete windows: {eeg_path}")
    end = first + count * samples
    windows = filtered[:, first:end].reshape(
        filtered.shape[0], count, samples
    ).transpose(1, 0, 2).astype(np.float32)
    diagnostics: dict[str, Any] = {
        "input_sfreq_hz": input_sfreq,
        "harmonized_sfreq_hz": sfreq,
        "signal_units": "V (MNE SI units)",
        "n_channels": len(canonical_channels),
        "canonical_channel_order": "|".join(canonical_channels),
        "channel_source_order": "|".join(
            source_mapping.get(channel, channel) for channel in canonical_channels
        ),
        "n_windows_input": count,
        "tail_dropped_samples": available - count * samples,
        "recording_duration_seconds": raw.n_times / sfreq,
    }
    if qc is None:
        diagnostics.update(
            {
                "n_windows_rejected": 0,
                "n_windows_retained": count,
                "n_channels_rejected": 0,
                "qc_mode": "none",
            }
        )
    else:
        windows, qc_diagnostics = _window_qc(windows, qc)
        diagnostics.update(qc_diagnostics)
        diagnostics["qc_mode"] = "shared_fixed_thresholds"
    if len(windows) < 2 and qc is None:
        raise ValueError(f"QC retained too few windows: {eeg_path}")
    return windows, diagnostics


def prepare_window_task(
    dataset: str,
    raw_root: Path,
    participants: pd.DataFrame,
    task_config: dict[str, Any],
    preprocessing: dict[str, Any],
    participant_ids: Sequence[str],
    qc: dict[str, Any] | None,
) -> WindowTaskData:
    selected = participants.copy()
    selected["participant_id"] = selected["participant_id"].astype(str)
    selected = selected.set_index("participant_id").loc[list(map(str, participant_ids))]
    canonical = tuple(preprocessing["channel_mapping"]["canonical"])
    mapping = {
        str(key): str(value)
        for key, value in preprocessing["channel_mapping"][dataset].items()
    }
    rows, labels, windows_by_subject, diagnostics = [], [], [], []
    for participant_id, row in selected.iterrows():
        eeg_path = raw_root / participant_id / "eeg" / (
            f"{participant_id}_task-{task_config['task']}_eeg.set"
        )
        events_path = eeg_path.with_name(eeg_path.name.replace("_eeg.set", "_events.tsv"))
        windows, subject_diagnostics = load_subject_windows(
            eeg_path,
            events_path if events_path.is_file() else None,
            canonical,
            mapping,
            preprocessing,
            qc,
        )
        subject_diagnostics["participant_id"] = participant_id
        subject_diagnostics["dataset"] = dataset
        windows_by_subject.append(windows)
        labels.append(int(task_config["label_map"][str(row[task_config["label_column"]])]))
        diagnostics.append(subject_diagnostics)
        rows.append(row.to_dict())
    metadata = pd.DataFrame(rows)
    metadata.insert(0, "participant_id", list(map(str, participant_ids)))
    return WindowTaskData(
        participant_ids=np.asarray(participant_ids, dtype=str),
        labels=np.asarray(labels, dtype=int),
        windows=windows_by_subject,
        diagnostics=pd.DataFrame(diagnostics),
        metadata=metadata,
    )


def save_window_archive(data: WindowTaskData, path: Path, fingerprint: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.cumsum([0, *[len(windows) for windows in data.windows]])
    packed = np.concatenate(data.windows, axis=0)
    np.savez_compressed(
        path,
        packed=packed,
        offsets=offsets,
        participant_ids=data.participant_ids,
        labels=data.labels,
        fingerprint=np.asarray(fingerprint),
    )
    data.diagnostics.to_csv(path.with_name(path.stem + "_diagnostics.csv"), index=False)
    data.metadata.to_csv(path.with_name(path.stem + "_metadata.csv"), index=False)


def load_window_archive(path: Path, expected_fingerprint: str) -> WindowTaskData:
    with np.load(path, allow_pickle=False) as archive:
        actual = str(archive["fingerprint"].item())
        if actual != expected_fingerprint:
            raise ValueError(f"Window archive fingerprint mismatch: {path}")
        packed = archive["packed"].astype(np.float32)
        offsets = archive["offsets"].astype(int)
        participant_ids = archive["participant_ids"].astype(str)
        labels = archive["labels"].astype(int)
    diagnostics = pd.read_csv(path.with_name(path.stem + "_diagnostics.csv"))
    metadata = pd.read_csv(path.with_name(path.stem + "_metadata.csv"))
    windows = [
        packed[offsets[index] : offsets[index + 1]]
        for index in range(len(participant_ids))
    ]
    return WindowTaskData(participant_ids, labels, windows, diagnostics, metadata)


def _subject_split(
    labels: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels))


def _window_indices(
    subject_indices: np.ndarray,
    windows: Sequence[np.ndarray],
    max_windows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    selected_subjects, selected_windows = [], []
    for subject_index in subject_indices:
        count = len(windows[subject_index])
        chosen = np.arange(count)
        if max_windows and count > max_windows:
            chosen = rng.choice(chosen, size=max_windows, replace=False)
        selected_subjects.extend([subject_index] * len(chosen))
        selected_windows.extend(chosen.tolist())
    return np.asarray(selected_subjects, dtype=int), np.asarray(selected_windows, dtype=int)


def _make_model(
    n_channels: int, n_times: int, n_classes: int, use_se: bool
):
    torch, nn, *_ = _require_torch()

    class SEBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            hidden = max(4, channels // 4)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.net = nn.Sequential(
                nn.Conv2d(channels, hidden, 1),
                nn.ReLU(),
                nn.Conv2d(hidden, channels, 1),
                nn.Sigmoid(),
            )

        def forward(self, value):
            return value * self.net(self.pool(value))

    class ShallowConvNetLite(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal = nn.Conv2d(1, 16, (1, 25), padding=(0, 12), bias=False)
            self.spatial = nn.Conv2d(16, 16, (n_channels, 1), groups=16, bias=False)
            self.norm = nn.BatchNorm2d(16)
            self.se = SEBlock(16) if use_se else nn.Identity()
            self.pool = nn.AvgPool2d((1, 50), stride=(1, 25))
            self.dropout = nn.Dropout(0.5)
            with torch.no_grad():
                probe = torch.zeros(1, 1, n_channels, n_times)
                features = self._features(probe)
            self.classifier = nn.Linear(int(features.shape[1]), n_classes)

        def _features(self, value):
            value = self.temporal(value)
            value = self.spatial(value)
            value = self.norm(value)
            value = self.se(value)
            value = torch.square(value)
            value = self.pool(value)
            value = torch.log(torch.clamp(value, min=1e-6))
            return value.flatten(1)

        def forward(self, value):
            return self.classifier(self.dropout(self._features(value)))

    return ShallowConvNetLite()


def _subject_probabilities(model, windows: Sequence[np.ndarray], device):
    torch, _, DataLoader, Dataset, _ = _require_torch()

    class WindowDataset(Dataset):
        def __init__(self, values):
            self.values = values

        def __len__(self):
            return len(self.values)

        def __getitem__(self, index):
            return torch.from_numpy(self.values[index])

    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(windows), 128):
            batch = torch.stack(
                [WindowDataset(windows[start : start + 128])[index]
                 for index in range(min(128, len(windows) - start))]
            ).to(device)
            output.append(torch.softmax(model(batch.unsqueeze(1)), dim=1).cpu().numpy())
    return np.mean(np.concatenate(output, axis=0), axis=0)


def _train_one(
    data: WindowTaskData,
    train_subjects: np.ndarray,
    valid_subjects: np.ndarray,
    n_classes: int,
    use_se: bool,
    seed: int,
    config: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    torch, nn, DataLoader, Dataset, WeightedRandomSampler = _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_subject_ids, train_window_ids = _window_indices(
        train_subjects, data.windows, int(config["max_train_windows_per_subject"]), seed
    )
    valid_subject_ids, valid_window_ids = _window_indices(
        valid_subjects, data.windows, int(config["max_validation_windows_per_subject"]), seed
    )

    class WindowDataset(Dataset):
        def __init__(self, subject_ids, window_ids):
            self.subject_ids = subject_ids
            self.window_ids = window_ids

        def __len__(self):
            return len(self.subject_ids)

        def __getitem__(self, index):
            subject = self.subject_ids[index]
            return (
                torch.from_numpy(data.windows[subject][self.window_ids[index]]),
                torch.tensor(data.labels[subject], dtype=torch.long),
            )

    train_dataset = WindowDataset(train_subject_ids, train_window_ids)
    valid_dataset = WindowDataset(valid_subject_ids, valid_window_ids)
    class_counts = np.bincount(data.labels[train_subject_ids], minlength=n_classes)
    weights = 1.0 / np.maximum(class_counts, 1)
    sampler = WeightedRandomSampler(
        torch.from_numpy(weights[data.labels[train_subject_ids]]).double(),
        len(train_dataset),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        sampler=sampler,
        num_workers=0,
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=int(config["batch_size"]), shuffle=False, num_workers=0
    )
    model = _make_model(
        data.windows[0].shape[1], data.windows[0].shape[2], n_classes, use_se
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"])
    )
    criterion = nn.CrossEntropyLoss()
    best_state = None
    best_loss = float("inf")
    stale = 0
    history = []
    for epoch in range(int(config["max_epochs"])):
        model.train()
        train_losses = []
        for batch, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch.unsqueeze(1).to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        valid_losses = []
        with torch.no_grad():
            for batch, labels in valid_loader:
                valid_losses.append(
                    float(
                        criterion(
                            model(batch.unsqueeze(1).to(device)), labels.to(device)
                        ).cpu()
                    )
                )
        valid_loss = float(np.mean(valid_losses))
        history.append(
            {"epoch": epoch + 1, "train_loss": float(np.mean(train_losses)), "validation_loss": valid_loss}
        )
        if valid_loss < best_loss - float(config["minimum_delta"]):
            best_loss = valid_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= int(config["patience"]):
                break
    if best_state is None:
        raise RuntimeError("CNN validation early stopping never recorded a model state")
    model.load_state_dict(best_state)
    return model, {
        "epochs_run": len(history),
        "best_validation_loss": best_loss,
        "history": history,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "device": str(device),
    }


def _metrics(labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray, classes: np.ndarray):
    result = {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": json.dumps(confusion_matrix(labels, predictions, labels=classes).tolist()),
    }
    for label in classes:
        result[f"recall_class_{int(label)}"] = float(
            np.mean(predictions[labels == label] == label)
        )
    if len(classes) == 2:
        result["auroc"] = float(roc_auc_score(labels, probabilities[:, 1]))
    else:
        result["auroc"] = float(
            roc_auc_score(labels, probabilities, labels=classes, multi_class="ovr", average="macro")
        )
    return result


def evaluate_cnn(
    data: WindowTaskData,
    evaluation: dict[str, Any],
    use_se: bool,
    seed_offset: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    classes = np.unique(data.labels)
    result_rows, prediction_rows = [], []
    for repeat in range(int(evaluation["repeats"])):
        splits = _subject_split(
            data.labels, int(evaluation["outer_splits"]), int(evaluation["split_seed"]) + repeat
        )
        for fold, (train_valid, test_subjects) in enumerate(splits):
            validation_split = _subject_split(
                data.labels[train_valid], 5, int(evaluation["split_seed"]) + repeat * 100 + fold
            )
            train_local, valid_local = validation_split[0]
            train_subjects = train_valid[train_local]
            valid_subjects = train_valid[valid_local]
            for seed in evaluation["seeds"]:
                model, training = _train_one(
                    data,
                    train_subjects,
                    valid_subjects,
                    len(classes),
                    use_se,
                    int(seed) + seed_offset,
                    evaluation,
                )
                probabilities = np.vstack(
                    [_subject_probabilities(model, data.windows[index], training["device"])
                     for index in test_subjects]
                )
                predictions = classes[np.argmax(probabilities, axis=1)]
                common = {
                    "model": "ShallowConvNet-Lite+SE" if use_se else "ShallowConvNet-Lite",
                    "repeat": repeat,
                    "fold": fold,
                    "seed": int(seed),
                    "n_train_subjects": len(train_subjects),
                    "n_validation_subjects": len(valid_subjects),
                    "n_test_subjects": len(test_subjects),
                    "parameter_count": training["parameter_count"],
                    "epochs_run": training["epochs_run"],
                    "best_validation_loss": training["best_validation_loss"],
                    "device": training["device"],
                }
                result_rows.append(
                    {
                        **common,
                        **_metrics(data.labels[test_subjects], predictions, probabilities, classes),
                    }
                )
                for position, subject_index in enumerate(test_subjects):
                    prediction_rows.append(
                        {
                            **common,
                            "participant_id": str(data.participant_ids[subject_index]),
                            "true_label": int(data.labels[subject_index]),
                            "predicted_label": int(predictions[position]),
                            "probabilities": json.dumps(probabilities[position].tolist()),
                            "class_order": json.dumps(classes.tolist()),
                        }
                    )
    return pd.DataFrame(result_rows), pd.DataFrame(prediction_rows)

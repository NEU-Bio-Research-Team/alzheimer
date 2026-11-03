import numpy as np
import pandas as pd
import pytest

from src.compact_cnn import (
    WindowTaskData,
    _subject_probabilities,
    _window_qc,
    _make_model,
    save_window_archive,
    load_window_archive,
)


def test_window_qc_rejects_flat_and_large_windows():
    windows = np.ones((3, 18, 100), dtype=np.float32)
    windows[1] = np.sin(np.linspace(0, 20, 100))[None, :]
    windows[2] = np.sin(np.linspace(0, 20, 100))[None, :] * 1e-6
    kept, diagnostics = _window_qc(
        windows,
        {
            "flat_channel_std_min_uv": 0.05,
            "channel_rms_max_uv": 100.0,
            "channel_ptp_max_uv": 500.0,
        },
    )
    assert diagnostics["n_windows_input"] == 3
    assert diagnostics["n_windows_rejected"] == 2
    assert kept.shape == (1, 18, 100)


def test_window_archive_round_trip(tmp_path):
    data = WindowTaskData(
        participant_ids=np.asarray(["sub-01", "sub-02"]),
        labels=np.asarray([0, 1]),
        windows=[
            np.zeros((2, 18, 20), dtype=np.float32),
            np.ones((3, 18, 20), dtype=np.float32),
        ],
        diagnostics=pd.DataFrame({"participant_id": ["sub-01", "sub-02"]}),
        metadata=pd.DataFrame({"participant_id": ["sub-01", "sub-02"]}),
    )
    path = tmp_path / "windows.npz"
    save_window_archive(data, path, "fingerprint")
    restored = load_window_archive(path, "fingerprint")
    assert restored.participant_ids.tolist() == data.participant_ids.tolist()
    assert [value.shape for value in restored.windows] == [(2, 18, 20), (3, 18, 20)]
    np.testing.assert_array_equal(restored.windows[1], data.windows[1])


def test_cnn_output_and_subject_probability_aggregation():
    pytest.importorskip("torch")
    model = _make_model(18, 100, 2, use_se=True)
    windows = [
        np.zeros((2, 18, 100), dtype=np.float32),
        np.ones((1, 18, 100), dtype=np.float32),
    ]
    probabilities = _subject_probabilities(model, windows[0], "cpu")
    assert probabilities.shape == (2,)
    assert np.isclose(probabilities.sum(), 1.0)

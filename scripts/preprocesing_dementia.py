"""
=============================================================================
PREPROCESSING PIPELINE: DEMENTIA (AD / FTD) vs HEALTHY CONTROLS (HC)
Dataset: OpenNeuro ds004504 (88 subjects: 36 AD + 23 FTD + 29 HC)
Binary Task:
  - Nhãn 0: Healthy Controls (HC - Group 'C', 29 bệnh nhân)
  - Nhãn 1: Dementia (AD - Group 'A' [36] + FTD - Group 'F' [23] = 59 bệnh nhân)
Output: data/03_processed_dementia_vs_hc/
=============================================================================
"""

import os
import sys
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from pathlib import Path
import pandas as pd
import numpy as np
import mne
from mne.preprocessing import ICA, compute_current_source_density
from scipy.stats import kurtosis

# Thiết lập đường dẫn thư mục gốc dự án
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / 'data' / '01_raw' / 'ds004504'
OUTPUT_DIR = PROJECT_ROOT / 'data' / '03_processed_dementia_vs_hc'

# Ánh xạ nhãn: Healthy Control (0) vs Dementia (1)
LABEL_MAP = {
    'C': 0,  # Healthy Controls
    'A': 1,  # Alzheimer's Disease (Dementia)
    'F': 1   # Frontotemporal Dementia (Dementia)
}

LABEL_NAMES = {
    0: 'Healthy Control (HC)',
    1: 'Dementia (AD / FTD)'
}

# Tham số tiền xử lý tín hiệu EEG
L_FREQ, H_FREQ = 1.0, 45.0
NOTCH_FREQ = 50.0
EPOCH_DURATION = 5.0  # Mỗi đoạn 5 giây

def process_single_subject(eeg_file_path, label):
    """
    Tiền xử lý tín hiệu EEG chuẩn Y sinh cho 1 bệnh nhân:
    1. Đọc dữ liệu thô (.set hoặc .edf).
    2. Gắn hệ tọa độ điện cực chuẩn quốc tế standard_1020.
    3. Bộ lọc dải tần (Bandpass 1-45Hz) và lọc Notch khử nhiễu điện lưới (50Hz).
    4. Phân tích thành phần độc lập (FastICA) tự động khử nhiễu chớp mắt và co cơ.
    5. Đạo hàm không gian Laplacian (Current Source Density - CSD) khử hiện tượng Volume Conduction.
    6. Cắt đoạn cố định 5 giây (Epoching).
    """
    try:
        raw = mne.io.read_raw_eeglab(eeg_file_path, preload=True, verbose=False)
    except Exception:
        raw = mne.io.read_raw_edf(eeg_file_path, preload=True, verbose=False)

    # 1. Gắn tọa độ 10-20
    raw.set_montage('standard_1020', match_case=False, on_missing='ignore')

    # 2. Lọc dải thông và Notch
    raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, fir_design='firwin', verbose=False)
    raw.notch_filter(freqs=NOTCH_FREQ, fir_design='firwin', verbose=False)

    # 3. ICA khử nhiễu EOG/EMG
    try:
        ica = ICA(n_components=15, method='fastica', random_state=42, max_iter='auto')
        ica.fit(raw, verbose=False)

        # Khử thành phần Kurtosis > 3.5 (nhiễu gai nhọn/cơ)
        sources = ica.get_sources(raw).get_data()
        kurt = kurtosis(sources, axis=1)
        kurtosis_bads = list(np.where(kurt > 3.5)[0])

        # Khử chớp mắt EOG vùng Fp1, Fp2
        eog_indices, _ = ica.find_bads_eog(raw, ch_name=['Fp1', 'Fp2'], verbose=False)
        ica.exclude = list(set(eog_indices + kurtosis_bads))

        raw_cleaned = raw.copy()
        ica.apply(raw_cleaned, verbose=False)
    except Exception as e:
        print(f"      [Cảnh báo ICA]: {e} -> Giữ nguyên tín hiệu sau lọc bandpass.")
        raw_cleaned = raw.copy()

    # 4. Laplacian CSD (Current Source Density)
    try:
        raw_csd = compute_current_source_density(raw_cleaned)
    except Exception as e:
        print(f"      [Cảnh báo CSD]: {e} -> Dùng raw cleaned.")
        raw_csd = raw_cleaned

    # 5. Cắt đoạn 5 giây (Epoching)
    events = mne.make_fixed_length_events(raw_csd, id=label, duration=EPOCH_DURATION)
    epochs = mne.Epochs(raw_csd, events, event_id=label, tmin=0, tmax=EPOCH_DURATION,
                        baseline=None, preload=True, verbose=False)

    X = epochs.get_data().astype(np.float64)  # (N_epochs, Channels, Times)
    y = epochs.events[:, -1].astype(int)

    return X, y

def main():
    print("=" * 70)
    print("=== TIEN XU LY EEG CHO BAI TOAN DEMENTIA (AD/FTD) vs HEALTHY CONTROLS (HC) ===")
    print("=" * 70)

    participants_file = RAW_DIR / 'participants.tsv'
    if not participants_file.exists():
        # Tìm kiếm fallback trong thư mục data của project
        alt_paths = [
            PROJECT_ROOT / 'data' / 'raw' / 'ds004504' / 'participants.tsv',
            Path('data/01_raw/ds004504/participants.tsv'),
            Path('data/raw/ds004504/participants.tsv')
        ]
        found = False
        for p in alt_paths:
            if p.exists():
                participants_file = p
                found = True
                break
        if not found:
            print(f"[LOI] LỖI: Không tìm thấy file participants.tsv tại {participants_file}")
            print("Vui lòng kiểm tra lại đường dẫn dữ liệu OpenNeuro ds004504!")
            return

    raw_base_dir = participants_file.parent
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[DIR] Thư mục dữ liệu thô: {raw_base_dir}")
    print(f"[DIR] Thư mục lưu kết quả: {OUTPUT_DIR}")

    df = pd.read_csv(participants_file, sep='\t')
    print(f"[INFO] Tổng số bệnh nhân trong metadata: {len(df)}")
    print("Phân bố nhóm:")
    for grp, cnt in df['Group'].value_counts().items():
        mapped_label = LABEL_MAP.get(grp, 'Bỏ qua')
        desc = LABEL_NAMES.get(mapped_label, 'Không xác định')
        print(f"  - Nhóm {grp}: {cnt} người -> Nhãn {mapped_label} ({desc})")

    all_X, all_y, all_groups = [], [], []
    processed_counts = {0: 0, 1: 0}
    subject_counts = {0: 0, 1: 0}

    for idx, row in df.iterrows():
        subj_id = row['participant_id']
        grp = row['Group']

        if grp not in LABEL_MAP:
            continue

        label = LABEL_MAP[grp]
        subj_dir = raw_base_dir / subj_id / 'eeg'
        eeg_files = list(subj_dir.glob('*.set')) + list(subj_dir.glob('*.edf'))

        if len(eeg_files) == 0:
            print(f"  [Bỏ qua] Không tìm thấy file EEG cho {subj_id}")
            continue

        eeg_file = eeg_files[0]
        print(f"[{idx+1}/{len(df)}] Đang xử lý {subj_id} (Nhóm: {grp} -> Nhãn: {label} [{LABEL_NAMES[label]}])...")

        try:
            X, y = process_single_subject(eeg_file, label)
            groups = np.full(y.shape[0], subj_id)

            all_X.append(X)
            all_y.append(y)
            all_groups.append(groups)

            processed_counts[label] += len(y)
            subject_counts[label] += 1
            print(f"      -> Thành công: {len(y)} epochs (Kích thước: {X.shape})")
        except Exception as e:
            print(f"      [LOI] Lỗi khi xử lý {subj_id}: {e}")

    if len(all_X) == 0:
        print("[LOI] Không có dữ liệu nào được trích xuất thành công.")
        return

    X_final = np.concatenate(all_X, axis=0)
    y_final = np.concatenate(all_y, axis=0)
    groups_final = np.concatenate(all_groups, axis=0)

    print("\n" + "=" * 70)
    print("=== TỔNG KẾT TIỀN XỬ LÝ DEMENTIA vs HC ===")
    print("=" * 70)
    print(f"Tensor X      : {X_final.shape} (Epochs, Channels, Times)")
    print(f"Nhãn y        : {y_final.shape}")
    print(f"Bệnh nhân     : {len(np.unique(groups_final))} người")
    print(f"  - HC (Nhãn 0): {subject_counts[0]} người ({processed_counts[0]} epochs)")
    print(f"  - Dementia (Nhãn 1): {subject_counts[1]} người ({processed_counts[1]} epochs)")

    np.save(OUTPUT_DIR / 'X_tensor.npy', X_final)
    np.save(OUTPUT_DIR / 'y_labels.npy', y_final)
    np.save(OUTPUT_DIR / 'groups.npy', groups_final)
    print(f"\n[OK] Đã lưu toàn bộ dữ liệu thành công vào: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()

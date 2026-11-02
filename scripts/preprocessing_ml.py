"""
=============================================================================
PREPROCESSING SCRIPT CHUYÊN BIỆT CHO MACHINE LEARNING (ML)
=============================================================================
Dataset: OpenNeuro ds004504 (88 subjects: 36 AD + 23 FTD + 29 HC)
Mục tiêu:
  1. Đọc và lọc tín hiệu thô với 0.1 Hz High-pass + CSD Spatial Laplacian.
  2. Trích xuất ma trận đặc trưng bảng (Tabular Feature Matrix 2D):
     - Epoch-level: (N_epochs, N_features)
     - Patient-level: (N_subjects, N_features) - Trung bình cộng theo từng bệnh nhân.
  3. Thống kê đặc trưng phong phú: Log PSD, Biomarker Ratios, Spatial Asymmetry,
     APSG/PAPI Topographical Indices, Tangent Space Mapping, wPLI Connectivity.
  4. Lưu kết quả chuẩn định dạng cho Random Forest, LightGBM, XGBoost, SVM.
Output: data/03_processed_ml/
=============================================================================
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import json

# Setup project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml_pipeline import MLPreprocessor, extract_ml_tabular_features
from src.dl_pipeline import parse_participants_tsv
from src.feature_extraction import CHANNEL_NAMES

LABEL_MAP = {
    'C': 0, 'HC': 0,
    'A': 1, 'AD': 1,
    'F': 2, 'FTD': 2
}

LABEL_NAMES = {
    0: 'Healthy Control (HC)',
    1: 'Alzheimer Disease (AD)',
    2: 'Frontotemporal Dementia (FTD)'
}

def main():
    print("=" * 70)
    print("=== PIPELINE TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG BẢNG CHO MACHINE LEARNING ===")
    print("=" * 70)

    dataset_dir = PROJECT_ROOT / "data" / "raw" / "ds004504"
    if not dataset_dir.exists():
        dataset_dir = PROJECT_ROOT / "data" / "01_raw" / "ds004504"

    output_dir = PROJECT_ROOT / "data" / "03_processed_ml"
    output_dir.mkdir(parents=True, exist_ok=True)

    tsv_path = dataset_dir / "participants.tsv"
    if not tsv_path.exists():
        print(f"[LOI] LỖI: Không tìm thấy participants.tsv tại {tsv_path}")
        return

    df_participants = parse_participants_tsv(tsv_path)
    print(f"[INFO] Tổng số bệnh nhân đọc được: {len(df_participants)}")

    ml_preprocessor = MLPreprocessor(
        l_freq=0.1,
        h_freq=45.0,
        n_components_ica=15,
        epoch_duration=5.0,
    )

    all_epoch_X, all_epoch_y, all_epoch_groups = [], [], []
    patient_X_list, patient_y_list, patient_ids = [], [], []

    successful = 0
    failed = 0

    id_col = 'participant_id' if 'participant_id' in df_participants.columns else df_participants.columns[0]

    for _, row in tqdm(df_participants.iterrows(), total=len(df_participants), desc="Processing ML Subjects"):
        subject_id = str(row[id_col]).strip()
        if not subject_id.startswith('sub-'):
            subject_id = f'sub-{subject_id}'

        label = int(row['label'])
        subject_dir = dataset_dir / subject_id / "eeg"

        if not subject_dir.exists():
            continue

        eeg_files = list(subject_dir.glob("*.set")) + list(subject_dir.glob("*.edf")) + list(subject_dir.glob("*.fif"))
        if not eeg_files:
            continue

        eeg_file = eeg_files[0]

        try:
            # Step 1: Preprocess 0.1Hz + CSD EEG signal
            X_signal, sfreq = ml_preprocessor.preprocess_subject(eeg_file) # (E, C, T)

            if X_signal.shape[0] == 0:
                failed += 1
                continue

            # Step 2: Extract 2D Tabular Super Features
            X_features = extract_ml_tabular_features(X_signal, sfreq=sfreq, ch_names=CHANNEL_NAMES) # (E, N_features)

            y_epoch = np.full((X_features.shape[0],), label, dtype=np.int64)
            groups_epoch = np.full((X_features.shape[0],), subject_id)

            all_epoch_X.append(X_features)
            all_epoch_y.append(y_epoch)
            all_epoch_groups.append(groups_epoch)

            # Patient-level mean aggregation across clean epochs
            patient_feat = np.mean(X_features, axis=0) # (N_features,)
            patient_X_list.append(patient_feat)
            patient_y_list.append(label)
            patient_ids.append(subject_id)

            successful += 1

        except Exception as e:
            print(f"\n[LOI] Lỗi khi xử lý {subject_id}: {e}")
            failed += 1

    if len(all_epoch_X) == 0:
        print("[LOI] Không có dữ liệu nào được xử lý thành công.")
        return

    # Concatenate Epoch-level data
    X_epochs_mat = np.concatenate(all_epoch_X, axis=0)
    y_epochs_mat = np.concatenate(all_epoch_y, axis=0)
    groups_epochs_mat = np.concatenate(all_epoch_groups, axis=0)

    # Patient-level data
    X_patients_mat = np.array(patient_X_list)
    y_patients_mat = np.array(patient_y_list)
    patient_ids_mat = np.array(patient_ids)

    print("\n" + "=" * 70)
    print("=== HOÀN THÀNH TIỀN XỬ LÝ ML & TRÍCH XUẤT ĐẶC TRƯNG BẢNG ===")
    print("=" * 70)
    print(f"Bệnh nhân thành công : {successful} / {len(df_participants)}")
    print(f"Số đặc trưng bảng   : {X_epochs_mat.shape[1]} chiều")
    print(f"Dữ liệu Epoch-level : {X_epochs_mat.shape}")
    print(f"Dữ liệu Patient-level: {X_patients_mat.shape}")

    # Save arrays
    np.save(output_dir / "X_tabular_epochs.npy", X_epochs_mat)
    np.save(output_dir / "y_tabular_epochs.npy", y_epochs_mat)
    np.save(output_dir / "groups_epochs.npy", groups_epochs_mat)

    np.save(output_dir / "X_tabular_subjects.npy", X_patients_mat)
    np.save(output_dir / "y_tabular_subjects.npy", y_patients_mat)
    np.save(output_dir / "subject_ids.npy", patient_ids_mat)

    # Save feature metadata
    metadata = {
        "n_subjects": int(successful),
        "n_epochs": int(X_epochs_mat.shape[0]),
        "n_features": int(X_epochs_mat.shape[1]),
        "labels_distribution": {str(k): int(v) for k, v in zip(*np.unique(y_patients_mat, return_counts=True))},
        "sfreq": 250.0,
        "highpass_hz": 0.1,
        "spatial_filter": "CSD Surface Laplacian",
    }
    with open(output_dir / "ml_dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"[OK] Đã lưu dữ liệu ML chuyên biệt thành công tại: {output_dir}")

if __name__ == "__main__":
    main()

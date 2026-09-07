import os
import pandas as pd
import numpy as np
import mne
from mne.preprocessing import ICA, compute_current_source_density
from sklearn.preprocessing import StandardScaler
from pathlib import Path

RAW_DIR = Path('data/01_raw/ds004504/')
PROCESSED_DIR = Path('data/03_processed/')
PROCESSED_DIR.mkdir(parents=True, exist_ok=True) 
# Lấy nhãn từ ds004505: Healthy Control (HC), Alzheimer (AD), Frontotemporal Dementia (FTD)
LABEL_MAP = {'C': 0, 'A': 1, 'F': 2}

# Tham số toán học
L_FREQ, H_FREQ = 1.0, 45.0
EPOCH_DURATION = 5.0  # Cắt mỗi đoạn 5 giây
# ==============================================================================

def process_single_subject(eeg_file_path, label):
    """
    Hàm thực thi pipeline Giải tích & Đại số tuyến tính cho 1 bệnh nhân.
    """
    print(f"\n--- Đang xử lý: {eeg_file_path.name} (Nhãn: {label}) ---")
    
    # 1. ĐỌC DỮ LIỆU (Load Data)
    # dataset ds004505 thường dùng định dạng EEGLAB (.set) hoặc EDF
    try:
        raw = mne.io.read_raw_eeglab(eeg_file_path, preload=True)
    except:
        raw = mne.io.read_raw_edf(eeg_file_path, preload=True)
        
    # Gắn tọa độ 3D (Bắt buộc phải có để tính Laplacian mặt cầu)
    raw.set_montage('standard_1020', match_case=False, on_missing='ignore')

    # 2. PHÂN TÍCH TẦN SỐ (Fourier Analysis)
    # Lọc Bandpass để vứt bỏ nhiễu trôi dạt và nhiễu điện lưới
    raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, fir_design='firwin', verbose=False)
    
    # 3. ĐẠI SỐ TUYẾN TÍNH: TÁCH NHIỄU ICA (Linear Algebra: ICA)
    # Tìm ma trận biến đổi để ép nhiễu chớp mắt vuông góc (trực giao) với sóng não
    ica = ICA(n_components=15, method='fastica', random_state=42, max_iter='auto')
    ica.fit(raw, verbose=False)
    
    # Tự động phát hiện component nhiễu (Dựa trên kênh Fp1, Fp2 ở thùy trán)
    # Nếu không có kênh EOG, MNE dùng thuật toán mô phỏng (surrogate)
    eog_indices, _ = ica.find_bads_eog(raw, ch_name=['Fp1', 'Fp2'], verbose=False)
    ica.exclude = eog_indices
    raw_cleaned = raw.copy()
    ica.apply(raw_cleaned, verbose=False)

    # 4. GIẢI TÍCH KHÔNG GIAN: LAPLACIAN (Calculus: CSD)
    # Đạo hàm không gian bậc 2 để tìm Mật độ nguồn dòng (Current Source Density)
    # Khử hiện tượng Volume Conduction (Swelling effect)
    raw_csd = compute_current_source_density(raw_cleaned)

    # 5. CẮT ĐOẠN DỮ LIỆU (Epoching)
    # Tạo các sự kiện giả (cứ mỗi 5 giây đánh 1 mốc)
    events = mne.make_fixed_length_events(raw_csd, id=label, duration=EPOCH_DURATION)
    epochs = mne.Epochs(raw_csd, events, event_id=label, tmin=0, tmax=EPOCH_DURATION, 
                        baseline=None, preload=True, verbose=False)
    
    # Kích thước X: [Epochs, Channels, Time_Samples]
    X = epochs.get_data()
    y = epochs.events[:, -1]
    
    return X, y

def main():
    print("Bắt đầu Pipeline xử lý dữ liệu EEG cho Deep Learning...")
    
    # Đọc file nhãn (metadata)
    participants_file = RAW_DIR / 'participants.tsv'
    if not participants_file.exists():
        print("Lỗi: Không tìm thấy participants.tsv. Hãy kiểm tra lại thư mục 01_raw.")
        return
        
    df_participants = pd.read_csv(participants_file, sep='\t')
    
    all_X, all_y = [], []
    
    # Duyệt qua từng bệnh nhân trong dataset
    for index, row in df_participants.iterrows():
        subject_id = row['participant_id'] # ví dụ: 'sub-001'
        group = row['Group']               # ví dụ: 'AD', 'FTD', 'HC'
        
        if group not in LABEL_MAP:
            continue
            
        label = LABEL_MAP[group]
        
        # Tìm file EEG của bệnh nhân này
        subj_dir = RAW_DIR / subject_id / 'eeg'
        eeg_files = list(subj_dir.glob('*.set')) + list(subj_dir.glob('*.edf'))
        
        if len(eeg_files) == 0:
            continue
            
        eeg_file = eeg_files[0]
        
        # Đưa vào cỗ máy xử lý
        X, y = process_single_subject(eeg_file, label)
        
        all_X.append(X)
        all_y.append(y)

    # Gộp toàn bộ dữ liệu của tất cả bệnh nhân
    X_final = np.concatenate(all_X, axis=0)
    y_final = np.concatenate(all_y, axis=0)
    
    # 6. CHUẨN HÓA Z-SCORE (Z-score Normalization)
    print(f"\nTiến hành chuẩn hóa Tensor kích thước: {X_final.shape}")
    n_epochs, n_channels, n_times = X_final.shape
    scaler = StandardScaler()
    
    # Chuẩn hóa độc lập cho TỪNG KÊNH
    X_reshaped = X_final.transpose(0, 2, 1).reshape(-1, n_channels)
    X_scaled = scaler.fit_transform(X_reshaped)
    X_final_scaled = X_scaled.reshape(n_epochs, n_times, n_channels).transpose(0, 2, 1)
    
    # LƯU KẾT QUẢ VÀO 03_processed
    np.save(PROCESSED_DIR / 'X_tensor.npy', X_final_scaled)
    np.save(PROCESSED_DIR / 'y_labels.npy', y_final)
    
    print(f"✅ Hoàn thành! Dữ liệu đã lưu tại {PROCESSED_DIR}")
    print(f"Tensor X: {X_final_scaled.shape} | Nhãn y: {y_final.shape}")

if __name__ == '__main__':
    main()
try:
    from scipy.integrate import trapezoid
except ImportError:
    try:
        from numpy import trapezoid
    except (ImportError, AttributeError):
        from numpy import trapz as trapezoid

"""
Super Feature Extractor cho bài toán phân loại AD vs FTD từ tín hiệu EEG.

Tổng hợp 5 nhóm đặc trưng bổ sung lẫn nhau:
  1. FBRM-7   : Filter Bank Riemannian Manifold mở rộng lên 7 dải tần (1330D)
  2. PSD      : Log Bandpower mỗi kênh mỗi dải (133D)
  3. APF      : Alpha Peak Frequency mỗi kênh (19D)
  4. ASYM     : Chỉ số Bất đối xứng Bán cầu (35D)
  5. PLV      : Phase Locking Value - kết nối chức năng não (684D)

Tổng: ~2201D → sau PCA (95% variance) còn ~400-600D
"""

import numpy as np
import mne
from scipy.signal import hilbert, welch
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
import warnings

# Tắt các cảnh báo không cần thiết của MNE để log gọn gàng hơn
warnings.filterwarnings('ignore', category=RuntimeWarning)
mne.set_log_level('ERROR')

# ============================================================
# CẤU HÌNH DẢI TẦN
# ============================================================
BANDS_7 = {
    'Delta':     (0.1,  4.0),
    'Theta':     (4.0,  8.0),
    'Alpha':     (8.0,  13.0),
    'Low_Beta':  (13.0, 20.0),
    'High_Beta': (20.0, 30.0),
    'Gamma':     (30.0, 45.0),
    'DA_Ratio':  (0.1,  8.0),   # Delta+Theta tổng hợp (chỉ số suy giảm nhận thức)
}

BANDS_PLV = {
    'Delta': (0.1,  4.0),
    'Theta': (4.0,  8.0),
    'Alpha': (8.0,  13.0),
    'Beta':  (13.0, 30.0),
}

# Các cặp điện cực đối xứng hai bán cầu (trái-phải)
ASYMMETRY_PAIRS = [
    ('F3', 'F4'),
    ('F7', 'F8'),
    ('T7', 'T8'),
    ('P3', 'P4'),
    ('O1', 'O2'),
]

# Tên các kênh điện cực chuẩn (theo thứ tự từ preprocessing)
CHANNEL_NAMES = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8',
                 'T7', 'C3', 'Cz', 'C4', 'T8',
                 'P7', 'P3', 'Pz', 'P4', 'P8',
                 'O1', 'O2']


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _bandpass(X, sfreq, l_freq, h_freq):
    """Loc bang tan tren toan bo tap du lieu (Dam bao kieu float64 cho MNE)."""
    X_f64 = np.asarray(X, dtype=np.float64)
    return np.array([
        mne.filter.filter_data(x, sfreq, l_freq, h_freq, verbose=False)
        for x in X_f64
    ])

def _log_bandpower(X, sfreq, l_freq, h_freq):
    """
    Tính log-bandpower trung bình của từng kênh trong một dải tần.
    Trả về mảng (n_epochs, n_channels).
    """
    n_epochs, n_channels, n_times = X.shape
    nperseg = min(256, n_times)
    
    # Vectorized computation (axis=-1 applies to n_times)
    freqs, psd = welch(X, fs=sfreq, nperseg=nperseg, axis=-1)
    mask = (freqs >= l_freq) & (freqs <= h_freq)
    
    # psd[:, :, mask] -> (n_epochs, n_channels, n_freqs)
    band_power = trapezoid(psd[:, :, mask], freqs[mask], axis=-1)
    powers = np.log1p(band_power)   # log(1+x) để tránh log(0)
    
    return powers


def _alpha_peak_frequency(X, sfreq, alpha_low=8.0, alpha_high=13.0):
    """
    Tính tần số đỉnh Alpha (APF) của từng kênh.
    APF giảm rõ ràng ở bệnh nhân AD.
    Trả về mảng (n_epochs, n_channels).
    """
    n_epochs, n_channels, n_times = X.shape
    nperseg = min(256, n_times)
    
    freqs, psd = welch(X, fs=sfreq, nperseg=nperseg, axis=-1)
    mask = (freqs >= alpha_low) & (freqs <= alpha_high)
    
    if mask.sum() == 0:
        return np.full((n_epochs, n_channels), (alpha_low + alpha_high) / 2.0)
    
    psd_alpha = psd[:, :, mask]
    freqs_alpha = freqs[mask]
    
    max_idx = np.argmax(psd_alpha, axis=-1)
    apf = freqs_alpha[max_idx]
    
    return apf


def _asymmetry_index(X, sfreq, l_freq, h_freq, ch_names):
    """
    Tính chỉ số bất đối xứng bán cầu:
      ASYM(band, pair) = log(Power_Right) - log(Power_Left)
    FTD thường có bất đối xứng trán trái-phải rõ ràng.
    Trả về mảng (n_epochs, n_pairs).
    """
    n_epochs = X.shape[0]
    n_times = X.shape[2]
    asym = np.zeros((n_epochs, len(ASYMMETRY_PAIRS)))
    ch_names_lower = [c.lower() for c in ch_names]
    nperseg = min(256, n_times)

    # Tính PSD một lần cho tất cả epoch và kênh
    freqs, psd = welch(X, fs=sfreq, nperseg=nperseg, axis=-1)
    mask = (freqs >= l_freq) & (freqs <= h_freq)
    
    # Tính bandpower (n_epochs, n_channels)
    band_power = trapezoid(psd[:, :, mask], freqs[mask], axis=-1) + 1e-10
    log_power = np.log(band_power)

    for pair_idx, (left_ch, right_ch) in enumerate(ASYMMETRY_PAIRS):
        left_lower = left_ch.lower()
        right_lower = right_ch.lower()
        if left_lower not in ch_names_lower or right_lower not in ch_names_lower:
            continue
        left_idx = ch_names_lower.index(left_lower)
        right_idx = ch_names_lower.index(right_lower)

        asym[:, pair_idx] = log_power[:, right_idx] - log_power[:, left_idx]

    return asym

def _phase_locking_value(X, sfreq, l_freq, h_freq):
    """
    Tính Phase Locking Value (PLV) giữa mọi cặp kênh.
    PLV đo đồng bộ pha — thước đo kết nối chức năng não.
    Trả về nửa trên tam giác của ma trận PLV (171 cặp với 19 kênh).
    Mảng trả về: (n_epochs, n_pairs).
    """
    X_filt = _bandpass(X, sfreq, l_freq, h_freq)
    n_epochs, n_channels, n_times = X_filt.shape
    n_pairs = n_channels * (n_channels - 1) // 2
    plv_matrix = np.zeros((n_epochs, n_pairs))

    # Vectorized computation of phases
    analytic = hilbert(X_filt, axis=-1)
    phases = np.angle(analytic)   # (n_epochs, n_channels, n_times)

    pair_idx = 0
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            # phase_diff shape: (n_epochs, n_times)
            phase_diff = phases[:, i, :] - phases[:, j, :]
            # plv shape: (n_epochs,)
            plv = np.abs(np.mean(np.exp(1j * phase_diff), axis=-1))
            plv_matrix[:, pair_idx] = plv
            pair_idx += 1

    return plv_matrix

def _wpli_features(X, sfreq, l_freq, h_freq):
    """
    Tính wPLI (Weighted Phase Lag Index) giữa mọi cặp kênh (Vectorized).
    wPLI kháng lại nhiễu dẫn truyền thể tích (Volume Conduction).
    Tính trên từng epoch (qua trục thời gian).
    Mảng trả về: (n_epochs, n_pairs).
    """
    X_filt = _bandpass(X, sfreq, l_freq, h_freq)
    n_epochs, n_channels, n_times = X_filt.shape
    n_pairs = n_channels * (n_channels - 1) // 2
    wpli_matrix = np.zeros((n_epochs, n_pairs))

    # Chia batch nhỏ (500 epochs/lần) để tránh bùng nổ RAM (tránh Memory Swap)
    batch_size = 500
    for start_idx in range(0, n_epochs, batch_size):
        end_idx = min(start_idx + batch_size, n_epochs)
        X_batch = X_filt[start_idx:end_idx]
        
        # Vectorized analytic signal (Hilbert) cho 1 batch
        analytic_batch = hilbert(X_batch, axis=-1)
        
        pair_idx = 0
        for i in range(n_channels):
            for j in range(i + 1, n_channels):
                cross_spec = analytic_batch[:, i, :] * np.conj(analytic_batch[:, j, :])
                im_cs = np.imag(cross_spec)
                
                num = np.abs(np.mean(im_cs, axis=-1))
                den = np.mean(np.abs(im_cs), axis=-1)
                
                wpli = np.divide(num, den, out=np.zeros_like(num), where=den!=0)
                wpli_matrix[start_idx:end_idx, pair_idx] = wpli
                pair_idx += 1

    return wpli_matrix

def _microstates_features(X, sfreq):
    """
    Phân cụm EEG Microstates và tính toán Markov transition matrix, duration, occurrence.
    Đầu ra là vector đặc trưng về động học thời gian của não.
    """
    try:
        from pycrostates.cluster import ModKMeans
    except ImportError:
        print("Warning: pycrostates is not installed. Returning zeros for Microstates.")
        n_epochs = X.shape[0]
        return np.zeros((n_epochs, 24))
        
    n_epochs, n_channels, n_times = X.shape
    
    info = mne.create_info(ch_names=[str(i) for i in range(n_channels)], sfreq=sfreq, ch_types='eeg')
    
    # TỐI ƯU HÓA: Fit K-Means 1 lần duy nhất trên tập con (ví dụ 100 epochs)
    subset_X = X[:min(100, n_epochs)]
    concat_data = np.concatenate(subset_X, axis=-1)
    concat_raw = mne.io.RawArray(concat_data, info, verbose=False)
    
    ModK = ModKMeans(n_clusters=4, random_state=42)
    ModK.fit(concat_raw, n_jobs=-1, verbose=False)
    
    from tqdm import tqdm
    features = np.zeros((n_epochs, 24))
    
    for ep in tqdm(range(n_epochs), desc="    Microstates Predict", leave=False):
        ep_data = X[ep]
        ep_raw = mne.io.RawArray(ep_data, info, verbose=False)
        segmentation = ModK.predict(ep_raw, factor=10, half_window_size=8, verbose=False)
        
        stats = segmentation.compute_parameters()
        occurrence = [stats.get(f'{state}_occurrence', 0) for state in ['A', 'B', 'C', 'D']]
        duration = [stats.get(f'{state}_duration', 0) for state in ['A', 'B', 'C', 'D']]
        transitions = []
        for i in ['A', 'B', 'C', 'D']:
            for j in ['A', 'B', 'C', 'D']:
                transitions.append(stats.get(f'{i}_to_{j}_transition', 0))
                
        features[ep] = occurrence + duration + transitions

    return features


# ============================================================
# HÀM CHÍNH: TRÍCH XUẤT SUPER FEATURE VECTOR
# ============================================================


# ============================================================
# BLOCK 7: CHI DAU SINH HOC PHAN BIET AD vs FTD (TOPOGRAPHICAL BIOMARKERS)
# ============================================================
FRONTAL_CHANNELS = ['fp1', 'fp2', 'f7', 'f3', 'fz', 'f4', 'f8']
POSTERIOR_CHANNELS = ['p7', 'p3', 'pz', 'p4', 'p8', 'o1', 'o2']
OCCIPITAL_CHANNELS = ['o1', 'o2']

def _topographical_biomarkers(X, sfreq, ch_names):
    """
    Trich xuat 3 chi dau giai phau than kinh dac hieu phan biet AD vs FTD:
    1. APSG (Anterior-to-Posterior Slowing Gradient):
       FTD cham hoa uu the o thuy Tran, trong khi AD cham hoa deu hoac manh o thuy Thai Duong - Dinh.
    2. PAPI (Posterior Alpha Preservation Index):
       O benh nhan FTD, nhip Alpha vung Cham (O1, O2) duoc bao ton tot hon so voi AD.
    3. Temporal Asymmetry Index:
       FTD thuong khoi phat khong doi xung ro ret giua 2 ban cau (T7 vs T8).
    """
    n_epochs, n_channels, n_times = X.shape
    nperseg = min(256, n_times)
    ch_lower = [c.lower() for c in ch_names]
    
    freqs, psd = welch(X, fs=sfreq, nperseg=nperseg, axis=-1)
    
    # 1. Chi so APSG (Slow Power: 0.1 - 8 Hz)
    mask_slow = (freqs >= 0.1) & (freqs <= 8.0)
    slow_power = trapezoid(psd[:, :, mask_slow], freqs[mask_slow], axis=-1) + 1e-10
    
    frontal_indices = [ch_lower.index(c) for c in FRONTAL_CHANNELS if c in ch_lower]
    posterior_indices = [ch_lower.index(c) for c in POSTERIOR_CHANNELS if c in ch_lower]
    
    frontal_slow = np.mean(slow_power[:, frontal_indices], axis=1) if frontal_indices else np.ones(n_epochs)
    posterior_slow = np.mean(slow_power[:, posterior_indices], axis=1) if posterior_indices else np.ones(n_epochs)
    
    apsg = np.log(frontal_slow) - np.log(posterior_slow) # Shape (n_epochs, 1)
    
    # 2. Chi so PAPI (Occipital Alpha Preservation: 8 - 13 Hz vs Total Power)
    mask_alpha = (freqs >= 8.0) & (freqs <= 13.0)
    mask_total = (freqs >= 0.1) & (freqs <= 45.0)
    
    alpha_power = trapezoid(psd[:, :, mask_alpha], freqs[mask_alpha], axis=-1) + 1e-10
    total_power = trapezoid(psd[:, :, mask_total], freqs[mask_total], axis=-1) + 1e-10
    
    occipital_indices = [ch_lower.index(c) for c in OCCIPITAL_CHANNELS if c in ch_lower]
    if occipital_indices:
        occ_alpha = np.mean(alpha_power[:, occipital_indices], axis=1)
        occ_total = np.mean(total_power[:, occipital_indices], axis=1)
        papi = occ_alpha / occ_total
    else:
        papi = np.zeros(n_epochs)
        
    # 3. Temporal Asymmetry (T7 vs T8 Slow & Alpha)
    if 't7' in ch_lower and 't8' in ch_lower:
        idx_t7 = ch_lower.index('t7')
        idx_t8 = ch_lower.index('t8')
        temp_slow_asym = np.log(slow_power[:, idx_t8]) - np.log(slow_power[:, idx_t7])
        temp_alpha_asym = np.log(alpha_power[:, idx_t8]) - np.log(alpha_power[:, idx_t7])
    else:
        temp_slow_asym = np.zeros(n_epochs)
        temp_alpha_asym = np.zeros(n_epochs)
        
    biomarkers = np.column_stack([apsg, papi, temp_slow_asym, temp_alpha_asym])
    return biomarkers



# ============================================================
# BLOCK 8: REGIONAL SPECTRAL RATIOS (AD vs FTD SPECIALIZED)
# ============================================================
def _regional_spectral_ratios(X, sfreq, ch_names):
    n_epochs, n_channels, n_times = X.shape
    nperseg = min(256, n_times)
    ch_lower = [c.lower() for c in ch_names]
    
    freqs, psd = welch(X, fs=sfreq, nperseg=nperseg, axis=-1)
    
    # Masks
    mask_alpha = (freqs >= 8.0) & (freqs <= 13.0)
    mask_theta = (freqs >= 4.0) & (freqs <= 8.0)
    
    alpha_power = trapezoid(psd[:, :, mask_alpha], freqs[mask_alpha], axis=-1) + 1e-10
    theta_power = trapezoid(psd[:, :, mask_theta], freqs[mask_theta], axis=-1) + 1e-10
    
    frontal_idx = [ch_lower.index(c) for c in FRONTAL_CHANNELS if c in ch_lower]
    posterior_idx = [ch_lower.index(c) for c in POSTERIOR_CHANNELS if c in ch_lower]
    temporal_idx = [ch_lower.index(c) for c in ['t7', 't8', 'p7', 'p8'] if c in ch_lower]
    
    front_alpha = np.mean(alpha_power[:, frontal_idx], axis=1) if frontal_idx else np.ones(n_epochs)
    post_alpha = np.mean(alpha_power[:, posterior_idx], axis=1) if posterior_idx else np.ones(n_epochs)
    front_theta = np.mean(theta_power[:, frontal_idx], axis=1) if frontal_idx else np.ones(n_epochs)
    temp_theta = np.mean(theta_power[:, temporal_idx], axis=1) if temporal_idx else np.ones(n_epochs)
    
    apg_alpha = np.log(front_alpha) - np.log(post_alpha)
    ft_theta_ratio = np.log(front_theta) - np.log(temp_theta)
    
    return np.column_stack([apg_alpha, ft_theta_ratio])

def extract_super_features(X_train, X_test, sfreq=500.0,
                            ch_names=None, verbose=True):
    """
    Trích xuất vector đặc trưng siêu phong phú cho cặp Train/Test.

    QUAN TRỌNG: Hàm này nhận Train và Test ĐỘC LẬP để đảm bảo
    không có Data Leakage. TangentSpace.fit() chỉ được gọi trên Train.

    Args:
        X_train: ndarray (n_train, n_channels, n_times)
        X_test:  ndarray (n_test,  n_channels, n_times)
        sfreq:   float, tần số lấy mẫu (Hz)
        ch_names: list[str], tên các kênh điện cực
        verbose: bool, in tiến trình

    Returns:
        X_train_feat: ndarray (n_train, n_features)
        X_test_feat:  ndarray (n_test,  n_features)
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_test  = np.asarray(X_test,  dtype=np.float64)
    if ch_names is None:
        ch_names = CHANNEL_NAMES[:X_train.shape[1]]

    train_blocks = []
    test_blocks  = []

    # ----------------------------------------------------------
    # BLOCK 1: FBRM mở rộng 7 bands (Riemannian Tangent Space)
    # ----------------------------------------------------------
    if verbose:
        print("  [1/5] FBRM Riemannian — 7 dải tần...")
    for band_name, (l, h) in BANDS_7.items():
        if verbose:
            print(f"        → {band_name}: {l}–{h} Hz")
        X_tr_filt = _bandpass(X_train, sfreq, l, h)
        X_te_filt = _bandpass(X_test,  sfreq, l, h)

        cov_tr = Covariances(estimator='lwf').fit_transform(X_tr_filt)
        cov_te = Covariances(estimator='lwf').fit_transform(X_te_filt)

        ts = TangentSpace(metric='riemann')
        train_blocks.append(ts.fit_transform(cov_tr))   # fit TRÊN Train
        test_blocks.append(ts.transform(cov_te))         # transform Test

    # ----------------------------------------------------------
    # BLOCK 2: Log Bandpower (PSD) mỗi kênh × 7 bands
    # ----------------------------------------------------------
    if verbose:
        print("  [2/5] Log Bandpower (PSD) — 7 dải tần...")
    for band_name, (l, h) in BANDS_7.items():
        train_blocks.append(_log_bandpower(X_train, sfreq, l, h))
        test_blocks.append(_log_bandpower(X_test,  sfreq, l, h))

    # ----------------------------------------------------------
    # BLOCK 3: Alpha Peak Frequency (APF) mỗi kênh
    # ----------------------------------------------------------
    if verbose:
        print("  [3/5] Alpha Peak Frequency (APF) — 19 kênh...")
    train_blocks.append(_alpha_peak_frequency(X_train, sfreq))
    test_blocks.append(_alpha_peak_frequency(X_test,  sfreq))

    # ----------------------------------------------------------
    # BLOCK 4: Hemispheric Asymmetry Index (7 bands × 5 cặp)
    # ----------------------------------------------------------
    if verbose:
        print("  [4/5] Hemispheric Asymmetry Index — 7 bands × 5 cặp điện cực...")
    for band_name, (l, h) in BANDS_7.items():
        train_blocks.append(_asymmetry_index(X_train, sfreq, l, h, ch_names))
        test_blocks.append(_asymmetry_index(X_test,  sfreq, l, h, ch_names))

    # ----------------------------------------------------------
    # BLOCK 5: Functional Connectivity (wPLI) — 171 cặp kênh
    # ----------------------------------------------------------
    if verbose:
        print("  [5/6] Weighted Phase Lag Index (wPLI) — 4 bands × 171 cặp kênh...")
    for band_name, (l, h) in BANDS_PLV.items():
        if verbose:
            print(f"        → {band_name}: {l}–{h} Hz")
        train_blocks.append(_wpli_features(X_train, sfreq, l, h))
        test_blocks.append(_wpli_features(X_test,  sfreq, l, h))

    # ----------------------------------------------------------
    # BLOCK 6: Động học thời gian (Microstates)
    # ----------------------------------------------------------
    if verbose:
        print("  [6/6] Microstates Động học thời gian...")
    train_blocks.append(_microstates_features(X_train, sfreq))
    test_blocks.append(_microstates_features(X_test,  sfreq))

    # ----------------------------------------------------------
    # ----------------------------------------------------------
    # BLOCK 7: Topographical Biomarkers (APSG, PAPI, Asymmetry)
    # ----------------------------------------------------------
    if verbose:
        print("  [7/7] Topographical Biomarkers (APSG, PAPI, Asymmetry)...")
    train_blocks.append(_topographical_biomarkers(X_train, sfreq, ch_names))
    test_blocks.append(_topographical_biomarkers(X_test,  sfreq, ch_names))

    # ----------------------------------------------------------
    # BLOCK 8: Regional Spectral Ratios (APG Alpha, FT Theta)
    # ----------------------------------------------------------
    if verbose:
        print("  [8/8] Regional Spectral Ratios...")
    train_blocks.append(_regional_spectral_ratios(X_train, sfreq, ch_names))
    test_blocks.append(_regional_spectral_ratios(X_test,  sfreq, ch_names))

    # GHÉP NỐI TẤT CẢ CÁC BLOCK
    # ----------------------------------------------------------
    X_train_feat = np.concatenate(train_blocks, axis=1)
    X_test_feat  = np.concatenate(test_blocks,  axis=1)

    if verbose:
        print(f"\n  ✅ Super Feature Vector: {X_train_feat.shape[1]} chiều")

    return X_train_feat, X_test_feat


# ============================================================
# SMOKE TEST
# ============================================================
if __name__ == '__main__':
    print("=== SMOKE TEST: Super Feature Extractor ===")
    n_epochs, n_ch, n_t = 20, 19, 2501
    X_dummy_train = np.random.randn(n_epochs, n_ch, n_t).astype(np.float64)
    X_dummy_test  = np.random.randn(10, n_ch, n_t).astype(np.float64)

    tr_feat, te_feat = extract_super_features(
        X_dummy_train, X_dummy_test, sfreq=500.0, verbose=True
    )
    print(f"Train features: {tr_feat.shape}")
    print(f"Test  features: {te_feat.shape}")
    assert tr_feat.shape[1] == te_feat.shape[1], "Chiều train và test không khớp!"
    print("✅ Smoke test PASSED.")


# ============================================================
# BO CHON LOC DAC TRUNG TINH TUYEN (FEATURE SELECTION: 2201D -> 64D)
# ============================================================
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold

def select_optimal_features(X_train_feat, y_train, X_test_feat, k=64):
    """
    Bo chon loc dac trung tinh tuyen theo triet ly NeuroFusionNet:
    Giam chieu tu ~2,201 dac trung tho xuong k=64 dac trung co y nghia thong ke cao nhat.
    - Buoc 1: VarianceThreshold loai bo cac dac trung phuong sai cuc nho (< 1e-5).
    - Buoc 2: SelectKBest (F-score ANOVA) loc ra top k dac trung phan biet nhom benh ro ret nhat.
    Hoan toan fit tren Train fold va transform tren Test fold (Zero Leakage).
    """
    var_thresh = VarianceThreshold(threshold=1e-5)
    X_tr_var = var_thresh.fit_transform(X_train_feat)
    X_te_var = var_thresh.transform(X_test_feat)
    
    k_actual = min(k, X_tr_var.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k_actual)
    X_tr_selected = selector.fit_transform(X_tr_var, y_train)
    X_te_selected = selector.transform(X_te_var)
    
    return X_tr_selected, X_te_selected, selector

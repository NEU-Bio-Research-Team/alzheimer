"""
=============================================================================
MACHINE LEARNING DEDICATED EEG PIPELINE & FEATURE EXTRACTOR
=============================================================================
Module này xây dựng quy trình xử lý tín hiệu EEG chuyên biệt cho mô hình Machine Learning
(Random Forest, LightGBM, XGBoost, SVM, ExtraTrees, Riemannian MDM):

1. MLPreprocessor:
   - High-pass: 0.1 Hz (bảo toàn sóng chậm Delta bệnh lý).
   - Low-pass: 45.0 Hz, Notch: 50.0 Hz.
   - ICA: 15 components tự động khử nhiễu EOG & Kurtosis.
   - CSD (Current Source Density / Surface Laplacian): Khử Volume Conduction & Reference-free.
   - Epoching: 5.0s non-overlapping với PTP outlier rejection.

2. MLFeatureExtractor:
   - Trích xuất bảng đặc trưng 2D (N_samples, N_features):
     a) Log PSD Band Powers (Delta, Theta, Alpha, Low_Beta, High_Beta, Gamma) per channel.
     b) Biomarker Ratios (Delta/Alpha, Theta/Alpha, Delta/Theta) per channel.
     c) Alpha Peak Frequency (APF) per channel.
     d) Hemisphere & Regional Spatial Asymmetry Indices.
     e) Topographical Biomarkers (APSG, PAPI, Temporal Asymmetry).
     f) Riemannian Tangent Space Mapping features.
     g) Weighted Phase Lag Index (wPLI) functional connectivity.
=============================================================================
"""

import numpy as np
import pandas as pd
import mne
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import warnings

from src.dl_pipeline import DLPreprocessor
from src.feature_extraction import extract_super_features, CHANNEL_NAMES

warnings.filterwarnings('ignore')

class MLPreprocessor:
    def __init__(
        self,
        l_freq: float = 0.1,
        h_freq: float = 45.0,
        n_components_ica: int = 15,
        epoch_duration: float = 5.0,
        ptp_threshold_z: float = 3.0,
    ):
        self.dl_preprocessor = DLPreprocessor(
            l_freq=l_freq,
            h_freq=h_freq,
            n_components_ica=n_components_ica,
            epoch_duration=epoch_duration,
            ptp_threshold_z=ptp_threshold_z,
        )

    def preprocess_subject(self, file_path: Path) -> Tuple[np.ndarray, float]:
        """
        Tiền xử lý 1 đối tượng -> Trả về mảng (N_epochs, Channels, Times) và sfreq.
        """
        raw = self.dl_preprocessor.step1_load_and_montage(file_path)
        raw = self.dl_preprocessor.step2_temporal_filtering(raw)
        raw = self.dl_preprocessor.step3_ica_artifact_rejection(raw)
        raw_csd = self.dl_preprocessor.step4_spatial_laplacian(raw)
        epochs = self.dl_preprocessor.step5_epoching_and_rejection(raw_csd)
        
        X = epochs.get_data().astype(np.float64) # (E, C, T)
        sfreq = float(raw.info['sfreq'])
        return X, sfreq

def extract_ml_tabular_features(X: np.ndarray, sfreq: float = 250.0, ch_names: Optional[List[str]] = None) -> np.ndarray:
    """
    Trích xuất ma trận đặc trưng bảng 2D (N_epochs, N_features) cho 1 đối tượng hoặc toàn bộ dataset.
    Sử dụng Super Feature Extractor kết hợp Riemannian Tangent Space, PSD, Biomarkers, Asymmetry & wPLI.
    """
    if X.size == 0:
        return np.empty((0, 0))

    if ch_names is None:
        ch_names = CHANNEL_NAMES[:X.shape[1]]

    # Đối với 1 mảng đơn (không chia Fold), dùng X làm cả Train và Test để lấy vector đầy đủ
    X_feat, _ = extract_super_features(
        X_train=X,
        X_test=X[:1],
        sfreq=sfreq,
        ch_names=ch_names,
        verbose=False
    )
    return X_feat

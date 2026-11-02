import numpy as np
import pandas as pd
import mne
import einops
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import warnings

warnings.filterwarnings('ignore')

class DLPreprocessor:
    def __init__(
        self,
        l_freq: float = 0.1,
        h_freq: float = 45.0,
        n_components_ica: int = 15,
        epoch_duration: float = 5.0,
        ptp_threshold_z: float = 3.0,
    ):
        self.l_freq = l_freq
        self.h_freq = h_freq
        self.n_components_ica = n_components_ica
        self.epoch_duration = epoch_duration
        self.ptp_threshold_z = ptp_threshold_z

    def step1_load_and_montage(self, file_path: Path) -> mne.io.BaseRaw:
        """Load EEG data and set standard 10-20 montage."""
        suffix = file_path.suffix.lower()
        if suffix == '.set':
            raw = mne.io.read_raw_eeglab(str(file_path), preload=True, verbose=False)
        elif suffix == '.edf':
            raw = mne.io.read_raw_edf(str(file_path), preload=True, verbose=False)
        elif suffix == '.fif':
            raw = mne.io.read_raw_fif(str(file_path), preload=True, verbose=False)
        else:
            raw = mne.io.read_raw(str(file_path), preload=True, verbose=False)
        
        # Mapping common aliases to standard 10-20
        aliases = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}
        rename_dict = {k: v for k, v in aliases.items() if k in raw.ch_names and v not in raw.ch_names}
        if rename_dict:
            raw.rename_channels(rename_dict)
            
        montage = mne.channels.make_standard_montage('standard_1020')
        raw.set_montage(montage, on_missing='ignore', verbose=False)
        return raw

    def step2_temporal_filtering(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        """Bandpass filter using firwin."""
        raw = raw.copy()
        raw.filter(
            l_freq=self.l_freq,
            h_freq=self.h_freq,
            method='fir',
            fir_design='firwin',
            phase='zero',
            verbose=False
        )
        return raw

    def step3_ica_artifact_rejection(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        """Run FastICA and remove EOG artifacts using Fp1, Fp2."""
        raw = raw.copy()
        
        # Pick EEG channels
        picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
        n_ch = len(picks)
        n_comp = min(self.n_components_ica, n_ch - 1)
        
        ica = mne.preprocessing.ICA(
            n_components=n_comp,
            method='fastica',
            random_state=42,
            max_iter='auto',
            verbose=False
        )
        # Filter for ICA (usually 1Hz highpass is good, our data is already 1Hz HP)
        ica.fit(raw, picks=picks, verbose=False)
        
        # Find EOG artifacts based on Fp1 and Fp2
        eog_channels = [ch for ch in ['Fp1', 'Fp2'] if ch in raw.ch_names]
        eog_indices = []
        if eog_channels:
            for eog_ch in eog_channels:
                try:
                    inds, scores = ica.find_bads_eog(raw, ch_name=eog_ch, verbose=False)
                    eog_indices.extend(inds)
                except Exception:
                    pass
                    
        eog_indices = list(set(eog_indices))
        if eog_indices:
            ica.exclude = eog_indices
            
        raw = ica.apply(raw, verbose=False)
        return raw

    def step4_spatial_laplacian(self, raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
        """Apply Current Source Density (CSD)."""
        raw = raw.copy()
        raw_csd = mne.preprocessing.compute_current_source_density(
            raw,
            sphere='auto',
            stiffness=4,
            n_legendre_terms=50,
            lambda2=1e-5,
            verbose=False
        )
        return raw_csd

    def step5_epoching_and_rejection(self, raw: mne.io.BaseRaw) -> mne.Epochs:
        """Create 5.0s non-overlapping epochs and reject outliers by PTP."""
        events = mne.make_fixed_length_events(raw, duration=self.epoch_duration, overlap=0.0)
        epochs = mne.Epochs(
            raw,
            events,
            tmin=0,
            tmax=self.epoch_duration - 1/raw.info['sfreq'],
            baseline=None,
            preload=True,
            verbose=False
        )
        
        # Calculate Peak-to-Peak amplitude per epoch and reject outliers
        # Since units are now V/m^2 (CSD), we use statistical thresholding instead of raw microvolts
        data = epochs.get_data() # (E, C, T)
        if data.size == 0:
            return epochs
            
        ptp_per_epoch = np.ptp(data, axis=-1) # (E, C)
        max_ptp_per_epoch = ptp_per_epoch.max(axis=-1) # (E,)
        
        # Robust z-score
        median = np.median(max_ptp_per_epoch)
        mad = np.median(np.abs(max_ptp_per_epoch - median)) + 1e-12
        z_scores = 0.6745 * (max_ptp_per_epoch - median) / mad
        
        bad_epochs_idx = np.where(z_scores > self.ptp_threshold_z)[0]
        
        if len(bad_epochs_idx) > 0:
            epochs.drop(bad_epochs_idx, reason="PTP outlier", verbose=False)
            
        return epochs

    def step6_normalize_and_extract(self, epochs: mne.Epochs) -> np.ndarray:
        """Extract data to (E, C, T) numpy array and Z-score scale independently per channel."""
        X = epochs.get_data() # (E, C, T)
        if X.size == 0:
            return X
            
        # Z-score scaling independently for each channel using einops
        ch_mean = einops.reduce(X, 'e c t -> 1 c 1', 'mean')
        ch_std = einops.reduce(X, 'e c t -> 1 c 1', 'std') + 1e-12
        
        X_norm = (X - ch_mean) / ch_std
        return X_norm

def parse_participants_tsv(tsv_path: Path) -> pd.DataFrame:
    """Read participants.tsv, map labels, drop missing."""
    df = pd.read_csv(tsv_path, sep='\t')
    
    # Map labels (HC -> 0, AD -> 1, FTD -> 2)
    # Assuming the column is named 'Group', 'diagnosis', 'group', or 'phenotype'
    label_col = None
    for col in ['Group', 'group', 'diagnosis', 'phenotype', 'disease']:
        if col in df.columns:
            label_col = col
            break
            
    if label_col is None:
        raise ValueError("Could not find a valid label column in participants.tsv")
        
    label_map = {'HC': 0, 'A': 1, 'AD': 1, 'F': 2, 'FTD': 2, 'C': 0}
    # Handling potential trailing spaces or case differences
    df['label'] = df[label_col].astype(str).str.strip().str.upper().map(label_map)
    
    # Drop rows with NaN in label
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    
    return df

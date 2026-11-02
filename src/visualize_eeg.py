import os
import mne
import matplotlib.pyplot as plt

def visualize_ds004504_subject(data_dir, subject_id="sub-001"):
    sub_eeg_path = os.path.join(data_dir, subject_id, "eeg")
    
    print(f"Searching for {subject_id} at: {sub_eeg_path}")
    
    if not os.path.exists(sub_eeg_path):
        raise FileNotFoundError(f"Not found: {sub_eeg_path}")
    
    eeg_files = [f for f in os.listdir(sub_eeg_path) if f.endswith('.set')]
    
    if not eeg_files:
        raise FileNotFoundError(f"Not found any .set files for {subject_id} in {sub_eeg_path}")
    
    file_path = os.path.join(sub_eeg_path, eeg_files[0])
    print(f"Loading file: {file_path}")

    raw = mne.io.read_raw_eeglab(file_path, preload=True)

    standard_channels = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
    
    available_chs = [ch for ch in standard_channels if ch in raw.ch_names]
    if available_chs:
        raw.pick(available_chs)
        
    print(f"Number of channels being used: {len(raw.ch_names)}")
    print(f"Sampling rate: {raw.info['sfreq']} Hz")

    fig_channels = raw.plot(duration=10.0, start=0.0, n_channels=len(raw.ch_names), 
                            scalings='auto', title=f'EEG Signals - {subject_id} (ds004504)', 
                            show=False, block=False)
    
    os.makedirs("reports/figures", exist_ok=True)
    fig_channels.set_size_inches(12, 10)
    fig_channels.savefig(f"reports/figures/{subject_id}_traces.png", dpi=300, bbox_inches='tight')
    print(f"Saved traces at: reports/figures/{subject_id}_traces.png")

    fig_psd, ax = plt.subplots(figsize=(10, 5))
    raw.compute_psd(fmin=0.5, fmax=45.0).plot(axes=ax, show=False)
    ax.set_title(f'Power Spectral Density (PSD) - {subject_id}', fontsize=12, fontweight='bold')
    
    plt.savefig(f"reports/figures/{subject_id}_psd.png", dpi=300, bbox_inches='tight')
    print(f"Saved PSD at: reports/figures/{subject_id}_psd.png")
    
    plt.show()

def visualize_artifact_removal(data_dir, subject_id="sub-001"):
    eeg_path = os.path.join(data_dir, subject_id, "eeg")
    set_files = [f for f in os.listdir(eeg_path) if f.endswith('.set')]
    file_path = os.path.join(eeg_path, set_files[0])
    
    print(f"Loading data from: {file_path}")
    raw_raw = mne.io.read_raw_eeglab(file_path, preload=True, verbose=False)
    
    standard_channels = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
    available_chs = [ch for ch in standard_channels if ch in raw_raw.ch_names]
    raw_raw.pick(available_chs)

    raw_clean = raw_raw.copy()

    raw_clean.filter(l_freq=0.5, h_freq=45.0, fir_design='firwin', verbose=False)

    raw_clean.notch_filter(freqs=50.0, verbose=False)

    ch_name = 'Fp1' if 'Fp1' in raw_raw.ch_names else raw_raw.ch_names[0]
    ch_idx = raw_raw.ch_names.index(ch_name)

    sfreq = raw_raw.info['sfreq']
    n_samples = int(5.0 * sfreq)
    times = raw_raw.times[:n_samples]
    
    data_raw = raw_raw.get_data(picks=[ch_idx])[0, :n_samples] * 1e6 
    data_clean = raw_clean.get_data(picks=[ch_idx])[0, :n_samples] * 1e6

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    
    # Sóng thô chứa artifact
    axes[0].plot(times, data_raw, color='#d62728', linewidth=1.0)
    axes[0].set_title(f'Raw Signal - Channel {ch_name}) - Artifact Removal', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Amplitude ($\mu V$)')
    axes[0].set_xlabel('Time (s)')  
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    # Sóng sau khi khử nhiễu
    axes[1].plot(times, data_clean, color='#2ca02c', linewidth=1.0)
    axes[1].set_title(f'Cleaned Signal - Channel {ch_name}) - Bandpass & Notch Filter', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Amplitude ($\mu V$)')
    axes[1].set_xlabel('Time (s)')
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    os.makedirs("reports/figures", exist_ok=True)
    output_path = f"reports/figures/{subject_id}_artifact_removal_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved artifact removal comparison at: {output_path}")

if __name__ == "__main__":
    DATASET_DIR = "data/01_raw/ds004504"
    visualize_artifact_removal(DATASET_DIR, subject_id="sub-001")
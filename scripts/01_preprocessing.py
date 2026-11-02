import sys
from pathlib import Path
import traceback
import numpy as np
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import DLPreprocessor, parse_participants_tsv

def main():
    dataset_dir = PROJECT_ROOT / "data" / "01_raw" / "ds004504"
    processed_dir = PROJECT_ROOT / "data" / "03_processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    tsv_path = dataset_dir / "participants.tsv"
    if not tsv_path.exists():
        print(f"Error: Could not find {tsv_path}")
        return
        
    print("STEP 1.1: Parsing participants.tsv")
    df_participants = parse_participants_tsv(tsv_path)
    
    # Assuming 'participant_id' column exists
    id_col = 'participant_id' if 'participant_id' in df_participants.columns else df_participants.columns[0]
    
    preprocessor = DLPreprocessor(
        l_freq=1.0,
        h_freq=45.0,
        n_components_ica=15,
        epoch_duration=5.0,
    )
    
    successful = 0
    failed = 0
    
    print("\nStarting 6-Step Deep Learning Preprocessing Pipeline...")
    
    for _, row in tqdm(df_participants.iterrows(), total=len(df_participants)):
        subject_id = str(row[id_col])
        if not subject_id.startswith('sub-'):
            subject_id = f'sub-{subject_id}'
            
        label = row['label']
        subject_dir = dataset_dir / subject_id / "eeg"
        
        if not subject_dir.exists():
            continue
            
        # Find .set or .edf file
        eeg_files = list(subject_dir.glob("*.set")) + list(subject_dir.glob("*.edf")) + list(subject_dir.glob("*.fif"))
        if not eeg_files:
            continue
            
        eeg_file = eeg_files[0]
        
        try:
            # STEP 1: Load and montage
            raw = preprocessor.step1_load_and_montage(eeg_file)
            
            # STEP 2: Temporal Filtering
            raw = preprocessor.step2_temporal_filtering(raw)
            
            # STEP 3: ICA Artifact Rejection
            raw = preprocessor.step3_ica_artifact_rejection(raw)
            
            # STEP 4: Spatial Laplacian (CSD)
            raw = preprocessor.step4_spatial_laplacian(raw)
            
            # STEP 5: Epoching and Rejection
            epochs = preprocessor.step5_epoching_and_rejection(raw)
            
            # STEP 6: Normalize and Extract
            X_norm = preprocessor.step6_normalize_and_extract(epochs)
            
            if X_norm.size > 0:
                y = np.full((X_norm.shape[0],), label, dtype=np.int64)
                
                # Save as binary .npy
                out_x = processed_dir / f"{subject_id}_X.npy"
                out_y = processed_dir / f"{subject_id}_y.npy"
                
                np.save(out_x, X_norm)
                np.save(out_y, y)
                successful += 1
            else:
                failed += 1
                
        except Exception as e:
            failed += 1
            
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETE")
    print(f"Successfully processed: {successful}")
    print(f"Failed: {failed}")
    print(f"Data saved to: {processed_dir}")
    print("="*50)

if __name__ == "__main__":
    main()

import yaml
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.classification import MDM

import mne

def bandpass_filter_signals(X, sfreq=500.0, l_freq=4.0, h_freq=30.0):
    """Áp dụng bộ lọc băng tần (Bandpass filter) chuyên biệt từ 4Hz đến 30Hz."""
    print(f"Đang lọc dải tần số chuyên biệt từ {l_freq}Hz đến {h_freq}Hz...")
    X_filtered = np.zeros_like(X)
    for i in range(X.shape[0]):
        X_filtered[i] = mne.filter.filter_data(
            X[i], sfreq=sfreq, l_freq=l_freq, h_freq=h_freq, verbose=False
        )
    return X_filtered

def run_riemannian_benchmark():
    print("="*50)
    print("KHỞI CHẠY PIPELINE RIEMANNIAN (LEDOIT-WOLF SHRINKAGE)")
    print("="*50)

    config_path = Path("config/config.yaml")
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
        
    processed_dir = Path(config['paths']['processed_dir'])
    figure_dir = Path(config['paths']['figure_dir'])
    figure_dir.mkdir(parents=True, exist_ok=True)
    
    X = np.load(processed_dir / 'X_tensor.npy')
    y = np.load(processed_dir / 'y_labels.npy')
    groups = np.load(processed_dir / 'groups.npy')
    
    y = y.astype(np.float32)
    
    print(f"Dữ liệu AD vs FTD. Kích thước Tensor: {X.shape}")
    print(f"Phân phối mẫu - Alzheimer (AD): {np.sum(y == 0)}, Trán Thái Dương (FTD): {np.sum(y == 1)}")
    
    gkf = GroupKFold(n_splits=5)
    
    # [TỐI ƯU] Sử dụng Ledoit-Wolf ('lw') thay vì 'oas' để ổn định hóa ma trận hiệp phương sai
    mdm_pipeline = Pipeline([
        ('cov', Covariances(estimator='lwf')),
        ('mdm', MDM(metric=dict(mean='riemann', distance='riemann')))
    ])
    
    # Pipeline 2: Tangent Space + SVM (Sử dụng RBF Kernel phi tuyến tính)
    ts_svm_pipeline = Pipeline([
        ('cov', Covariances(estimator='lwf')),
        ('ts', TangentSpace(metric='riemann')),
        ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced'))
    ])

    pipelines = {
        'MDM': mdm_pipeline,
        'LWF_TangentSpace_SVM': ts_svm_pipeline
    }
    
    target_names = ['AD (Alzheimer)', 'FTD (Trán Thái Dương)']
    
    for name, clf in pipelines.items():
        print(f"\n[{name}] Đang chạy 5-Fold CV trên đa tạp không gian với Ledoit-Wolf...")
        
        all_preds = []
        all_targets = []
        
        for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
            print(f"--- FOLD {fold+1}/5 ---")
            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[test_idx], y[test_idx]
            
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            
            all_preds.extend(preds)
            all_targets.extend(y_test)
            
        print(f"--- Kết quả Tổng hợp 5-Fold {name} ---")
        print(classification_report(all_targets, all_preds, target_names=target_names, zero_division=0))
        
        cm = confusion_matrix(all_targets, all_preds)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=target_names, yticklabels=target_names, annot_kws={"size": 14})
        plt.title(f'Confusion Matrix - {name} (Ledoit-Wolf)', fontsize=14, pad=15)
        plt.ylabel('Thực tế lâm sàng', fontsize=12)
        plt.xlabel('Mô hình Dự đoán', fontsize=12)
        plt.tight_layout()
        
        save_path = figure_dir / f'riemannian_{name.lower()}_cm.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Đã lưu biểu đồ tại: {save_path}")

if __name__ == '__main__':
    run_riemannian_benchmark()
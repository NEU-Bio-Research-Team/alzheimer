import yaml
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
import mne

def extract_fbrm_features(X_train, X_test, sfreq=500.0):
    """Trích xuất và ghép nối đặc trưng hình học Riemannian trên các dải tần chuẩn (Filter Bank).
       Áp dụng độc lập cho Train và Test để tránh rò rỉ dữ liệu (Data Leakage) tại bước Tangent Space."""
    sub_bands = {
        'Delta': (1.0, 4.0),
        'Theta': (4.0, 8.0),
        'Alpha': (8.0, 13.0),
        'Beta': (13.0, 30.0)
    }
    
    train_features = []
    test_features = []
    
    for band_name, (l_freq, h_freq) in sub_bands.items():
        print(f"  + Đang xử lý dải tần {band_name}: {l_freq}Hz - {h_freq}Hz...")
        
        # 1. Lọc băng tần
        X_train_filt = np.array([mne.filter.filter_data(x, sfreq, l_freq, h_freq, verbose=False) for x in X_train])
        X_test_filt = np.array([mne.filter.filter_data(x, sfreq, l_freq, h_freq, verbose=False) for x in X_test])
        
        # 2. Ước lượng hiệp phương sai Ledoit-Wolf
        covs_train = Covariances(estimator='lwf').fit_transform(X_train_filt)
        covs_test = Covariances(estimator='lwf').fit_transform(X_test_filt)
        
        # 3. Ánh xạ Tangent Space (FIT TRÊN TRAIN, TRANSFORM TRÊN TEST)
        ts = TangentSpace(metric='riemann')
        ts_train = ts.fit_transform(covs_train)
        ts_test = ts.transform(covs_test)
        
        train_features.append(ts_train)
        test_features.append(ts_test)
        
    # Ghép nối các vector đặc trưng của tất cả dải tần (190 * 4 = 760 chiều)
    X_train_fbrm = np.concatenate(train_features, axis=1)
    X_test_fbrm = np.concatenate(test_features, axis=1)
    
    return X_train_fbrm, X_test_fbrm

def run_fbrm_pipeline():
    print("="*50)
    print("KHỞI CHẠY PIPELINE FILTER BANK RIEMANNIAN MANIFOLD (FBRM)")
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
    
    gkf = GroupKFold(n_splits=5)
    
    all_preds = []
    all_targets = []
    
    print("\n[FBRM + RBF-SVM] Đang chạy 5-Fold Cross Validation...")
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        print(f"\n--- FOLD {fold+1}/5 ---")
        X_train_raw, y_train = X[train_idx], y[train_idx]
        X_test_raw, y_test = X[test_idx], y[test_idx]
        
        # Trích xuất đặc trưng FBRM đảm bảo không Data Leakage
        X_train_fbrm, X_test_fbrm = extract_fbrm_features(X_train_raw, X_test_raw, sfreq=500.0)
        
        if fold == 0:
            print(f"Kích thước vector đặc trưng FBRM: {X_train_fbrm.shape[1]} chiều")
        
        # Huấn luyện mô hình RBF-SVM
        svm = SVC(kernel='rbf', C=1.0, class_weight='balanced', random_state=42)
        svm.fit(X_train_fbrm, y_train)
        
        preds = svm.predict(X_test_fbrm)
        all_preds.extend(preds)
        all_targets.extend(y_test)
    
    target_names = ['AD (Alzheimer)', 'FTD (Trán Thái Dương)']
    print("\n--- Kết quả Tổng hợp 5-Fold FBRM_MB ---")
    print(classification_report(all_targets, all_preds, target_names=target_names, zero_division=0))
    
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names, annot_kws={"size": 14})
    plt.title('Confusion Matrix - FBRM + RBF-SVM', fontsize=14, pad=15)
    plt.ylabel('Thực tế lâm sàng', fontsize=12)
    plt.xlabel('Mô hình Dự đoán', fontsize=12)
    plt.tight_layout()
    
    save_path = figure_dir / 'fbrm_svm_cm.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Đã lưu biểu đồ tại: {save_path}")

if __name__ == '__main__':
    run_fbrm_pipeline()
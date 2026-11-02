import yaml
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import classification_report, confusion_matrix

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
import mne

def bandpass_filter_signals(X, sfreq=500.0, l_freq=4.0, h_freq=30.0):
    print(f"Đang lọc dải tần số chuyên biệt từ {l_freq}Hz đến {h_freq}Hz...")
    X_filtered = np.zeros_like(X)
    for i in range(X.shape[0]):
        X_filtered[i] = mne.filter.filter_data(
            X[i], sfreq=sfreq, l_freq=l_freq, h_freq=h_freq, verbose=False
        )
    return X_filtered

def run_stacking_pipeline():
    print("="*50)
    print("KHỞI CHẠY PIPELINE STACKING ENSEMBLE (META-LEARNER)")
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
    
    # Lọc bài toán AD vs FTD
    mask = (y == 1) | (y == 2)
    X = X[mask]
    y = y[mask]
    groups = groups[mask]
    y = np.where(y == 2, 1, 0) # 0: AD, 1: FTD
    
    X = bandpass_filter_signals(X, sfreq=500.0, l_freq=4.0, h_freq=30.0)
    
    test_size = 1.0 - config['data']['train_split']
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=config['training']['random_seed'])
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    print("Đang trích xuất đặc trưng Tangent Space kết hợp Ledoit-Wolf...")
    covs_train = Covariances(estimator='lwf').fit_transform(X_train)
    ts_train = TangentSpace(metric='riemann').fit_transform(covs_train)
    
    covs_test = Covariances(estimator='lwf').fit_transform(X_test)
    ts_test = TangentSpace(metric='riemann').fit_transform(covs_test)
    
    # Định nghĩa các mô hình cơ sở (Base Estimators) có bản chất toán học đa dạng
    base_estimators = [
        ('svm', SVC(kernel='rbf', C=1.0, probability=True, class_weight='balanced', random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)),
        ('lr', LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42))
    ]
    
    # Xây dựng Stacking Classifier với Logistic Regression làm Meta-Learner
    stacking_clf = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(class_weight='balanced', random_state=42),
        cv=5, # Cross-validation nội bộ để tạo ra out-of-fold predictions an toàn
        n_jobs=-1
    )
    
    print("\nĐang huấn luyện Stacking Ensemble (Base models + Logistic Regression Meta-learner)...")
    stacking_clf.fit(ts_train, y_train)
    y_pred = stacking_clf.predict(ts_test)
    
    target_names = ['AD (Alzheimer)', 'FTD (Trán Thái Dương)']
    print("--- Kết quả Stacking Ensemble ---")
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names, annot_kws={"size": 14})
    plt.title('Confusion Matrix - Stacking Ensemble (Meta-Learner)', fontsize=14, pad=15)
    plt.ylabel('Thực tế lâm sàng', fontsize=12)
    plt.xlabel('Mô hình Dự đoán', fontsize=12)
    plt.tight_layout()
    
    save_path = figure_dir / 'riemannian_stacking_cm.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Đã lưu biểu đồ tại: {save_path}")

if __name__ == '__main__':
    run_stacking_pipeline()
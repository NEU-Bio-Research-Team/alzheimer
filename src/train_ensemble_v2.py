"""
=============================================================================
HYBRID ENSEMBLE MODEL (v2.0) - PHÂN LOẠI DEMENTIA (AD/FTD) vs HEALTHY CONTROLS (HC)
=============================================================================
Tác vụ Lâm sàng:
  - Nhãn 0: Healthy Controls (HC - Nhóm C, 29 bệnh nhân)
  - Nhãn 1: Dementia (AD - Nhóm A [36] + FTD - Nhóm F [23] = 59 bệnh nhân)
  - Tổng số đối tượng: 88 bệnh nhân (OpenNeuro ds004504)

Kiến trúc Hybrid 3 Nhánh:
  - Nhánh 1: Adaptive Graph Neural Network (GNN) với ma trận liên kết chức năng wPLI
  - Nhánh 2: Tree ML (Random Forest / LightGBM) với Top-64 Super Features
  - Nhánh 3: EEGNet-v4 (Deep Temporal-Spatial Convolution)

Chiến lược Huấn luyện & Đánh giá:
  - Subject-wise Mean-Centering Normalization (Bảo tồn biên độ sóng chậm bệnh lý)
  - 5-Fold Outer GroupKFold theo ID bệnh nhân (Zero Data Leakage)
  - Nested 3-Fold Inner GroupKFold tạo Out-Of-Fold (OOF) Probabilities
  - Level-2 Stacking Meta-Learner phi đa cộng tuyến với Threshold Calibration
  - Đánh giá độc lập từng nhánh và tổng hợp chẩn đoán cấp bệnh nhân (Soft Voting)
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix, recall_score, precision_score
)
import matplotlib.pyplot as plt
import sys
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
import os
import copy
from tqdm import tqdm
import time

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# Đảm bảo Python nhận diện thư mục gốc của project
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_extraction import extract_super_features, select_optimal_features
from src.models.hybrid_ensemble import GCNBranch, get_tree_branch, EEGNetBranch, MetaLearner
from torch.utils.data import Dataset, DataLoader

# Thư mục dữ liệu ưu tiên
CANDIDATE_DATA_DIRS = [
    Path('data/03_processed_dementia_vs_hc/'),
    Path('data/03_processed_hc/'),
    Path('data/03_processed/')
]

LABEL_NAMES = {
    0: 'Healthy Controls (HC)',
    1: 'Dementia (AD / FTD)'
}


# =====================================================================
# CHUẨN HÓA THEO TỪNG BỆNH NHÂN (SUBJECT-WISE MEAN-CENTERING)
# =====================================================================
def subject_wise_normalize(X, groups, mode='mean_center'):
    """
    Chuẩn hóa tín hiệu theo từng bệnh nhân:
    - mode='mean_center' (Mặc định): Trừ mean theo thời gian per-channel của từng cá thể
      để triệt tiêu DC-offset trôi dạt mà KHÔNG chia std.
      Điều này bảo tồn 100% sự chênh lệch biên độ và công suất sóng chậm (Alpha Slowing/
      Delta-Theta Power) giữa người khỏe mạnh và người sa sút trí tuệ.
    - mode='zscore': Chuẩn hóa cả mean=0 và std=1.
    """
    print(f"  [Pre-process] Đang áp dụng Subject-wise Normalization (mode='{mode}') cho toàn bộ dataset...")
    X_norm = np.zeros_like(X, dtype=np.float64)
    unique_groups = np.unique(groups)
    for g in unique_groups:
        mask = (groups == g)
        subj_data = X[mask].astype(np.float64)
        mean = subj_data.mean(axis=(0, 2), keepdims=True)
        if mode == 'mean_center':
            X_norm[mask] = subj_data - mean
        elif mode == 'zscore':
            std = subj_data.std(axis=(0, 2), keepdims=True) + 1e-8
            X_norm[mask] = (subj_data - mean) / std
        else:
            X_norm[mask] = subj_data
    return X_norm


# =====================================================================
# DATASET DÙNG CHUNG CHO CẢ RAW EEG VÀ ADJACENCY MATRIX
# =====================================================================
class GraphEEGDataset(Dataset):
    """
    Dataset tương thích cho cả 3 nhánh (GNN, EEGNet, Tree ML):
    Tự động nhận X, y và ma trận kề liên kết chức năng adj.
    """
    def __init__(self, X, y, adj=None, expand_dims=False):
        if expand_dims and X.ndim == 3:
            self.X = torch.tensor(np.expand_dims(X, axis=1), dtype=torch.float32)
        else:
            self.X = torch.tensor(X, dtype=torch.float32)
            
        self.y = torch.tensor(y, dtype=torch.long)
        self.adj = torch.tensor(adj, dtype=torch.float32) if adj is not None else None
        
    def __len__(self):
        return len(self.y)
        
    def __getitem__(self, idx):
        if self.adj is not None:
            return self.X[idx], self.y[idx], self.adj[idx]
        return self.X[idx], self.y[idx]


# =====================================================================
# HUẤN LUYỆN MẠNG DEEP LEARNING (VỚI EARLY STOPPING & SCHEDULER)
# =====================================================================
def train_pytorch_model(model, train_loader, val_loader=None, epochs=35, device='cpu', patience=8, verbose_progress=True):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    best_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None
    
    if verbose_progress:
        print(f"    Bắt đầu huấn luyện mạng Neural (Tối đa {epochs} epochs, Device: {device})...")
        
    for ep in range(epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"      Epoch {ep+1}/{epochs} [Train]", leave=False, disable=not verbose_progress)
        for batch in pbar:
            if len(batch) == 3:
                X_batch, y_batch, adj_batch = batch
                X_batch, y_batch, adj_batch = X_batch.to(device), y_batch.to(device), adj_batch.to(device)
            else:
                X_batch, y_batch = batch
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                adj_batch = None
                
            optimizer.zero_grad()
            
            if adj_batch is not None and isinstance(model, GCNBranch):
                logits = model(X_batch, adj_batch)
            else:
                logits = model(X_batch)
                
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * X_batch.size(0)
            if verbose_progress:
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        # Validation Phase & Early Stopping
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    if len(batch) == 3:
                        X_batch, y_batch, adj_batch = batch
                        X_batch, y_batch, adj_batch = X_batch.to(device), y_batch.to(device), adj_batch.to(device)
                    else:
                        X_batch, y_batch = batch
                        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                        adj_batch = None
                    
                    if adj_batch is not None and isinstance(model, GCNBranch):
                        logits = model(X_batch, adj_batch)
                    else:
                        logits = model(X_batch)
                    
                    loss = criterion(logits, y_batch)
                    val_loss += loss.item() * X_batch.size(0)
            
            val_loss /= len(val_loader.dataset)
            scheduler.step(val_loss)
            
            if val_loss < best_loss:
                best_loss = val_loss
                epochs_no_improve = 0
                best_model_state = copy.deepcopy(model.state_dict())
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    if verbose_progress:
                        print(f"      -> Early stopping tại epoch {ep+1} (Best Val Loss: {best_loss:.4f})")
                    if best_model_state is not None:
                        model.load_state_dict(best_model_state)
                    break
                    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    return model


def get_pytorch_probs(model, dataloader, device='cpu', desc="Đang dự đoán"):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"      {desc}", leave=False):
            if len(batch) == 3:
                X_batch, y_batch, adj_batch = batch
                X_batch, adj_batch = X_batch.to(device), adj_batch.to(device)
            else:
                X_batch, y_batch = batch
                X_batch = X_batch.to(device)
                adj_batch = None
                
            if adj_batch is not None and isinstance(model, GCNBranch):
                logits = model(X_batch, adj_batch)
            else:
                logits = model(X_batch)
                
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)


def reconstruct_adj(feat_matrix, start_idx=1517, n_channels=19):
    """
    Tái tạo ma trận kề (Adjacency Matrix) từ 684 đặc trưng wPLI (4 dải tần x 171 cặp kênh).
    Tự động định vị wPLI bắt đầu tại vị trí 1517 (sau Block 1-4) trong Super Feature Vector.
    """
    if feat_matrix.shape[1] >= 1517 + 684:
        wpli_features = feat_matrix[:, 1517:1517+684]
    elif feat_matrix.shape[1] >= 712:
        wpli_features = feat_matrix[:, -712:-28]
    else:
        start = start_idx if start_idx >= 0 else max(0, feat_matrix.shape[1] + start_idx)
        wpli_features = feat_matrix[:, start:start+684]
        
    wpli_mean = wpli_features.reshape(-1, 4, 171).mean(axis=1)
    N = wpli_mean.shape[0]
    adj = np.zeros((N, n_channels, n_channels), dtype=np.float32)
    idx = np.triu_indices(n_channels, k=1)
    adj[:, idx[0], idx[1]] = wpli_mean
    adj[:, idx[1], idx[0]] = wpli_mean
    for i in range(N):
        np.fill_diagonal(adj[i], 1.0)
    return adj


# =====================================================================
# ĐÁNH GIÁ CHẨN ĐOÁN CẤP BỆNH NHÂN (SUBJECT-LEVEL SOFT VOTING)
# =====================================================================
def evaluate_subject_level(y_true_epochs, y_probs_epochs, test_groups, threshold=0.5):
    """
    Tổng hợp xác suất dự đoán qua toàn bộ epochs của từng bệnh nhân riêng biệt:
    Trả về chỉ số chẩn đoán lâm sàng thực tế (Patient-Level Metrics).
    """
    unique_subjects = np.unique(test_groups)
    subj_targets = []
    subj_probs = []
    
    for subj in unique_subjects:
        mask = (test_groups == subj)
        subj_targets.append(y_true_epochs[mask][0])
        mean_prob = np.mean(y_probs_epochs[mask], axis=0)
        subj_probs.append(mean_prob)
        
    subj_targets = np.array(subj_targets, dtype=int)
    subj_probs = np.array(subj_probs, dtype=float)
    
    if subj_probs.shape[1] == 2:
        subj_preds = (subj_probs[:, 1] >= threshold).astype(int)
        auc = roc_auc_score(subj_targets, subj_probs[:, 1]) if len(np.unique(subj_targets)) > 1 else 0.5
    else:
        subj_preds = np.argmax(subj_probs, axis=1)
        auc = roc_auc_score(subj_targets, subj_probs, multi_class='ovr') if len(np.unique(subj_targets)) > 1 else 0.5
        
    acc = accuracy_score(subj_targets, subj_preds)
    bal_acc = balanced_accuracy_score(subj_targets, subj_preds)
    f1 = f1_score(subj_targets, subj_preds, average='macro')
    cm = confusion_matrix(subj_targets, subj_preds)
    
    # Sensitivity (Recall của Dementia - Nhãn 1) & Specificity (Recall của HC - Nhãn 0)
    sens = recall_score(subj_targets, subj_preds, pos_label=1, zero_division=0)
    spec = recall_score(subj_targets, subj_preds, pos_label=0, zero_division=0)
    
    return {
        'acc': acc,
        'bal_acc': bal_acc,
        'f1': f1,
        'auc': auc,
        'sens': sens,
        'spec': spec,
        'cm': cm,
        'targets': subj_targets,
        'preds': subj_preds,
        'probs': subj_probs
    }


# =====================================================================
# HÀM NẠP VÀ CHUẨN BỊ DỮ LIỆU DEMENTIA vs HC
# =====================================================================
def load_dementia_vs_hc_data():
    """
    Nạp dữ liệu cho bài toán Dementia vs Healthy Controls:
    Tự động tìm kiếm thư mục dữ liệu đã tiền xử lý hoặc hướng dẫn người dùng.
    """
    data_dir = None
    for candidate in CANDIDATE_DATA_DIRS:
        if (candidate / 'X_tensor.npy').exists() and (candidate / 'y_labels.npy').exists():
            data_dir = candidate
            break

    if data_dir is None:
        print("[LOI] LỖI: Không tìm thấy tập dữ liệu tiền xử lý cho bài toán Dementia vs HC!")
        print("\n" + "=" * 70)
        print(">>> HƯỚNG DẪN TIỀN XỬ LÝ DỮ LIỆU ĐẦY ĐỦ (88 BỆNH NHÂN DS004504) <<<")
        print("Vui lòng mở Terminal và chạy lệnh sau để sinh dữ liệu gồm 29 người khỏe mạnh (HC):")
        print("    python scripts/preprocess_dementia_vs_hc.py")
        print("=" * 70 + "\n")
        return None, None, None, None

    print(f"[DIR] Đang nạp dữ liệu từ: {data_dir.resolve()}")
    X_raw = np.load(data_dir / 'X_tensor.npy')
    y_raw = np.load(data_dir / 'y_labels.npy')
    groups = np.load(data_dir / 'groups.npy')

    # Nếu dữ liệu nạp từ data/03_processed gốc (vốn chỉ có A=0, F=1), thông báo cho người dùng
    unique_labels = np.unique(y_raw)
    if data_dir == Path('data/03_processed/') and len(unique_labels) == 2:
        print("[CANH BAO] CẢNH BÁO: Dữ liệu hiện tại là tập '03_processed' (AD vs FTD, 59 bệnh nhân).")
        print("Để chạy đầy đủ Dementia vs HC (88 bệnh nhân), vui lòng chạy: python scripts/preprocess_dementia_vs_hc.py\n")

    return X_raw, y_raw, groups, data_dir


# =====================================================================
# MAIN PIPELINE HUẤN LUYỆN (TRAIN ENSEMBLE V2)
# =====================================================================
def main():
    print("=" * 75)
    print("=== PIPELINE HUAN LUYEN HYBRID ENSEMBLE V2: DEMENTIA (AD/FTD) vs HC ===")
    print("=== Nhanh 1: Adaptive GNN | Nhanh 2: Tree ML (Top-64) | Nhanh 3: EEGNet-v4 ===")
    print("=== Mean-Centering Normalization | OOF Stacking | Dual Clinical Evaluation ===")
    print("=" * 75)

    X_raw, y_raw, groups, data_dir = load_dementia_vs_hc_data()
    if X_raw is None:
        return

    # Áp dụng Subject-wise Mean Centering Normalization
    X = subject_wise_normalize(X_raw, groups, mode='mean_center')
    y = y_raw

    n_classes = len(np.unique(y))
    unique_patients = len(np.unique(groups))
    print(f"Dataset Tensor: {X.shape}, Tổng số bệnh nhân: {unique_patients}")
    print(f"Phân bố lớp (Epochs): {np.bincount(y)}")
    for lbl in np.unique(y):
        name = LABEL_NAMES.get(lbl, f"Lớp {lbl}")
        n_p = len(np.unique(groups[y == lbl]))
        n_e = np.sum(y == lbl)
        print(f"  - Nhãn {lbl} [{name}]: {n_p} bệnh nhân, {n_e} epochs")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device huấn luyện: {device}\n")

    # 5-Fold GroupKFold theo ID Bệnh nhân (Zero Leakage)
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)

    all_targets = []
    all_gcn_probs, all_tree_probs, all_cnn_probs = [], [], []
    all_meta_probs, all_meta_preds = [], []
    all_groups = []

    all_subj_targets = []
    all_subj_preds = []
    all_subj_probs = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        n_test_patients = len(np.unique(groups[test_idx]))
        print("=" * 65)
        print(f"  --- FOLD {fold+1}/{n_splits} (Test: {n_test_patients} bệnh nhân, {len(test_idx)} epochs) ---")
        print("=" * 65)

        X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
        X_test,  y_test,  groups_test  = X[test_idx],  y[test_idx],  groups[test_idx]

        # === B1: TRÍCH XUẤT SUPER FEATURES & CHỌN LỌC TOP-64 ĐẶC TRƯNG ===
        print("  [1/4] Trích xuất Super Features 7 Blocks & Tinh tuyển Top-64 đặc trưng...")
        X_train_feat, X_test_feat = extract_super_features(X_train, X_test, sfreq=500.0, verbose=False)

        # Tái tạo Adjacency Matrix cho GNN từ 684 đặc trưng liên kết chức năng wPLI
        adj_train = reconstruct_adj(X_train_feat)
        adj_test  = reconstruct_adj(X_test_feat)

        # Chọn Top-64 đặc trưng tối ưu cho Nhánh Tree ML
        X_train_feat, X_test_feat, selector = select_optimal_features(X_train_feat, y_train, X_test_feat, k=64)

        # === B2: OUT-OF-FOLD (OOF) 3-FOLD INNER CV CHỐNG DATA LEAKAGE ===
        print("  [2/4] Sinh xác suất Out-Of-Fold (3-Fold Inner Group CV) cho Meta-Learner...")
        inner_gkf = GroupKFold(n_splits=3)
        oof_probs_gcn  = np.zeros((len(y_train), n_classes))
        oof_probs_tree = np.zeros((len(y_train), n_classes))
        oof_probs_cnn  = np.zeros((len(y_train), n_classes))

        for in_fold, (in_tr, in_va) in enumerate(inner_gkf.split(X_train, y_train, groups=groups_train)):
            in_X_tr, in_y_tr, in_adj_tr = X_train[in_tr], y_train[in_tr], adj_train[in_tr]
            in_X_va, in_y_va, in_adj_va = X_train[in_va], y_train[in_va], adj_train[in_va]
            in_feat_tr, in_feat_va = X_train_feat[in_tr], X_train_feat[in_va]

            # 1. Inner Tree ML
            in_tree = get_tree_branch()
            in_tree.fit(in_feat_tr, in_y_tr)
            oof_probs_tree[in_va] = in_tree.predict_proba(in_feat_va)

            # 2. Inner EEGNet
            in_tr_loader_cnn = DataLoader(GraphEEGDataset(in_X_tr, in_y_tr, expand_dims=False), batch_size=32, shuffle=True)
            in_va_loader_cnn = DataLoader(GraphEEGDataset(in_X_va, in_y_va, expand_dims=False), batch_size=32, shuffle=False)
            in_cnn = EEGNetBranch(in_channels=19, n_classes=n_classes).to(device)
            in_cnn = train_pytorch_model(in_cnn, in_tr_loader_cnn, val_loader=in_va_loader_cnn, epochs=20, device=device, verbose_progress=False)
            oof_probs_cnn[in_va] = get_pytorch_probs(in_cnn, in_va_loader_cnn, device=device, desc="OOF EEGNet")

            # 3. Inner GNN
            in_tr_loader_gcn = DataLoader(GraphEEGDataset(in_X_tr, in_y_tr, adj=in_adj_tr, expand_dims=False), batch_size=32, shuffle=True)
            in_va_loader_gcn = DataLoader(GraphEEGDataset(in_X_va, in_y_va, adj=in_adj_va, expand_dims=False), batch_size=32, shuffle=False)
            in_gcn = GCNBranch(num_nodes=19, n_classes=n_classes).to(device)
            in_gcn = train_pytorch_model(in_gcn, in_tr_loader_gcn, val_loader=in_va_loader_gcn, epochs=20, device=device, verbose_progress=False)
            oof_probs_gcn[in_va] = get_pytorch_probs(in_gcn, in_va_loader_gcn, device=device, desc="OOF GNN")

        # === B3: HUẤN LUYỆN META-LEARNER TRÊN OOF PREDICTIONS ===
        print("  [3/4] Huấn luyện Meta-Learner (Non-Collinear Stacking với Threshold Calibration)...")
        meta_learner = MetaLearner()
        meta_learner.fit(oof_probs_gcn, oof_probs_tree, oof_probs_cnn, y_train)
        weights = meta_learner.get_branch_weights()
        print(f"        -> Ngưỡng xác suất tối ưu (Calibrated Threshold): {meta_learner.threshold_:.3f}")
        if weights:
            print(f"        -> Trọng số nhánh: GNN={weights.get('GNN_Weight', 0):.3f}, Tree={weights.get('Tree_Weight', 0):.3f}, EEGNet={weights.get('EEGNet_Weight', 0):.3f} (Intercept={weights.get('Intercept', 0):.3f})")

        # === B4: HUẤN LUYỆN FULL BASE LEARNERS & DỰ ĐOÁN TEST ===
        print("  [4/4] Huấn luyện Full Base Models trên toàn bộ X_train và dự đoán tập Test...")

        # 1. Full Tree Branch
        tree_branch = get_tree_branch()
        tree_branch.fit(X_train_feat, y_train)
        probs_tree_test = tree_branch.predict_proba(X_test_feat)

        # Tách 10% Train làm Validation cho Early Stopping
        X_tr, X_val, y_tr, y_val, adj_tr, adj_val = train_test_split(
            X_train, y_train, adj_train, test_size=0.1, random_state=42, stratify=y_train
        )

        # 2. Full EEGNet Branch
        train_loader_cnn = DataLoader(GraphEEGDataset(X_tr, y_tr, expand_dims=False), batch_size=32, shuffle=True)
        val_loader_cnn   = DataLoader(GraphEEGDataset(X_val, y_val, expand_dims=False), batch_size=32, shuffle=False)
        test_loader_cnn  = DataLoader(GraphEEGDataset(X_test, y_test, expand_dims=False), batch_size=32, shuffle=False)

        cnn_branch = EEGNetBranch(in_channels=19, n_classes=n_classes).to(device)
        cnn_branch = train_pytorch_model(cnn_branch, train_loader_cnn, val_loader=val_loader_cnn, epochs=35, device=device)
        probs_cnn_test = get_pytorch_probs(cnn_branch, test_loader_cnn, device=device, desc="Test EEGNet")

        # 3. Full GNN Branch
        train_loader_gcn = DataLoader(GraphEEGDataset(X_tr, y_tr, adj=adj_tr, expand_dims=False), batch_size=32, shuffle=True)
        val_loader_gcn   = DataLoader(GraphEEGDataset(X_val, y_val, adj=adj_val, expand_dims=False), batch_size=32, shuffle=False)
        test_loader_gcn  = DataLoader(GraphEEGDataset(X_test, y_test, adj=adj_test, expand_dims=False), batch_size=32, shuffle=False)

        gcn_branch = GCNBranch(num_nodes=19, n_classes=n_classes).to(device)
        gcn_branch = train_pytorch_model(gcn_branch, train_loader_gcn, val_loader=val_loader_gcn, epochs=35, device=device)
        probs_gcn_test = get_pytorch_probs(gcn_branch, test_loader_gcn, device=device, desc="Test GNN")

        # 4. Meta-Learner Test Prediction (Epoch-Level)
        preds_epoch = meta_learner.predict(probs_gcn_test, probs_tree_test, probs_cnn_test)
        probs_epoch = meta_learner.predict_proba(probs_gcn_test, probs_tree_test, probs_cnn_test)

        # Đo lường điểm số từng nhánh độc lập
        acc_gcn  = accuracy_score(y_test, np.argmax(probs_gcn_test, axis=1))
        bal_gcn  = balanced_accuracy_score(y_test, np.argmax(probs_gcn_test, axis=1))
        auc_gcn  = roc_auc_score(y_test, probs_gcn_test[:, 1]) if n_classes == 2 else 0.5

        acc_tree = accuracy_score(y_test, np.argmax(probs_tree_test, axis=1))
        bal_tree = balanced_accuracy_score(y_test, np.argmax(probs_tree_test, axis=1))
        auc_tree = roc_auc_score(y_test, probs_tree_test[:, 1]) if n_classes == 2 else 0.5

        acc_cnn  = accuracy_score(y_test, np.argmax(probs_cnn_test, axis=1))
        bal_cnn  = balanced_accuracy_score(y_test, np.argmax(probs_cnn_test, axis=1))
        auc_cnn  = roc_auc_score(y_test, probs_cnn_test[:, 1]) if n_classes == 2 else 0.5

        fold_acc = accuracy_score(y_test, preds_epoch)
        fold_bal = balanced_accuracy_score(y_test, preds_epoch)
        fold_f1  = f1_score(y_test, preds_epoch, average='macro')
        fold_auc = roc_auc_score(y_test, probs_epoch[:, 1]) if n_classes == 2 else 0.5

        # 5. Subject-Level Soft Voting (Patient-Level)
        subj_results = evaluate_subject_level(y_test, probs_epoch, groups_test, threshold=meta_learner.threshold_)

        print(f"\n  >>> KẾT QUẢ TEST CHI TIẾT FOLD {fold+1}/{n_splits} <<<")
        print(f"  Branch 1 (Adaptive GNN)  : Acc: {acc_gcn:.4f} | Bal-Acc: {bal_gcn:.4f} | AUC: {auc_gcn:.4f}")
        print(f"  Branch 2 (Tree ML 64D)   : Acc: {acc_tree:.4f} | Bal-Acc: {bal_tree:.4f} | AUC: {auc_tree:.4f}")
        print(f"  Branch 3 (EEGNet-v4)     : Acc: {acc_cnn:.4f} | Bal-Acc: {bal_cnn:.4f} | AUC: {auc_cnn:.4f}")
        print(f"  Meta-Learner (Stacking)  : Acc: {fold_acc:.4f} | Bal-Acc: {fold_bal:.4f} | F1: {fold_f1:.4f} | AUC: {fold_auc:.4f}")
        print(f"  Patient-Level Diagnostic : Acc: {subj_results['acc']:.4f} | Bal-Acc: {subj_results['bal_acc']:.4f} | F1: {subj_results['f1']:.4f} | AUC: {subj_results['auc']:.4f}")
        print(f"                             (Sensitivity: {subj_results['sens']:.4f} | Specificity: {subj_results['spec']:.4f})")

        all_targets.extend(y_test)
        all_gcn_probs.extend(probs_gcn_test)
        all_tree_probs.extend(probs_tree_test)
        all_cnn_probs.extend(probs_cnn_test)
        all_meta_probs.extend(probs_epoch)
        all_meta_preds.extend(preds_epoch)
        all_groups.extend(groups_test)

        all_subj_targets.extend(subj_results['targets'])
        all_subj_preds.extend(subj_results['preds'])
        all_subj_probs.extend(subj_results['probs'])

        # SHAP Explainability trên Fold 1
        if fold == 0 and HAS_SHAP:
            try:
                print("\n  Chạy giải thích mô hình (XAI) bằng SHAP trên Nhánh 2...")
                rf_model = tree_branch.named_steps['clf']
                explainer = shap.TreeExplainer(rf_model)
                X_test_scaled = tree_branch.named_steps['scaler'].transform(X_test_feat)
                shap_values = explainer.shap_values(X_test_scaled[:100])

                plt.figure(figsize=(10, 6))
                shap.summary_plot(shap_values[1] if isinstance(shap_values, list) else shap_values, X_test_scaled[:100], show=False)
                plt.savefig('shap_summary_dementia_vs_hc_fold1.png', bbox_inches='tight')
                plt.close()
                print("  Đã lưu biểu đồ SHAP tại `shap_summary_dementia_vs_hc_fold1.png`")
            except Exception as e:
                print(f"  Bỏ qua SHAP vì lỗi: {e}")

    # =========================================================
    # TỔNG KẾT TOÀN DIỆN: SO SÁNH CÁC NHÁNH VÀ CHẨN ĐOÁN LÂM SÀNG
    # =========================================================
    all_targets    = np.array(all_targets)
    all_gcn_probs  = np.array(all_gcn_probs)
    all_tree_probs = np.array(all_tree_probs)
    all_cnn_probs  = np.array(all_cnn_probs)
    all_meta_probs = np.array(all_meta_probs)
    all_meta_preds = np.array(all_meta_preds)

    all_subj_targets = np.array(all_subj_targets)
    all_subj_preds   = np.array(all_subj_preds)
    all_subj_probs   = np.array(all_subj_probs)

    def get_metrics(y_true, probs):
        preds = np.argmax(probs, axis=1)
        acc = accuracy_score(y_true, preds)
        bal = balanced_accuracy_score(y_true, preds)
        f1  = f1_score(y_true, preds, average='macro')
        auc = roc_auc_score(y_true, probs[:, 1]) if probs.shape[1] == 2 else 0.5
        return acc, bal, f1, auc

    m_gcn  = get_metrics(all_targets, all_gcn_probs)
    m_tree = get_metrics(all_targets, all_tree_probs)
    m_cnn  = get_metrics(all_targets, all_cnn_probs)
    m_meta = (
        accuracy_score(all_targets, all_meta_preds),
        balanced_accuracy_score(all_targets, all_meta_preds),
        f1_score(all_targets, all_meta_preds, average='macro'),
        roc_auc_score(all_targets, all_meta_probs[:, 1]) if n_classes == 2 else 0.5
    )
    m_subj = (
        accuracy_score(all_subj_targets, all_subj_preds),
        balanced_accuracy_score(all_subj_targets, all_subj_preds),
        f1_score(all_subj_targets, all_subj_preds, average='macro'),
        roc_auc_score(all_subj_targets, all_subj_probs[:, 1]) if n_classes == 2 else 0.5
    )

    sens_subj = recall_score(all_subj_targets, all_subj_preds, pos_label=1, zero_division=0)
    spec_subj = recall_score(all_subj_targets, all_subj_preds, pos_label=0, zero_division=0)
    ppv_subj  = precision_score(all_subj_targets, all_subj_preds, pos_label=1, zero_division=0)
    npv_subj  = precision_score(all_subj_targets, all_subj_preds, pos_label=0, zero_division=0)

    print("\n" + "=" * 75)
    print("=== BẢNG SO SÁNH HIỆU NĂNG: DEMENTIA (AD/FTD) vs HEALTHY CONTROLS (HC) ===")
    print("=" * 75)
    print(f"{'Mô Hình / Phương Pháp':<28} | {'Accuracy':<10} | {'Bal-Acc':<10} | {'F1-Macro':<10} | {'AUC-ROC':<10}")
    print("-" * 75)
    print(f"{'Nhánh 1: Adaptive GNN':<28} | {m_gcn[0]:<10.4f} | {m_gcn[1]:<10.4f} | {m_gcn[2]:<10.4f} | {m_gcn[3]:<10.4f}")
    print(f"{'Nhánh 2: Tree ML (Top-64)':<28} | {m_tree[0]:<10.4f} | {m_tree[1]:<10.4f} | {m_tree[2]:<10.4f} | {m_tree[3]:<10.4f}")
    print(f"{'Nhánh 3: EEGNet-v4':<28} | {m_cnn[0]:<10.4f} | {m_cnn[1]:<10.4f} | {m_cnn[2]:<10.4f} | {m_cnn[3]:<10.4f}")
    print(f"{'Meta-Learner (Late Fusion)':<28} | {m_meta[0]:<10.4f} | {m_meta[1]:<10.4f} | {m_meta[2]:<10.4f} | {m_meta[3]:<10.4f}")
    print("-" * 75)
    print(f"{'Patient-Level Diagnostic':<28} | {m_subj[0]:<10.4f} | {m_subj[1]:<10.4f} | {m_subj[2]:<10.4f} | {m_subj[3]:<10.4f}")
    print("=" * 75)

    print(f"\nChỉ số Lâm sàng Thực tế (Patient-Level, N={len(all_subj_targets)} bệnh nhân):")
    print(f"  - Sensitivity (Recall Dementia): {sens_subj*100:.2f}%")
    print(f"  - Specificity (Recall HC)      : {spec_subj*100:.2f}%")
    print(f"  - Positive Predictive Value    : {ppv_subj*100:.2f}%")
    print(f"  - Negative Predictive Value    : {npv_subj*100:.2f}%")

    print(f"\nConfusion Matrix (Patient-Level):")
    print(confusion_matrix(all_subj_targets, all_subj_preds))
    print("\nClassification Report (Patient-Level Diagnostic):")
    print(classification_report(all_subj_targets, all_subj_preds, target_names=['Healthy Controls (HC)', 'Dementia (AD/FTD)']))
    print("=" * 75)


if __name__ == '__main__':
    main()

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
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

# Dam bao Python nhan dien duoc thu muc goc cua project
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Custom modules
from src.feature_extraction import extract_super_features, select_optimal_features
from src.models.hybrid_ensemble import GCNBranch, get_tree_branch, EEGNetBranch, CNN1DBranch, MetaLearner
from torch.utils.data import Dataset, DataLoader

PROCESSED_DIR = Path('data/03_processed/')


# =====================================================================
# CHUAN HOA THEO TUNG BENH NHAN (SUBJECT-WISE NORMALIZATION)
# =====================================================================
def subject_wise_normalize(X, groups, mode='mean_center'):
    """
    Chuan hoa tin hieu theo tung benh nhan (Subject-wise Normalization):
    - mode='mean_center' (Mac dinh): Tru mean thoi gian per-channel cua tung benh nhan
      de triet tieu DC-offset troi dat va dien tro tiep xuc ma KHONG chia std, bao ton 100%
      chenh lech bien do va cong suat song cham (Alpha/Theta Slowing) giua cac benh nhan.
    - mode='zscore': Chuan hoa ca mean=0 va std=1.
    """
    print(f"  [Pre-process] Dang ap dung Subject-wise Normalization (mode='{mode}') cho toan bo dataset...")
    X_norm = np.zeros_like(X, dtype=np.float64)
    unique_groups = np.unique(groups)
    for g in unique_groups:
        mask = (groups == g)
        subj_data = X[mask].astype(np.float64) # shape: (N_epochs, Channels, Times)
        # Tinh mean qua cac epoch va thoi gian cua benh nhan nay tren tung kenh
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
# DATASET DUNG CHUNG HO TRO CA RAW EEG VA ADJACENCY MATRIX
# =====================================================================
class GraphEEGDataset(Dataset):
    """
    Dataset tuong thich cho tat ca cac nhanh (GNN, EEGNet, 1D-CNN):
    - Tu dong nhan X, y va ma tran ke adj ma khong bi phu thuoc phien ban cua src/dataset.py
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
# TRAINING & EVALUATION UTILITIES
# =====================================================================
def train_pytorch_model(model, train_loader, val_loader=None, epochs=35, device='cpu', patience=8, verbose_progress=True):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    best_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None
    
    if verbose_progress:
        print(f"    Bat dau huan luyen mang neural (Toi da {epochs} epochs, Device: {device})...")
        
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
            
        epoch_loss = running_loss / len(train_loader.dataset)
        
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
                        print(f"      -> Early stopping tai epoch {ep+1} (Best Val Loss: {best_loss:.4f})")
                    if best_model_state is not None:
                        model.load_state_dict(best_model_state)
                    break
                    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    return model


def get_pytorch_probs(model, dataloader, device='cpu', desc="Dang du doan"):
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
    Tai tao ma tran ke (Adjacency Matrix) tu 684 dac trung wPLI (4 dai tan x 171 cap).
    Tu dong tim dung vi tri wPLI trong Super Feature Vector (bat dau sau Block 1-4 tai index 1517).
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
# DANH GIA CAP DO BENH NHAN (SUBJECT-LEVEL CLINICAL VOTING)
# =====================================================================
def evaluate_subject_level(y_true_epochs, y_probs_epochs, test_groups, threshold=0.5):
    """
    Danh gia chuan lam sang o cap do Benh nhan (Subject-Level Soft Voting):
    Tong hop xac suat du doan qua tat ca cac epoch cua tung benh nhan rieng biet.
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
    
    return {
        'acc': acc,
        'bal_acc': bal_acc,
        'f1': f1,
        'auc': auc,
        'cm': cm,
        'targets': subj_targets,
        'preds': subj_preds,
        'probs': subj_probs
    }


# =====================================================================
# MAIN PIPELINE HUAN LUYEN (HYBRID ENSEMBLE SOTA)
# =====================================================================
def main():
    print("=" * 75)
    print("=== BAT DAU HUAN LUYEN HYBRID ENSEMBLE MODEL (v3.2 SOTA) ===")
    print("=== Nhanh 1: Adaptive GNN | Nhanh 2: Tree ML (Top-64) | Nhanh 3: EEGNet-v4 ===")
    print("=== Mean-Centering Normalization | Non-Collinear OOF Stacking | Multi-Branch Eval ===")
    print("=" * 75)
    
    # 1. Load Du Lieu
    if not (PROCESSED_DIR / 'X_tensor.npy').exists():
        print(f"Loi: Khong tim thay du lieu tai {PROCESSED_DIR}")
        return
        
    X_raw  = np.load(PROCESSED_DIR / 'X_tensor.npy')
    y_raw  = np.load(PROCESSED_DIR / 'y_labels.npy')
    groups = np.load(PROCESSED_DIR / 'groups.npy')
    
    # Ap dung Mean-Centering Subject-wise Normalization (bao ton bien do giua cac benh nhan)
    X = subject_wise_normalize(X_raw, groups, mode='mean_center')
    y = y_raw
    
    n_classes = len(np.unique(y))
    unique_patients = len(np.unique(groups))
    print(f"Dataset: {X.shape}, So benh nhan: {unique_patients}, Classes: {n_classes} ({np.bincount(y)})")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device huan luyen: {device}\n")
    
    # Setup GroupKFold 5 Folds theo Benh Nhan (Zero Leakage)
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    
    # Luu tru toan bo ket qua tong the (Epoch-level)
    all_targets = []
    all_gcn_probs, all_tree_probs, all_cnn_probs = [], [], []
    all_meta_probs, all_meta_preds = [], []
    all_groups = []
    
    # Luu tru ket qua Subject-level (Patient-level)
    all_subj_targets = []
    all_subj_preds = []
    all_subj_probs = []
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        n_test_patients = len(np.unique(groups[test_idx]))
        print("=" * 65)
        print(f"  --- FOLD {fold+1}/{n_splits} (Test: {n_test_patients} benh nhan, {len(test_idx)} epochs) ---")
        print("=" * 65)
        
        X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
        X_test,  y_test,  groups_test  = X[test_idx],  y[test_idx],  groups[test_idx]
        
        # === B1: TRICH XUAT SUPER FEATURES & TINH TUYEN TOP-64 DAC TRUNG ===
        print("  [1/4] Trich xuat Super Features & Tinh tuyen Top-64 dac trung...")
        X_train_feat, X_test_feat = extract_super_features(X_train, X_test, sfreq=500.0, verbose=False)
        
        # Tai tao Adjacency Matrix cho GNN tu 684 dac trung wPLI
        adj_train = reconstruct_adj(X_train_feat)
        adj_test  = reconstruct_adj(X_test_feat)
        
        # Chon Top-64 dac trung toi uu cho Nhanh Tree ML (tranh loi nguyen so chieu)
        X_train_feat, X_test_feat, selector = select_optimal_features(X_train_feat, y_train, X_test_feat, k=64)
        
        # === B2: OUT-OF-FOLD (OOF) 3-FOLD INNER CV CHONG DATA LEAKAGE CHO META-LEARNER ===
        print("  [2/4] Sinh xac suat Out-Of-Fold (3-Fold Inner Group CV) chong Data Leakage...")
        inner_gkf = GroupKFold(n_splits=3)
        oof_probs_gcn  = np.zeros((len(y_train), n_classes))
        oof_probs_tree = np.zeros((len(y_train), n_classes))
        oof_probs_cnn  = np.zeros((len(y_train), n_classes))
        
        for in_fold, (in_tr, in_va) in enumerate(inner_gkf.split(X_train, y_train, groups=groups_train)):
            # Inner Train / Val sets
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
            
        # === B3: HUAN LUYEN META-LEARNER TREN OOF PREDICTIONS ===
        print("  [3/4] Huan luyen Meta-Learner (Late Fusion voi Non-Collinear Features & Threshold Calibration)...")
        meta_learner = MetaLearner()
        meta_learner.fit(oof_probs_gcn, oof_probs_tree, oof_probs_cnn, y_train)
        weights = meta_learner.get_branch_weights()
        print(f"        -> Nguong xac suat toi uu (Calibrated Threshold): {meta_learner.threshold_:.3f}")
        if weights:
            print(f"        -> Trong so nhanh: GNN={weights.get('GNN_Weight', 0):.3f}, Tree={weights.get('Tree_Weight', 0):.3f}, EEGNet={weights.get('EEGNet_Weight', 0):.3f} (Intercept={weights.get('Intercept', 0):.3f})")
        
        # === B4: HUAN LUYEN FULL BASE LEARNERS TREN X_TRAIN & DU DOAN X_TEST ===
        print("  [4/4] Huan luyen Full Base Models tren toan bo X_train va du doan tap Test...")
        
        # 1. Full Tree Branch
        tree_branch = get_tree_branch()
        tree_branch.fit(X_train_feat, y_train)
        probs_tree_test = tree_branch.predict_proba(X_test_feat)
        
        # Tach 10% Train lam Validation cho Early Stopping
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
        
        # Tinh toan chi tiet diem so tung nhanh rieng le tren tap Test
        acc_gcn = accuracy_score(y_test, np.argmax(probs_gcn_test, axis=1))
        bal_gcn = balanced_accuracy_score(y_test, np.argmax(probs_gcn_test, axis=1))
        auc_gcn = roc_auc_score(y_test, probs_gcn_test[:, 1]) if n_classes == 2 else 0.5
        
        acc_tree = accuracy_score(y_test, np.argmax(probs_tree_test, axis=1))
        bal_tree = balanced_accuracy_score(y_test, np.argmax(probs_tree_test, axis=1))
        auc_tree = roc_auc_score(y_test, probs_tree_test[:, 1]) if n_classes == 2 else 0.5
        
        acc_cnn = accuracy_score(y_test, np.argmax(probs_cnn_test, axis=1))
        bal_cnn = balanced_accuracy_score(y_test, np.argmax(probs_cnn_test, axis=1))
        auc_cnn = roc_auc_score(y_test, probs_cnn_test[:, 1]) if n_classes == 2 else 0.5
        
        fold_acc_epoch = accuracy_score(y_test, preds_epoch)
        fold_bal_epoch = balanced_accuracy_score(y_test, preds_epoch)
        fold_f1_epoch  = f1_score(y_test, preds_epoch, average='macro')
        fold_auc_epoch = roc_auc_score(y_test, probs_epoch[:, 1]) if n_classes == 2 else 0.5
        
        # 5. Subject-Level Soft Voting Prediction (Patient-Level)
        subj_results = evaluate_subject_level(y_test, probs_epoch, groups_test, threshold=meta_learner.threshold_)
        
        print(f"\n  >>> KET QUA TEST CHI TIET FOLD {fold+1}/{n_splits} <<<")
        print(f"  Branch 1 (Adaptive GNN)  : Acc: {acc_gcn:.4f} | Bal-Acc: {bal_gcn:.4f} | AUC: {auc_gcn:.4f}")
        print(f"  Branch 2 (Tree ML 64D)   : Acc: {acc_tree:.4f} | Bal-Acc: {bal_tree:.4f} | AUC: {auc_tree:.4f}")
        print(f"  Branch 3 (EEGNet-v4)     : Acc: {acc_cnn:.4f} | Bal-Acc: {bal_cnn:.4f} | AUC: {auc_cnn:.4f}")
        print(f"  Meta-Learner (Stacking)  : Acc: {fold_acc_epoch:.4f} | Bal-Acc: {fold_bal_epoch:.4f} | F1: {fold_f1_epoch:.4f} | AUC: {fold_auc_epoch:.4f}")
        print(f"  Patient-Level Diagnostic : Acc: {subj_results['acc']:.4f} | Bal-Acc: {subj_results['bal_acc']:.4f} | F1: {subj_results['f1']:.4f} | AUC: {subj_results['auc']:.4f}")
        
        # Thu thap ket qua tat ca cac fold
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
        
        # SHAP Explainability tren Fold 1
        if fold == 0 and HAS_SHAP:
            try:
                print("\n  Chay giai thich mo hinh (XAI) bang SHAP tren Nhanh 2...")
                rf_model = tree_branch.named_steps['clf']
                explainer = shap.TreeExplainer(rf_model)
                X_test_scaled = tree_branch.named_steps['scaler'].transform(X_test_feat)
                shap_values = explainer.shap_values(X_test_scaled[:100])
                
                plt.figure(figsize=(10, 6))
                shap.summary_plot(shap_values[1] if isinstance(shap_values, list) else shap_values, X_test_scaled[:100], show=False)
                plt.savefig('shap_summary_fold1.png', bbox_inches='tight')
                plt.close()
                print("  Da luu bieu do SHAP tai `shap_summary_fold1.png`")
            except Exception as e:
                print(f"  Bo qua SHAP vi loi: {e}")

    # =========================================================
    # TONG KET TOAN DIEN: COMPARATIVE MULTI-BRANCH SUMMARY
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
    
    print("\n" + "=" * 75)
    print("=== BANG SO SANH HIEU NANG KHOA HOC (5-FOLD GROUP-CV SUMMARY) ===")
    print("=" * 75)
    print(f"{'Mo Hinh / Phuong Phap':<28} | {'Accuracy':<10} | {'Bal-Acc':<10} | {'F1-Macro':<10} | {'AUC-ROC':<10}")
    print("-" * 75)
    print(f"{'Nhanh 1: Adaptive GNN':<28} | {m_gcn[0]:<10.4f} | {m_gcn[1]:<10.4f} | {m_gcn[2]:<10.4f} | {m_gcn[3]:<10.4f}")
    print(f"{'Nhanh 2: Tree ML (Top-64)':<28} | {m_tree[0]:<10.4f} | {m_tree[1]:<10.4f} | {m_tree[2]:<10.4f} | {m_tree[3]:<10.4f}")
    print(f"{'Nhanh 3: EEGNet-v4':<28} | {m_cnn[0]:<10.4f} | {m_cnn[1]:<10.4f} | {m_cnn[2]:<10.4f} | {m_cnn[3]:<10.4f}")
    print(f"{'Meta-Learner (Late Fusion)':<28} | {m_meta[0]:<10.4f} | {m_meta[1]:<10.4f} | {m_meta[2]:<10.4f} | {m_meta[3]:<10.4f}")
    print("-" * 75)
    print(f"{'Patient-Level Voting (Final)':<28} | {m_subj[0]:<10.4f} | {m_subj[1]:<10.4f} | {m_subj[2]:<10.4f} | {m_subj[3]:<10.4f}")
    print("=" * 75)
    
    print(f"\nConfusion Matrix (Patient-Level, N={len(all_subj_targets)} benh nhan):")
    print(confusion_matrix(all_subj_targets, all_subj_preds))
    print("\nClassification Report (Patient-Level Diagnostic):")
    print(classification_report(all_subj_targets, all_subj_preds))
    print("=" * 75)


if __name__ == '__main__':
    main()

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from src.pipeline import build_ml_pipeline

# =====================================================================
# NHANH 1: ADAPTIVE SPATIO-TEMPORAL GRAPH NEURAL NETWORK (GNN)
# =====================================================================
class GCNLayer(nn.Module):
    """
    Graph Convolutional Layer chuan voi co che bien doi tuyen tinh.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
    def forward(self, x, adj):
        # x: (B, num_nodes, in_features)
        # adj: (B, num_nodes, num_nodes)
        support = self.linear(x)
        out = torch.bmm(adj, support)
        return out


class GCNBranch(nn.Module):
    """
    Adaptive Spatio-Temporal Graph Neural Network cho EEG 19 kenh:
    - Tiep nhan tensor tin hieu (B, 19, T) hoac node features (B, 19, F)
    - Tu dong trich xuat dac trung thoi gian-tan so cho moi dien cuc (Node Temporal Encoder)
    - Ket hop Ma tran ke tinh (wPLI) va Ma tran tuong quan dong hoc duoc (Adaptive Adjacency)
    - Graph Readout (Mean + Max Pooling) va MLP phan loai.
    """
    def __init__(self, num_nodes=19, in_channels=19, node_features=16, hidden_dim=32, n_classes=2, dropout=0.3):
        super(GCNBranch, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        
        # 1. Node Temporal Encoder: Bien chuoi song tho cua moi dien cuc thanh vector nhung node_features chieu
        self.node_encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=63, stride=16, padding=31),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Conv1d(16, node_features, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(node_features),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Projection neu dau vao da la node features
        self.feature_proj = nn.Linear(node_features, hidden_dim)
        
        # 2. Learnable Node Embeddings de tao Adaptive Adjacency Matrix
        self.node_embed1 = nn.Parameter(torch.randn(num_nodes, 8))
        self.node_embed2 = nn.Parameter(torch.randn(num_nodes, 8))
        
        # 3. Cac tang Graph Convolution
        self.gc1 = GCNLayer(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(num_nodes)
        self.gc2 = GCNLayer(hidden_dim, hidden_dim * 2)
        self.bn2 = nn.BatchNorm1d(num_nodes)
        
        # 4. Readout & Classifier Head (Mean + Max Pooling -> hidden_dim * 4)
        in_fc = hidden_dim * 4
        self.classifier = nn.Sequential(
            nn.Linear(in_fc, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes)
        )
        
    def _normalize_adj(self, adj):
        """Chuan hoa bac doi xung: D^(-1/2) * (A + I) * D^(-1/2)"""
        B, N, _ = adj.shape
        I = torch.eye(N, device=adj.device).unsqueeze(0).expand(B, -1, -1)
        A_hat = adj + I
        deg = torch.sum(A_hat, dim=-1)
        deg_inv_sqrt = torch.pow(deg + 1e-6, -0.5)
        D_inv_sqrt = torch.diag_embed(deg_inv_sqrt)
        return torch.bmm(torch.bmm(D_inv_sqrt, A_hat), D_inv_sqrt)
        
    def forward(self, x, adj=None):
        # x co the la (B, 19, T) hoac (B, 19, F)
        if x.dim() == 4:
            x = x.squeeze(1) # (B, 1, 19, T) -> (B, 19, T)
            
        B = x.size(0)
        
        if x.dim() == 3 and x.size(2) > 64:
            # Dau vao la raw time-series: (B, 19, T)
            x_reshaped = x.view(B * self.num_nodes, 1, -1) # (B*19, 1, T)
            node_feats = self.node_encoder(x_reshaped).squeeze(-1) # (B*19, node_features)
            h = node_feats.view(B, self.num_nodes, -1) # (B, 19, node_features)
            h = self.feature_proj(h) # (B, 19, hidden_dim)
        elif x.dim() == 3:
            # Da la node features (B, 19, F)
            if x.size(-1) != self.hidden_dim:
                h = nn.Linear(x.size(-1), self.hidden_dim).to(x.device)(x)
            else:
                h = x
        else:
            raise ValueError(f'Unsupported input shape: {x.shape}')
            
        # Ma tran ke thich ung: A_learn = Softmax(ReLU(E1 @ E2.T))
        A_learn = F.softmax(F.relu(torch.mm(self.node_embed1, self.node_embed2.t())), dim=-1).unsqueeze(0).expand(B, -1, -1)
        
        if adj is not None:
            A_norm = self._normalize_adj(adj)
            A_combined = 0.6 * A_norm + 0.4 * A_learn
        else:
            A_combined = A_learn
            
        # Graph Convolutions
        h = F.gelu(self.bn1(self.gc1(h, A_combined)))
        h = F.gelu(self.bn2(self.gc2(h, A_combined))) # (B, 19, hidden_dim * 2)
        
        # Readout: Mean Pooling + Max Pooling
        h_mean = torch.mean(h, dim=1)
        h_max, _ = torch.max(h, dim=1)
        graph_repr = torch.cat([h_mean, h_max], dim=-1) # (B, hidden_dim * 4)
        
        logits = self.classifier(graph_repr)
        return logits


# =====================================================================
# NHANH 2: RANDOM FOREST & RIEMANNIAN ML (TREE BRANCH)
# =====================================================================
def get_tree_branch(n_estimators=200, max_depth=15, random_state=42):
    """
    Tra ve ML Pipeline chuan tich hop Z-score, class_weight='balanced'
    va Random Forest toi uu cho dac trung bang (Super Features / FBRM).
    """
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=random_state,
        n_jobs=-1
    )
    return build_ml_pipeline(rf)


# =====================================================================
# NHANH 3: DEEP LEARNING (EEGNet-v4 & COMPACT SPATIAL-TEMPORAL CNN)
# =====================================================================
class EEGNetBranch(nn.Module):
    """
    EEGNet-v4 Architecture (Lawhern et al., 2018):
    Kien truc chuan vang trong xu ly EEG lam sang:
    1. Temporal Convolution: Loc dai tan so thich ung truc tiep tu tin hieu tho.
    2. Depthwise Spatial Convolution: Loc khong gian ket hop 19 dien cuc (CSP-like).
    3. Separable Convolution: Toi uu so luong tham so (~2,500 params) chong overfitting triet de.
    """
    def __init__(self, in_channels=19, n_classes=2, F1=8, D=2, F2=16, kernel_length=64, dropout_rate=0.25):
        super(EEGNetBranch, self).__init__()
        self.F1 = F1
        self.D = D
        self.F2 = F2
        
        # Block 1: Temporal Conv + Depthwise Spatial Conv
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1 * D, (in_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout_rate)
        
        # Block 2: Separable Conv (Spatial-Temporal)
        self.separable_depth = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.separable_point = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout_rate)
        
        # Global Adaptive Pool de co dinh chieu ra doc lap voi do dai tin hieu T
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 8))
        
        # Classifier Head
        self.classifier = nn.Sequential(
            nn.Linear(F2 * 8, 32),
            nn.ELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, n_classes)
        )
        
    def forward(self, x):
        # x: (B, 19, T) hoac (B, 1, 19, T)
        if x.dim() == 3:
            x = x.unsqueeze(1) # (B, 1, 19, T)
            
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)
        
        # Block 2
        x = self.separable_depth(x)
        x = self.separable_point(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)
        
        # Global Readout
        x = self.adaptive_pool(x)
        x = x.flatten(start_dim=1)
        logits = self.classifier(x)
        return logits


class CNN1DBranch(nn.Module):
    """
    Backwards-compatible wrapper: Dinh tuyen sang EEGNet-v4 de dat hieu nang lam sang toi uu.
    """
    def __init__(self, in_channels=19, n_classes=2):
        super(CNN1DBranch, self).__init__()
        self.eegnet = EEGNetBranch(in_channels=in_channels, n_classes=n_classes)
        
    def forward(self, x):
        return self.eegnet(x)


# =====================================================================
# META-LEARNER (OUT-OF-FOLD LATE FUSION WITH THRESHOLD CALIBRATION)
# =====================================================================
from sklearn.metrics import balanced_accuracy_score

class MetaLearner:
    """
    Late Fusion Stacking Meta-Learner:
    - Ket hop xac suat dau ra tu 3 nhanh (GNN, Tree, Deep Learning).
    - Triet tieu da cong tuyen (Non-collinear): chi lay xac suat lop duong P1 khi phan loai nhi phan (3 cot).
    - Su dung Logistic Regression co hieu chinh L2 va class_weight='balanced' de chong Overfitting.
    - Tu dong can chinh nguong quyet dinh toi uu (Threshold Calibration) dua tren Balanced Accuracy.
    """
    def __init__(self, penalty='l2', C=1.0):
        self.meta_clf = LogisticRegression(
            penalty=penalty,
            C=C,
            random_state=42,
            max_iter=1000,
            class_weight='balanced'
        )
        self.threshold_ = 0.5
        self.is_binary = True
        
    def _create_meta_features(self, probs_gcn, probs_tree, probs_cnn):
        if probs_gcn.shape[1] == 2:
            self.is_binary = True
            # Chi lay xac suat lop 1 de triet tieu 100% hien tuong da cong tuyen
            return np.column_stack([probs_gcn[:, 1], probs_tree[:, 1], probs_cnn[:, 1]])
        else:
            self.is_binary = False
            return np.concatenate([probs_gcn, probs_tree, probs_cnn], axis=1)
        
    def fit(self, probs_gcn, probs_tree, probs_cnn, y):
        X_meta = self._create_meta_features(probs_gcn, probs_tree, probs_cnn)
        self.meta_clf.fit(X_meta, y)
        
        # Can chinh nguong toi uu tren tap OOF neu la bai toan 2 lop
        if len(np.unique(y)) == 2:
            train_probas = self.meta_clf.predict_proba(X_meta)[:, 1]
            best_th = 0.5
            best_bal_acc = 0.0
            for th in np.linspace(0.2, 0.8, 61):
                preds_th = (train_probas >= th).astype(int)
                score = balanced_accuracy_score(y, preds_th)
                if score > best_bal_acc:
                    best_bal_acc = score
                    best_th = th
            self.threshold_ = float(best_th)
        else:
            self.threshold_ = 0.5
            
        return self
        
    def predict(self, probs_gcn, probs_tree, probs_cnn, threshold=None):
        probs = self.predict_proba(probs_gcn, probs_tree, probs_cnn)
        if probs.shape[1] == 2:
            th = threshold if threshold is not None else self.threshold_
            return (probs[:, 1] >= th).astype(int)
        return np.argmax(probs, axis=1)
        
    def predict_proba(self, probs_gcn, probs_tree, probs_cnn):
        X_meta = self._create_meta_features(probs_gcn, probs_tree, probs_cnn)
        return self.meta_clf.predict_proba(X_meta)
        
    def get_branch_weights(self):
        """Tra ve trong so ma Meta-Learner dat vao tung nhanh"""
        if hasattr(self.meta_clf, 'coef_') and self.is_binary:
            coefs = self.meta_clf.coef_[0]
            return {
                'GNN_Weight': float(coefs[0]),
                'Tree_Weight': float(coefs[1]),
                'EEGNet_Weight': float(coefs[2]),
                'Intercept': float(self.meta_clf.intercept_[0])
            }
        return {}

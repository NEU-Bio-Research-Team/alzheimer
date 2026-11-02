import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, accuracy_score
import mne

# Import các mô hình học sâu từ thư mục models
from models.eegnet import EEGNet
from models.shallow_convnet import ShallowConvNet
from models.eeg_tcnet import EEGTCNet

def bandpass_filter_signals(X, sfreq=500.0, l_freq=4.0, h_freq=30.0):
    X_filtered = np.zeros_like(X)
    for i in range(X.shape[0]):
        X_filtered[i] = mne.filter.filter_data(
            X[i], sfreq=sfreq, l_freq=l_freq, h_freq=h_freq, verbose=False
        )
    return X_filtered

def train_evaluate_model(model_name, model, train_loader, test_loader, device, epochs=10):
    print(f"\n--- Đang huấn luyện mô hình: {model_name} ---")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_y in train_loader:
            # Đảm bảo batch_X có dạng (Batch, 1, Channels, Times) nếu mô hình yêu cầu 4D
            if batch_X.ndim == 3:
                batch_X = batch_X.unsqueeze(1) # Chuyển từ (Batch, C, T) -> (Batch, 1, C, T)
                
            batch_X, batch_y = batch_X.to(device), batch_y.to(device).long()
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {total_loss/len(train_loader):.4f}")
        
    # Đánh giá
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            if batch_X.ndim == 3:
                batch_X = batch_X.unsqueeze(1)
                
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(batch_y.numpy().astype(int))
            
    acc = accuracy_score(all_targets, all_preds)
    print(f"\nKết quả {model_name} - Accuracy: {acc*100:.2f}%")
    print(classification_report(all_targets, all_preds, target_names=['AD', 'FTD'], zero_division=0))
    return acc

def run_benchmarks():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Sử dụng thiết bị: {device}")

    config_path = Path("config/config.yaml")
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
        
    processed_dir = Path(config['paths']['processed_dir'])
    X = np.load(processed_dir / 'X_tensor.npy')
    y = np.load(processed_dir / 'y_labels.npy')
    groups = np.load(processed_dir / 'groups.npy')
    
    mask = (y == 1) | (y == 2)
    X = X[mask]
    y = y[mask]
    groups = groups[mask]
    y = np.where(y == 2, 1, 0)
    
    X = bandpass_filter_signals(X, sfreq=500.0, l_freq=4.0, h_freq=30.0)
    
    test_size = 1.0 - config['data']['train_split']
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=config['training']['random_seed'])
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    
    train_dataset = TensorDataset(torch.tensor(X[train_idx], dtype=torch.float32), torch.tensor(y[train_idx]))
    test_dataset = TensorDataset(torch.tensor(X[test_idx], dtype=torch.float32), torch.tensor(y[test_idx]))
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Khởi tạo các mô hình đối chứng
    try:
        eegnet_model = EEGNet(n_channels=19, n_times=2500, n_classes=2)
    except TypeError:
        # Dự phòng trường hợp eegnet.py không nhận tham số đầu vào
        eegnet_model = EEGNet()

    models = {
        "EEGNet": eegnet_model,
        "ShallowConvNet": ShallowConvNet(n_channels=19, n_times=2500, n_classes=2),
        "EEG-TCNet": EEGTCNet(n_channels=19, n_times=2500, n_classes=2)
    }
    
    results = {}
    for name, mdl in models.items():
        acc = train_evaluate_model(name, mdl, train_loader, test_loader, device, epochs=10)
        results[name] = acc
        
    print("\n" + "="*40)
    print("TỔNG KẾT SO SÁNH HIỆU SUẤT ĐỐI CHỨNG")
    print("="*40)
    for name, acc in results.items():
        print(f"- {name}: {acc*100:.2f}% Accuracy")
    print(f"- FBRM + RBF-SVM (Chiến thắng): ~80-81% Accuracy")

if __name__ == '__main__':
    run_benchmarks()
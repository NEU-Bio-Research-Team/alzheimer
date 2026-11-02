import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler

class EEGDataset(Dataset):
    """
    Lớp Dataset tùy chỉnh cho tín hiệu EEG
    """
    def __init__(self, X, y, adj=None, expand_dims=True, **kwargs):
        """
        Khởi tạo dataset với Numpy Arrays đã được xử lý
        """
        self.X = X
        self.y = y
        self.adj = adj
        
        # 2. BÍ QUYẾT ĐỊNH HÌNH TENSOR CHO EEGNET:
        # EEGNet (mạng CNN 2D) yêu cầu đầu vào phải có 4 chiều: [Batch, Channel, Height, Width]
        # Với EEG, ta coi nó như ảnh 1 chiều cao: [Batch, 1, Channels, Time]
        # Nếu expand_dims=True, ta chèn thêm 1 chiều ảo (giống như ảnh đen trắng có 1 kênh màu)
        if expand_dims:
            self.X = np.expand_dims(self.X, axis=1) 
            # Kích thước sẽ biến từ (N, 19, 1250) thành (N, 1, 19, 1250)
            
        # 3. Chuyển đổi Numpy Array sang PyTorch Tensor
        self.X = torch.tensor(self.X, dtype=torch.float32)
        # Nhãn (Class) trong bài toán phân loại bắt buộc phải dùng kiểu Long (Số nguyên)
        self.y = torch.tensor(self.y, dtype=torch.long)
        
        if self.adj is not None:
            self.adj = torch.tensor(self.adj, dtype=torch.float32)
            
    def __len__(self):
        """
        Khai báo cho PyTorch biết tổng số lượng mẫu (epochs) có trong tập dữ liệu.
        """
        return len(self.y)
    
    def __getitem__(self, idx):
        """
        Hàm cốt lõi: Khi PyTorch yêu cầu "Lấy cho tôi mẫu thứ i", hàm này sẽ chạy.
        """
        if self.adj is not None:
            return self.X[idx], self.y[idx], self.adj[idx]
        return self.X[idx], self.y[idx]

def get_dataloaders(x_path, y_path, groups_path, batch_size=32, train_split=0.8):
    """
    Hàm tiện ích để tạo ra 2 DataLoader (Huấn luyện và Kiểm thử)
    Được cập nhật để dùng GroupShuffleSplit và Local Scaling.
    """
    X = np.load(x_path)
    y = np.load(y_path)
    groups = np.load(groups_path)
    
    # 1. Thay thế GroupShuffleSplit bằng GroupKFold để chống rò rỉ (Zero Data Leakage)
    n_splits = max(2, int(1.0 / (1.0 - train_split)))
    gkf = GroupKFold(n_splits=n_splits)
    train_idx, test_idx = next(gkf.split(X, y, groups=groups))
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    # 2. Local Z-Score Scaling (chỉ fit trên tập Train)
    n_epochs_train, n_channels, n_times = X_train.shape
    scaler = StandardScaler()
    
    X_train_reshaped = X_train.transpose(0, 2, 1).reshape(-1, n_channels)
    X_train_scaled = scaler.fit_transform(X_train_reshaped)
    X_train = X_train_scaled.reshape(X_train.shape[0], n_times, n_channels).transpose(0, 2, 1)
    
    X_test_reshaped = X_test.transpose(0, 2, 1).reshape(-1, n_channels)
    X_test_scaled = scaler.transform(X_test_reshaped)
    X_test = X_test_scaled.reshape(X_test.shape[0], n_times, n_channels).transpose(0, 2, 1)
    
    # 3. Khởi tạo dataset tổng
    train_dataset = EEGDataset(X_train, y_train, expand_dims=True)
    test_dataset = EEGDataset(X_test, y_test, expand_dims=True)
    
    # 4. Đóng gói vào DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

# ==========================================
# CÁCH CHẠY THỬ (TESTING)
# ==========================================
if __name__ == '__main__':
    # Giả lập load dữ liệu đã xử lý từ bài trước
    X_FILE = Path('data/03_processed/X_tensor.npy')
    Y_FILE = Path('data/03_processed/y_labels.npy')
    GROUPS_FILE = Path('data/03_processed/groups.npy')
    
    # Nếu file đã tồn tại, ta in ra kích thước của 1 Batch thử
    if X_FILE.exists() and Y_FILE.exists() and GROUPS_FILE.exists():
        train_loader, test_loader = get_dataloaders(X_FILE, Y_FILE, GROUPS_FILE, batch_size=32)
        
        # Bốc ngẫu nhiên 1 batch ra để xem
        batch_X, batch_y = next(iter(train_loader))
        print(f"Kích thước 1 Batch X (Đầu vào GPU): {batch_X.shape}") 
        # Kỳ vọng: torch.Size([32, 1, 19, 1250])
        print(f"Kích thước 1 Batch y (Nhãn): {batch_y.shape}")
        # Kỳ vọng: torch.Size([32])
    else:
        print("Chưa có file dữ liệu processed. Hãy chạy file src/preprocessing.py trước!")
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path

class EEGDataset(Dataset):
    """
    Lớp Dataset tùy chỉnh cho tín hiệu EEG
    """
    def __init__(self, x_path, y_path, expand_dims=True):
        """
        Khởi tạo và load dữ liệu từ ổ cứng vào RAM.
        """
        # 1. Load các mảng numpy từ file .npy
        self.X = np.load(x_path)
        self.y = np.load(y_path)
        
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
        
    def __len__(self):
        """
        Khai báo cho PyTorch biết tổng số lượng mẫu (epochs) có trong tập dữ liệu.
        """
        return len(self.y)
    
    def __getitem__(self, idx):
        """
        Hàm cốt lõi: Khi PyTorch yêu cầu "Lấy cho tôi mẫu thứ i", hàm này sẽ chạy.
        """
        return self.X[idx], self.y[idx]

def get_dataloaders(x_path, y_path, batch_size=32, train_split=0.8):
    """
    Hàm tiện ích để tạo ra 2 DataLoader (Huấn luyện và Kiểm thử)
    """
    # Khởi tạo dataset tổng
    full_dataset = EEGDataset(x_path, y_path, expand_dims=True)
    
    # Tính toán số lượng cho Train và Test
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    test_size = total_size - train_size
    
    # Tách dataset một cách ngẫu nhiên
    train_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, test_size]
    )
    
    # Đóng gói vào DataLoader
    # Chỉ shuffle (xáo trộn) tập Train. Tập Test chỉ để đánh giá nên không cần xáo trộn.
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
    
    # Nếu file đã tồn tại, ta in ra kích thước của 1 Batch thử
    if X_FILE.exists() and Y_FILE.exists():
        train_loader, test_loader = get_dataloaders(X_FILE, Y_FILE, batch_size=32)
        
        # Bốc ngẫu nhiên 1 batch ra để xem
        batch_X, batch_y = next(iter(train_loader))
        print(f"Kích thước 1 Batch X (Đầu vào GPU): {batch_X.shape}") 
        # Kỳ vọng: torch.Size([32, 1, 19, 1250])
        print(f"Kích thước 1 Batch y (Nhãn): {batch_y.shape}")
        # Kỳ vọng: torch.Size([32])
    else:
        print("Chưa có file dữ liệu processed. Hãy chạy file src/preprocessing.py trước!")
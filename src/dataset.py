import yaml
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit

class EEGDataset(Dataset):
    """Lớp Dataset nạp ma trận (Đã loại bỏ cơ chế split nội bộ)"""
    def __init__(self, X, y, expand_dims=True):
        self.X = X
        self.y = y
        if expand_dims:
            self.X = np.expand_dims(self.X, axis=1) 
        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.long)
        
    def __len__(self):
        return len(self.y)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def get_dataloaders(config_path="config/config.yaml"):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
        
    processed_dir = Path(config['paths']['processed_dir'])
    x_path = processed_dir / 'X_tensor.npy'
    y_path = processed_dir / 'y_labels.npy'
    groups_path = processed_dir / 'groups.npy' # Đọc thẻ bệnh nhân
    
    if not groups_path.exists():
        raise FileNotFoundError("Chưa có file groups.npy. Hãy chạy lại preprocessing.py!")
        
    X = np.load(x_path)
    y = np.load(y_path)
    groups = np.load(groups_path)
    
    batch_size = config['data']['batch_size']
    train_split = config['data']['train_split']
    test_size = 1.0 - train_split
    num_workers = config['data']['num_workers']
    seed = config['training']['random_seed']
    
    # ========================================================
    # THUẬT TOÁN CÁCH LY BỆNH NHÂN (SUBJECT-WISE SPLIT)
    # ========================================================
    # Thuật toán này đảm bảo: Toàn bộ Epoch của bệnh nhân N sẽ NẰM TRỌN 
    # ở tập Train HOẶC tập Test, tuyệt đối không có sự lai tạp.
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    
    # In báo cáo bảo mật rò rỉ dữ liệu (Leakage Audit)
    train_patients = set(groups[train_idx])
    test_patients = set(groups[test_idx])
    leakage = train_patients.intersection(test_patients)
    
    print("\n--- BÁO CÁO CÁCH LY DỮ LIỆU ---")
    print(f"Số bệnh nhân ở tập Train: {len(train_patients)}")
    print(f"Số bệnh nhân ở tập Test:  {len(test_patients)}")
    print(f"Bệnh nhân bị rò rỉ (Nằm ở cả 2 tập): {len(leakage)}")
    if len(leakage) > 0:
        raise ValueError("PHÁT HIỆN RÒ RỈ DỮ LIỆU! Kiểm tra lại thuật toán chia.")
    print("-------------------------------\n")
    
    # Chia mảng vật lý
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    train_dataset = EEGDataset(X_train, y_train, expand_dims=True)
    test_dataset = EEGDataset(X_test, y_test, expand_dims=True)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                             num_workers=num_workers, pin_memory=True)
    
    return train_loader, test_loader

if __name__ == '__main__':
    train_loader, test_loader = get_dataloaders()
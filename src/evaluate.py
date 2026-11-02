import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

# Import từ các file của bạn
from dataset import get_dataloaders
from models.eegnet import EEGNet

def evaluate_model():
    # 1. CẤU HÌNH VÀ TẢI DỮ LIỆU
    X_FILE = Path('data/03_processed/X_tensor.npy')
    Y_FILE = Path('data/03_processed/y_labels.npy')
    GROUPS_FILE = Path('data/03_processed/groups.npy')
    MODEL_PATH = Path('models_saved/eegnet_best.pth')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Đang đánh giá mô hình trên: {device}...")
    
    _, test_loader = get_dataloaders(X_FILE, Y_FILE, GROUPS_FILE, batch_size=32)
    
    # Lấy kích thước samples thực tế từ batch đầu tiên để tránh lỗi RuntimeError
    for batch_X, _ in test_loader:
        n_samples = batch_X.shape[-1]
        break
        
    # 2. KHỞI TẠO MÔ HÌNH VÀ NẠP TRỌNG SỐ (LOAD WEIGHTS)
    model = EEGNet(n_classes=2, channels=19, samples=n_samples)
    
    # Nạp "bộ não" đã học xong vào mô hình
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval() # QUAN TRỌNG: Tắt Dropout và BatchNorm
    
    # 3. TIẾN HÀNH DỰ ĐOÁN
    all_preds = []
    all_targets = []
    
    # Không tính đạo hàm để tăng tốc độ và tiết kiệm RAM
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            
            # Hàm argmax để chọn class có xác suất cao nhất
            _, predicted = torch.max(outputs.data, 1)
            
            # Đẩy kết quả từ GPU về CPU và lưu vào mảng Numpy
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(batch_y.numpy())
            
    # 4. TÍNH TOÁN CÁC ĐỘ ĐO TOÁN HỌC (Math Metrics)
    print("\n" + "="*50)
    print("BÁO CÁO KẾT QUẢ PHÂN LOẠI (CLASSIFICATION REPORT)")
    print("="*50)
    # class 0 có thể là FTD, class 1 là AD
    target_names = ['FTD (0)', 'AD (1)']
    print(classification_report(all_targets, all_preds, target_names=target_names))
    
    # 5. VẼ MA TRẬN NHẦM LẪN (Confusion Matrix)
    cm = confusion_matrix(all_targets, all_preds)
    
    plt.figure(figsize=(8, 6))
    # Dùng Seaborn (thư viện vũ khí bí mật) để vẽ Heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Ma trận nhầm lẫn (Confusion Matrix) - EEGNet')
    plt.ylabel('Thực tế (True Label)')
    plt.xlabel('Dự đoán (Predicted Label)')
    
    # Lưu ảnh vào thư mục reports/figures
    save_dir = Path('reports/figures')
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / 'confusion_matrix.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    print(f"\n✅ Đã lưu đồ thị Ma trận nhầm lẫn tại: {save_path}")
    # plt.show() # Uncomment dòng này nếu bạn muốn hiển thị trực tiếp trong VS Code

if __name__ == '__main__':
    evaluate_model()
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

# Import từ các file trong dự án của chúng ta
from dataset import get_dataloaders
from models.eegnet import EEGNet

def train_model():
    # ==========================================
    # 1. CẤU HÌNH CƠ BẢN (Configurations)
    # ==========================================
    X_FILE = Path('data/03_processed/X_tensor.npy')
    Y_FILE = Path('data/03_processed/y_labels.npy')
    GROUPS_FILE = Path('data/03_processed/groups.npy')
    MODEL_SAVE_PATH = Path('models_saved/eegnet_best.pth')
    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    MAX_EPOCHS = 50
    
    # Tự động chọn GPU nếu có, nếu không thì dùng CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Bắt đầu huấn luyện trên thiết bị: {device}")

    # ==========================================
    # 2. KHỞI TẠO DỮ LIỆU & MÔ HÌNH
    # ==========================================
    train_loader, test_loader = get_dataloaders(X_FILE, Y_FILE, GROUPS_FILE, batch_size=BATCH_SIZE)
    
    # Lấy kích thước samples thực tế từ batch đầu tiên để tránh lỗi RuntimeError do sai shape
    for batch_X, _ in train_loader:
        n_samples = batch_X.shape[-1]
        break
        
    model = EEGNet(n_classes=2, channels=19, samples=n_samples).to(device)
    
    # ==========================================
    # 3. HÀM MẤT MÁT VÀ TỐI ƯU HÓA (Math Engines)
    # ==========================================
    # CrossEntropyLoss: Hàm đo khoảng cách giữa xác suất dự đoán và nhãn thực tế
    criterion = nn.CrossEntropyLoss()
    
    # Adam: Thuật toán Gradient Descent nâng cao (có gia tốc)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_test_acc = 0.0 # Biến để theo dõi mô hình tốt nhất

    # ==========================================
    # 4. VÒNG LẶP HUẤN LUYỆN (The Training Loop)
    # ==========================================
    for epoch in range(MAX_EPOCHS):
        
        # --- BƯỚC HỌC (TRAINING) ---
        model.train() # Đặt mô hình ở chế độ học
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            # 1. Reset đạo hàm của vòng trước về 0
            optimizer.zero_grad()
            
            # 2. Forward pass: Dự đoán
            outputs = model(batch_X)
            
            # 3. Tính Loss (Độ cao của hòn bi)
            loss = criterion(outputs, batch_y)
            
            # 4. Backward pass: Tính Đạo hàm (Độ dốc) bằng Calculus
            loss.backward()
            
            # 5. Lăn hòn bi xuống dốc (Cập nhật trọng số)
            optimizer.step()
            
            # Thống kê
            train_loss += loss.item() * batch_X.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += batch_y.size(0)
            correct_train += (predicted == batch_y).sum().item()
            
        train_acc = 100 * correct_train / total_train
        train_loss = train_loss / total_train
        
        # --- BƯỚC KIỂM THỬ (VALIDATION) ---
        model.eval() # Tắt tính năng học, chỉ kiểm tra
        correct_test = 0
        total_test = 0
        
        # Tắt engine tính Đạo hàm (để tiết kiệm RAM vì ta không học ở bước này)
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                total_test += batch_y.size(0)
                correct_test += (predicted == batch_y).sum().item()
                
        test_acc = 100 * correct_test / total_test
        
        print(f"Epoch [{epoch+1}/{MAX_EPOCHS}] | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
        
        # Lưu lại mô hình có điểm Test tốt nhất
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
    print(f"\n✅ Hoàn thành! Mô hình tốt nhất (Test Acc: {best_test_acc:.2f}%) đã được lưu tại {MODEL_SAVE_PATH}")

if __name__ == '__main__':
    train_model()
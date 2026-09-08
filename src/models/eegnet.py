import torch
import torch.nn as nn

class EEGNet(nn.Module):
    """
    Kiến trúc EEGNet (Lawhern et al., 2018) được thiết kế ĐỘC QUYỀN cho tín hiệu não.
    Tách biệt hoàn toàn việc học Không gian (Spatial) và Thời gian (Temporal).
    """
    def __init__(self, n_classes: int = 2, channels: int = 19, samples: int = 1250, 
                 dropout_rate: float = 0.5, kernel_length: int = 64, 
                 F1: int = 8, D: int = 2, F2: int = 16):
        super(EEGNet, self).__init__()
        
        # ========================================================
        # BLOCK 1: TEMPORAL CONVOLUTION (Bộ lọc Tần số)
        # ========================================================
        # Bản chất: Giống hệt một bộ lọc Bandpass (Fourier), chạy dọc theo trục Thời gian
        self.block1 = nn.Sequential(
            # Input: [Batch, 1, Channels, Samples]
            # kernel (1, kernel_length) chỉ trượt ngang theo thời gian, KHÔNG trượt dọc
            nn.Conv2d(1, F1, (1, kernel_length), padding='same', bias=False),
            nn.BatchNorm2d(F1)
        )
        
        # ========================================================
        # BLOCK 2: DEPTHWISE SPATIAL CONVOLUTION (Bộ lọc Không gian)
        # ========================================================
        # Bản chất: Giống thuật toán PCA/ICA, quét qua toàn bộ các điện cực cùng 1 lúc
        self.block2 = nn.Sequential(
            # Kích thước (channels, 1) quét sạch 1 chiều dọc không gian.
            # Thuộc tính groups=F1 là chìa khóa: Ép nó không được trộn lẫn các băng tần với nhau!
            nn.Conv2d(F1, F1 * D, (channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(), # Giữ lại các thung lũng (điện thế âm) của dòng điện
            nn.AvgPool2d((1, 4)), # Nén dữ liệu thời gian lại 4 lần
            nn.Dropout(dropout_rate)
        )
        
        # ========================================================
        # BLOCK 3: SEPARABLE CONVOLUTION (Tổng hợp Đặc trưng)
        # ========================================================
        self.block3 = nn.Sequential(
            # Bước 1: Depthwise - Tích chập chiều sâu
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding='same', groups=F1 * D, bias=False),
            # Bước 2: Pointwise - Tổng hợp thông tin các lớp đặc trưng
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)), # Nén thời gian thêm 8 lần nữa
            nn.Dropout(dropout_rate)
        )
        
        self.flatten = nn.Flatten()
        
        # ========================================================
        # KỸ THUẬT AUTO-SHAPE: TỰ ĐỘNG TÍNH CHIỀU DÀI VECTOR ĐẦU RA
        # ========================================================
        # Thay vì ngồi nhẩm công thức toán học dễ sai, ta ném thử một Tensor ảo vào 
        # cỗ máy để xem đầu ra có độ dài bao nhiêu.
        with torch.no_grad():
            mock_tensor = torch.zeros(1, 1, channels, samples)
            mock_out = self.block1(mock_tensor)
            mock_out = self.block2(mock_out)
            mock_out = self.block3(mock_out)
            out_dim = self.flatten(mock_out).shape[1]
            
        # ========================================================
        # CLASSIFIER: Đưa ra quyết định cuối cùng
        # ========================================================
        self.classifier = nn.Linear(out_dim, n_classes)
        
    def forward(self, x):
        """
        Định nghĩa dòng chảy của dữ liệu (Forward Pass)
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.flatten(x)
        out = self.classifier(x) # Trả về xác suất dự đoán (Logits)
        return out

# ==========================================
# KHỐI KIỂM TRA ĐỘC LẬP (TESTING BLOCK)
# ==========================================
if __name__ == '__main__':
    # 1. Giả lập một Tensor Tensor bốc ra từ DataLoader
    # Kích thước: 32 (Batch), 1 (Kênh ảo), 19 (Điện cực), 1250 (Thời điểm của Epoch 5s ở 250Hz)
    test_batch = torch.randn(32, 1, 19, 1250)
    print(f"Tensor đầu vào (Input): {test_batch.shape}")
    
    # 2. Khởi tạo cỗ máy
    # Ở bài toán ds004505, n_classes = 3 nếu dùng đủ (HC, AD, FTD), hoặc = 2 nếu chỉ phân loại AD vs FTD.
    model = EEGNet(n_classes=3, channels=19, samples=1250)
    
    # 3. Đưa Tensor vào não bộ
    output = model(test_batch)
    
    print(f"Tensor đầu ra (Output): {output.shape}")
    print("✅ EEGNet đã sẵn sàng!")
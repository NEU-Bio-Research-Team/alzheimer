import torch
import torch.nn as nn

class EEGNet(nn.Module):
    """
    Cài đặt kiến trúc EEGNet bằng PyTorch.
    Dành cho phân loại AD vs FTD.
    """
    def __init__(self, n_classes=2, channels=19, samples=1250, 
                 dropout_rate=0.5, kernel_length=64, F1=8, D=2, F2=16):
        super(EEGNet, self).__init__()
        
        # ========================================================
        # BLOCK 1: TEMPORAL CONVOLUTION (Lọc Tần số)
        # ========================================================
        self.block1 = nn.Sequential(
            # Input shape: [Batch, 1, Channels, Samples]
            # Kernel (1, kernel_length) trượt theo chiều ngang (Thời gian)
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1)
        )
        
        # ========================================================
        # BLOCK 2: DEPTHWISE SPATIAL CONVOLUTION (Lọc Không gian)
        # ========================================================
        self.block2 = nn.Sequential(
            # Kernel (channels, 1) trượt theo chiều dọc (Quét qua 19 kênh não)
            # groups=F1 là chìa khóa của Depthwise: ép mỗi bộ lọc không gian 
            # chỉ học trên 1 dải tần số cụ thể (không trộn lẫn Alpha với Theta)
            nn.Conv2d(F1, F1 * D, (channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)), # Ép giảm chiều thời gian đi 4 lần
            nn.Dropout(dropout_rate)
        )
        
        # ========================================================
        # BLOCK 3: SEPARABLE CONVOLUTION (Tổng hợp)
        # ========================================================
        self.block3 = nn.Sequential(
            # Separable Conv = Depthwise + Pointwise
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False), # Pointwise
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)), # Ép giảm chiều thời gian đi 8 lần
            nn.Dropout(dropout_rate)
        )
        
        # ========================================================
        # CLASSIFIER: Đưa ra quyết định cuối cùng
        # ========================================================
        self.flatten = nn.Flatten()
        
        # Công thức tính kích thước đầu ra sau Poolings:
        # Số features = F2 * (Samples // 4 // 8)
        out_dim = F2 * (samples // 32)
        
        self.classifier = nn.Linear(out_dim, n_classes)
        
    def forward(self, x):
        """
        Dòng chảy của Tensor qua não bộ EEGNet
        """
        # x đi vào với kích thước: [Batch, 1, 19, 1250]
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.flatten(x)
        x = self.classifier(x)
        # Đầu ra: [Batch, 2] (Điểm số dự đoán cho 2 class AD và FTD)
        return x

# ==========================================
# CÁCH CHẠY THỬ (TESTING)
# ==========================================
if __name__ == '__main__':
    # Tạo một Tensor ngẫu nhiên mô phỏng 1 Batch gồm 32 epochs, 1 kênh ảo, 19 điện cực, 1250 thời điểm
    mock_input = torch.randn(32, 1, 19, 1250)
    
    # Khởi tạo cỗ máy EEGNet
    model = EEGNet(n_classes=2, channels=19, samples=1250)
    
    # Cho dữ liệu chạy qua cỗ máy
    output = model(mock_input)
    
    print(f"Kích thước Input: {mock_input.shape}")
    print(f"Kích thước Output: {output.shape} (Tương ứng với 32 mẫu, mỗi mẫu có 2 xác suất cho AD và FTD)")
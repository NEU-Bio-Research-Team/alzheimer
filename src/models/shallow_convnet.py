import torch
import torch.nn as nn

class SquareLayer(nn.Module):
    """Lớp bình phương giá trị dùng cho hàm kích hoạt Log-power"""
    def forward(self, x):
        return torch.square(x)

class LogLayer(nn.Module):
    """Lớp logarit an toàn tránh giá trị âm vô cực"""
    def forward(self, x):
        return torch.log(torch.clamp(x, min=1e-6))

class ShallowConvNet(nn.Module):
    def __init__(self, n_channels=19, n_times=2500, n_classes=2):
        super().__init__()
        self.conv_time = nn.Conv2d(1, 40, kernel_size=(1, 25), padding=(0, 12))
        self.conv_spatial = nn.Conv2d(40, 40, kernel_size=(n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(40)
        
        self.activation = nn.Sequential(
            SquareLayer(),
            nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15)),
            LogLayer()
        )
        
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(40 * 160, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv_time(x)
        x = self.conv_spatial(x)
        x = self.bn(x)
        x = self.activation(x)
        x = x.flatten(start_dim=1)
        x = self.drop(x)
        out = self.fc(x)
        return out
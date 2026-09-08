import torch
import torch.nn as nn

class EEGTCNet(nn.Module):
    """
    EEG-TCNet: Kết hợp Tích chập nông và Temporal Convolutional Network (TCN) 
    với nhân giãn nở (dilated convolutions) để nắm bắt chuỗi thời gian dài.
    """
    def __init__(self, n_channels=19, n_times=2500, n_classes=2):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(1, 32), padding=(0, 16))
        self.depthwise = nn.Conv2d(16, 32, kernel_size=(n_channels, 1), groups=16, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.elu = nn.ELU()
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 8))
        
        self.tcn1 = nn.Conv1d(32, 32, kernel_size=3, padding=2, dilation=2)
        self.tcn2 = nn.Conv1d(32, 32, kernel_size=3, padding=4, dilation=4)
        self.bn_tcn = nn.BatchNorm1d(32)
        
        self.pool2 = nn.AdaptiveAvgPool1d(1)
        self.fc = None

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
            
        x = self.conv1(x)
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.elu(x)
        x = self.pool1(x)
        
        x = x.squeeze(2)
        
        res = x
        x = self.elu(self.tcn1(x))
        x = self.elu(self.tcn2(x)) + res
        x = self.bn_tcn(x)
        
        x = self.pool2(x).squeeze(-1)
        
        if self.fc is None:
            self.fc = nn.Linear(x.size(1), 2).to(x.device)
            
        out = self.fc(x)
        return out
import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block."""
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class SpectralNetV2(nn.Module):
    """
    Spectral Stream V2 (Learnable LAB + Delta E Module).
    Takes a LAB image tensor instead of RGB or HSV.
    """
    def __init__(self, in_channels=3, feature_dim=512):
        super(SpectralNetV2, self).__init__()
        
        # 3 Conv Layers
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(256)
        
        # Squeeze-and-Excitation Block
        self.se = SEBlock(256)
        
        # Final Convolution to get attention map and features
        self.conv4 = nn.Conv2d(256, feature_dim, kernel_size=3, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(feature_dim)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

    # Delta E auxiliary loss logic
    @staticmethod
    def calculate_delta_e_loss(predicted_lab, target_lab):
        """
        Approximate Delta E (CIE76) Distance.
        L, a, b channels separated to calculate Euclidean distance.
        """
        # Delta E = sqrt((L1-L2)^2 + (a1-a2)^2 + (b1-b2)^2)
        diff = predicted_lab - target_lab
        delta_e = torch.sqrt(torch.sum(diff ** 2, dim=1) + 1e-8)
        return delta_e.mean()

    def forward(self, x, return_attention=False):
        """
        x: [B, 3, H, W] tensor in LAB color space
        """
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        x = self.se(x)
        
        x = F.relu(self.bn4(self.conv4(x)))
        attention_map = x # Store intermediate spatial map
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1) # Output Size: [B, 512]
        
        if return_attention:
            return x, attention_map
        return x

import torch
import torch.nn as nn
from torchvision import models
import timm

# -----------------------------------------------------
# CoralVisionNet Architecture
# -----------------------------------------------------

class SpatialStream(nn.Module):
    def __init__(self):
        super(SpatialStream, self).__init__()
        # ResNet50
        base = models.resnet50(pretrained=True)
        # Remove FC layer
        self.features = nn.Sequential(*list(base.children())[:-1])
        
        # Freeze early layers
        for param in list(self.features.parameters())[:6]:
            param.requires_grad = False
            
    def forward(self, x):
        x = self.features(x)
        return torch.flatten(x, 1) # Output: 2048

class ColorStream(nn.Module):
    def __init__(self):
        super(ColorStream, self).__init__()
        # MobileNetV2
        base = models.mobilenet_v2(pretrained=True)
        self.features = base.features
        
    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1) # Output: 1280

class ContextualStream(nn.Module):
    def __init__(self):
        super(ContextualStream, self).__init__()
        # ViT-Base/16
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=True)
        
    def forward(self, x):
        x = self.vit.forward_features(x)
        return x[:, 0] # CLS token: 768

class CoralVisionNet(nn.Module):
    def __init__(self, num_classes=4):
        super(CoralVisionNet, self).__init__()
        
        self.spatial = SpatialStream()
        self.color = ColorStream()
        self.context = ContextualStream()
        
        # Fusion Input Dim = 2048 + 1280 + 768 = 4096
        self.fusion_dim = 2048 + 1280 + 768
        
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, 768),
            nn.BatchNorm1d(768),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(768, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        f_spatial = self.spatial(x)
        f_color = self.color(x)
        f_context = self.context(x)
        
        # Concatenate
        fused = torch.cat((f_spatial, f_color, f_context), dim=1)
        
        logits = self.classifier(fused)
        return logits, fused # Return features for t-SNE

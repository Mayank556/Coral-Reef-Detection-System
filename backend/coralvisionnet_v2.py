import torch
import torch.nn as nn
import torchvision.models as models
import timm
from spectral_stream_v2 import SpectralNetV2

class MCDropout(nn.Module):
    """
    Monte Carlo Dropout.
    Stays active during inference if mc_dropout=True.
    """
    def __init__(self, p=0.5):
        super(MCDropout, self).__init__()
        self.p = p

    def forward(self, x):
        return nn.functional.dropout(x, p=self.p, training=True) # Always active

class CoralVisionNetV2(nn.Module):
    """
    CoralVisionNet 2.1 - Tri-Stream Architecture with Gated Fusion.
    1. Spatial Stream: ResNet50
    2. Contextual Stream: ViT-B/16 (384px)
    3. Spectral Stream: SpectralNet v2
    """
    def __init__(self, num_classes=4, mc_dropout_prob=0.3):
        super(CoralVisionNetV2, self).__init__()
        
        # 1. Spatial Stream (ResNet50)
        self.resnet = models.resnet50(pretrained=True)
        # Freeze early layers, fine-tune last 2 blocks
        for name, param in self.resnet.named_parameters():
            if "layer3" not in name and "layer4" not in name and "fc" not in name:
                param.requires_grad = False
                
        self.resnet.fc = nn.Identity() # Remove classification head, output: 2048
        self.mc_drop_spatial = MCDropout(p=mc_dropout_prob)
        self.spatial_proj = nn.Linear(2048, 512)
        
        # 2. Contextual Stream (ViT-B/16 384px)
        self.vit = timm.create_model('vit_base_patch16_384', pretrained=True, num_classes=0) # output: 768
        self.mc_drop_context = MCDropout(p=mc_dropout_prob)
        self.context_proj = nn.Linear(768, 512)
        
        # 3. Spectral Stream (SpectralNet V2)
        self.spectral_net = SpectralNetV2(in_channels=3, feature_dim=512)
        self.mc_drop_spectral = MCDropout(p=mc_dropout_prob)
        
        # Gated Fusion Parameters (alpha, beta, gamma)
        # Initialized to equal weighting, trainable.
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(1.0))
        
        # Final Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(p=mc_dropout_prob),
            nn.Linear(256, num_classes)
        )

    def freeze_vit(self):
        """Freezes ViT for Phase 1 fusion training."""
        for param in self.vit.parameters():
            param.requires_grad = False
            
    def unfreeze_vit(self):
        """Unfreezes ViT for joint fine-tuning."""
        for param in self.vit.parameters():
            param.requires_grad = True

    def freeze_all_but_fusion(self):
        """Freezes everything except alpha, beta, gamma."""
        for name, param in self.named_parameters():
            if name not in ['alpha', 'beta', 'gamma']:
                param.requires_grad = False
                
    def unfreeze_all(self):
        """Unfreezes all parameters for final joint tuning."""
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x_rgb, x_lab=None):
        """
        x_rgb: RGB image tensor [B, 3, 384, 384] for ResNet & ViT
        x_lab: LAB image tensor [B, 3, H, W] for SpectralNet
        """
        if x_lab is None:
            # If lab is not explicitly provided, we assume we just forward RGB for now
            # In a real run, dataloader provides both or we convert on the fly.
            # Convert RGB to LAB requires custom tensor operations, so data_loader should provide it.
            # We'll just pass rgb to spectral net for this dummy run, but it expects lab.
            x_lab = x_rgb
            
        # 1. Spatial
        # ResNet expects 224 ideally, but can process 384 via adaptive pooling before FC
        # However, timm/torchvision resnet50 AdaptiveAvgPool2d(1) handles any size.
        z_s = self.resnet(x_rgb)
        z_s = self.mc_drop_spatial(z_s)
        z_s = self.spatial_proj(z_s) # [B, 512]
        
        # 2. Contextual
        z_c = self.vit(x_rgb)
        z_c = self.mc_drop_context(z_c)
        z_c = self.context_proj(z_c) # [B, 512]
        
        # 3. Spectral
        z_p = self.spectral_net(x_lab)
        z_p = self.mc_drop_spectral(z_p) # [B, 512]
        
        # Gated Fusion
        # Normalize weights so they act as a convex combination
        weights = torch.softmax(torch.stack([self.alpha, self.beta, self.gamma]), dim=0)
        a, b, g = weights[0], weights[1], weights[2]
        
        fused_features = (a * z_s) + (b * z_c) + (g * z_p) # [B, 512]
        
        # Classification
        logits = self.classifier(fused_features)
        
        return logits, fused_features, (a.item(), b.item(), g.item())

import torch
import torch.nn as nn
import torchvision.models as models
import timm

class SpectralCNN(nn.Module):
    """
    Learnable Spectral Stream: 
    Replaces heuristic thresholds with a 3-layer CNN operating on HSV/LAB space.
    Includes Channel Attention (SE-Block) for feature recalibration.
    """
    def __init__(self, in_channels=3, out_dim=64):
        super(SpectralCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        # Squeeze-and-Excitation (SE) Block for Channel Attention
        self.se_fc = nn.Sequential(
            nn.Linear(128, 16),
            nn.ReLU(),
            nn.Linear(16, 128),
            nn.Sigmoid()
        )
        
        self.projector = nn.Linear(128, out_dim)

    def forward(self, x):
        # x: [B, 3, H, W] (HSV/LAB input)
        f = self.features(x)
        f = f.view(f.size(0), -1) # [B, 128]
        
        # SE Attention
        attn = self.se_fc(f)
        f = f * attn
        
        return self.projector(f)


class GatedMultimodalUnit(nn.Module):
    """
    Advanced Fusion Strategy:
    Uses learnable gating scalars (alpha, beta, gamma) to weigh streams dynamically.
    F_final = alpha * F_spatial + beta * F_context + gamma * F_spectral
    """
    def __init__(self, dim):
        super(GatedMultimodalUnit, self).__init__()
        self.alpha = nn.Parameter(torch.ones(1) * 0.5) # Spatial Gate
        self.beta = nn.Parameter(torch.ones(1) * 0.5)  # Context Gate
        self.gamma = nn.Parameter(torch.ones(1) * 0.5) # Spectral Gate
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, z_s, z_c, z_p):
        # Gated Fusion Equation
        fused = (self.alpha * z_s) + (self.beta * z_c) + (self.gamma * z_p)
        return self.layer_norm(fused)


class CoralVisionResearchNet(nn.Module):
    def __init__(self, num_classes=4, dropout_rate=0.3):
        super(CoralVisionResearchNet, self).__init__()
        
        # 1. Spatial Stream (ResNet50)
        resnet = models.resnet50(pretrained=True)
        self.spatial = nn.Sequential(*list(resnet.children())[:-1]) # Output: 2048
        self.spatial_proj = nn.Linear(2048, 512)
        
        # 2. Contextual Stream (ViT)
        self.context = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0) # Output: 768
        self.context_proj = nn.Linear(768, 512)
        
        # 3. Spectral Stream (Learnable)
        self.spectral = SpectralCNN(in_channels=3, out_dim=512)
        
        # 4. Fusion
        self.fusion_gate = GatedMultimodalUnit(dim=512)
        
        # 5. Classifier with Monte Carlo Dropout
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate), # MCD Enabled
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes)
        )

    def forward(self, x_rgb, x_hsv=None):
        """
        x_rgb: Input for Spatial/Context streams
        x_hsv: Input for Spectral stream (if None, converted from RGB)
        """
        if x_hsv is None:
            # Simple simulation of HSV conversion if not provided
            # In real pipeline, this should be done in dataloader
            x_hsv = x_rgb.clone() 

        # Stream 1: Spatial
        z_s = self.spatial(x_rgb).view(x_rgb.size(0), -1)
        z_s = self.spatial_proj(z_s)
        
        # Stream 2: Context
        z_c = self.context(x_rgb)
        z_c = self.context_proj(z_c)
        
        # Stream 3: Spectral
        z_p = self.spectral(x_hsv)
        
        # Fusion
        embedding = self.fusion_gate(z_s, z_c, z_p)
        
        # Classification
        logits = self.classifier(embedding)
        
        return logits, {
            "spatial_gate": self.fusion_gate.alpha.item(),
            "context_gate": self.fusion_gate.beta.item(),
            "spectral_gate": self.fusion_gate.gamma.item()
        }

    def mc_dropout_predict(self, x_rgb, x_hsv=None, n_samples=10):
        """
        Monte Carlo Dropout for Uncertainty Quantification.
        Runs forward pass n times with dropout enabled.
        Returns: Mean Probabilities, Epistemic Uncertainty (Variance)
        """
        self.train() # Enable Dropout
        probs_list = []
        
        with torch.no_grad():
            for _ in range(n_samples):
                logits, _ = self.forward(x_rgb, x_hsv)
                probs = torch.softmax(logits, dim=1)
                probs_list.append(probs)
        
        probs_stack = torch.stack(probs_list)
        mean_probs = probs_stack.mean(dim=0)
        uncertainty = probs_stack.var(dim=0).sum(dim=1) # Sum of variances across classes
        
        return mean_probs, uncertainty

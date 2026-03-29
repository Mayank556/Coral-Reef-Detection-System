"""
CoralVisionNet IO - Gated Fusion Module
========================================
Implements trainable gated fusion for combining three feature streams:
    F = α · F_spatial + β · F_contextual + γ · F_spectral
where α + β + γ = 1 (enforced via softmax over learnable logits).
"""

import logging
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class GatedFusion(nn.Module):
    """Learnable softmax-gated fusion of three 512-dim feature vectors.

    The module maintains three trainable scalar logits. During the forward
    pass, softmax is applied to produce non-negative weights that sum to 1,
    and the fused representation is computed as a weighted sum.

    Attributes:
        gate_logits (nn.Parameter): Raw (un-normalized) gating weights [3].
    """

    def __init__(self, feature_dim: int = 512):
        super().__init__()
        self.feature_dim = feature_dim

        # Learnable gating logits — initialized uniformly (equal weights)
        self.gate_logits = nn.Parameter(torch.zeros(3))

    def forward(self, f_spatial: torch.Tensor, f_contextual: torch.Tensor,
                f_spectral: torch.Tensor) -> torch.Tensor:
        """Fuse three feature vectors via softmax gating.

        Args:
            f_spatial:     (B, 512) from ResNet50.
            f_contextual:  (B, 512) from ViT-B/16.
            f_spectral:    (B, 512) from SpectralNet.

        Returns:
            fused: (B, 512) weighted combination.
        """
        weights = torch.softmax(self.gate_logits, dim=0)  # [3], sums to 1
        alpha, beta, gamma = weights[0], weights[1], weights[2]

        fused = alpha * f_spatial + beta * f_contextual + gamma * f_spectral
        return fused

    def get_weights(self) -> dict:
        """Return current gating weights as a dictionary (detached)."""
        with torch.no_grad():
            w = torch.softmax(self.gate_logits, dim=0).cpu().tolist()
        return {"alpha_spatial": w[0],
                "beta_contextual": w[1],
                "gamma_spectral": w[2]}

    def log_weights(self, step: int = 0):
        """Log the current gating weights at a given training step."""
        weights = self.get_weights()
        logger.info(
            f"[Step {step}] Gating weights → "
            f"α(spatial)={weights['alpha_spatial']:.4f}  "
            f"β(contextual)={weights['beta_contextual']:.4f}  "
            f"γ(spectral)={weights['gamma_spectral']:.4f}"
        )

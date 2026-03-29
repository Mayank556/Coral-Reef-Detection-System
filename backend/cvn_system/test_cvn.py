"""
CoralVisionNet IO - System Verification Script
"""

import sys
import os
os.environ["PYTHONIOENCODING"] = "utf-8"
import torch
import numpy as np

sys.path.insert(0, r"c:\Users\97798\OneDrive\Desktop\Coral\backend")

from cvn_system.model import (SpatialStream, ContextualStream,
                               SpectralNet, ClassificationHead,
                               CoralVisionNet)
from cvn_system.fusion import GatedFusion
from cvn_system.preprocessing import UnderwaterPreprocessor

BATCH = 2

def test_streams():
    print("=" * 60)
    print("TEST 1: Individual Stream Output Dimensions")
    print("=" * 60)
    rgb = torch.randn(BATCH, 3, 224, 224)
    lab = torch.randn(BATCH, 3, 224, 224)

    spatial = SpatialStream(pretrained=False)
    out_s = spatial(rgb)
    assert out_s.shape == (BATCH, 512), f"Spatial failed: {out_s.shape}"
    print(f"  [PASS] SpatialStream  -> {out_s.shape}")

    contextual = ContextualStream(pretrained=False)
    out_c = contextual(rgb)
    assert out_c.shape == (BATCH, 512), f"Contextual failed: {out_c.shape}"
    print(f"  [PASS] ContextualStream -> {out_c.shape}")

    spectral = SpectralNet()
    out_sp = spectral(lab)
    assert out_sp.shape == (BATCH, 512), f"Spectral failed: {out_sp.shape}"
    print(f"  [PASS] SpectralNet    -> {out_sp.shape}")


def test_fusion():
    print()
    print("=" * 60)
    print("TEST 2: Gated Fusion Weights")
    print("=" * 60)
    fusion = GatedFusion(feature_dim=512)
    weights = fusion.get_weights()
    total = sum(weights.values())
    assert abs(total - 1.0) < 1e-5, f"Weights don't sum to 1: {total}"
    print(f"  [PASS] Weights sum: {total:.6f}")
    print(f"         a={weights['alpha_spatial']:.4f}  "
          f"b={weights['beta_contextual']:.4f}  "
          f"g={weights['gamma_spectral']:.4f}")

    f1 = torch.randn(BATCH, 512)
    f2 = torch.randn(BATCH, 512)
    f3 = torch.randn(BATCH, 512)
    fused = fusion(f1, f2, f3)
    assert fused.shape == (BATCH, 512), f"Fusion shape: {fused.shape}"
    print(f"  [PASS] Fused output  -> {fused.shape}")


def test_full_model():
    print()
    print("=" * 60)
    print("TEST 3: Full CoralVisionNet Forward Pass")
    print("=" * 60)
    model = CoralVisionNet(num_classes=4, pretrained=False)
    rgb = torch.randn(BATCH, 3, 224, 224)
    lab = torch.randn(BATCH, 3, 224, 224)

    logits = model(rgb, lab)
    assert logits.shape == (BATCH, 4), f"Output shape: {logits.shape}"
    print(f"  [PASS] Output shape  -> {logits.shape}")

    feats = model.get_stream_features(rgb, lab)
    for k, v in feats.items():
        print(f"         {k:12s} -> {v.shape}")
        assert v.shape == (BATCH, 512), f"{k} shape mismatch"
    print(f"  [PASS] All stream features are (B, 512)")


def test_preprocessing():
    print()
    print("=" * 60)
    print("TEST 4: Preprocessing Pipeline")
    print("=" * 60)
    preprocessor = UnderwaterPreprocessor(image_size=224)
    fake_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    rgb_tensor, lab_tensor = preprocessor(fake_image)
    assert rgb_tensor.shape == (3, 224, 224), f"RGB: {rgb_tensor.shape}"
    assert lab_tensor.shape == (3, 224, 224), f"LAB: {lab_tensor.shape}"
    print(f"  [PASS] RGB tensor -> {rgb_tensor.shape}")
    print(f"  [PASS] LAB tensor -> {lab_tensor.shape}")


def test_mc_dropout():
    print()
    print("=" * 60)
    print("TEST 5: Monte Carlo Dropout")
    print("=" * 60)
    model = CoralVisionNet(num_classes=4, pretrained=False)
    model.eval()

    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()

    rgb = torch.randn(1, 3, 224, 224)
    lab = torch.randn(1, 3, 224, 224)

    outputs = []
    for i in range(10):
        with torch.no_grad():
            logits = model(rgb, lab)
            probs = torch.softmax(logits, dim=1)
            outputs.append(probs)

    stacked = torch.stack(outputs, dim=0)
    mean_probs = stacked.mean(dim=0)
    variance = stacked.var(dim=0).max(dim=1).values

    print(f"  [PASS] Mean probs shape -> {mean_probs.shape}")
    print(f"  [PASS] Variance         -> {variance.item():.6f}")
    print(f"  [INFO] Uncertain? -> {variance.item() > 0.15}")


if __name__ == "__main__":
    try:
        test_streams()
        test_fusion()
        test_full_model()
        test_preprocessing()
        test_mc_dropout()
        print()
        print("=" * 60)
        print("ALL TESTS PASSED")
        print("=" * 60)
    except Exception as e:
        print(f"\n[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

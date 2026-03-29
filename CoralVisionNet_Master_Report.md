# CoralVisionNet-IO: Tri-Stream Hybrid Deep Learning System
## Master System Report — v3.0 (March 2026)

---

## 1. Executive Summary

CoralVisionNet-IO is a production-ready, AI-powered system for automated coral reef health classification. It uses a **Tri-Stream Hybrid Architecture** with **Gated Fusion** to classify coral substrates into four categories:

| Class | Description |
|---|---|
| **Healthy** | Normal pigmentation, visible polyp activity |
| **Bleached** | Complete loss of zooxanthellae, white skeleton |
| **PartiallyBleached** | Patchy pigment loss, mixed coloration |
| **Dead** | Algal overgrowth, structural degradation |

This v3.0 refactoring fixed architectural inconsistencies (dimension mismatches, duplicate pipelines, heuristic spectral rules) and introduced Monte Carlo Dropout uncertainty estimation, mixed-precision training support, and unified Explainable AI.

---

## 2. System Architecture

```
                    ┌─────────────────────────────────────────────────────┐
                    │              Underwater Image Input                 │
                    └──────────────────────┬──────────────────────────────┘
                                           │
                    ┌──────────────────────┴──────────────────────────────┐
                    │       UnderwaterPreprocessor (preprocessing.py)      │
                    │  1. Gray-world color correction                     │
                    │  2. CLAHE contrast enhancement (LAB L-channel)      │
                    │  3. Resize to 224×224                               │
                    │  4a. RGB → ImageNet normalization                   │
                    │  4b. BGR → LAB → [0,1] normalization               │
                    └───────┬─────────────────────────┬──────────────────┘
                            │ RGB tensor              │ LAB tensor
                ┌───────────┴──────────┐              │
                │                      │              │
      ┌─────────▼──────────┐ ┌────────▼────────┐ ┌──▼──────────────┐
      │  Spatial Stream    │ │ Contextual      │ │ Spectral Stream │
      │  (ResNet50)        │ │ Stream          │ │ (SpectralNet)   │
      │                    │ │ (ViT-B/16)      │ │                 │
      │  2048 → Linear    │ │ 768 → Linear    │ │ 4-block CNN     │
      │  → 512-dim        │ │ → 512-dim       │ │ → 256 → 512-dim │
      └────────┬───────────┘ └────────┬────────┘ └────────┬────────┘
               │                      │                    │
               └──────────┬───────────┴────────────────────┘
                          │
              ┌───────────▼───────────────────┐
              │      Gated Fusion (fusion.py)  │
              │  F = α·Fs + β·Fc + γ·Fsp      │
              │  softmax(logits) → α+β+γ = 1  │
              └───────────┬───────────────────┘
                          │ 512-dim fused vector
              ┌───────────▼───────────────────┐
              │  Classification Head (MLP)     │
              │  512 → BN → ReLU → Drop(0.3)  │
              │  256 → BN → ReLU → Drop(0.3)  │
              │  128 → 4 classes (logits)      │
              └───────────────────────────────┘
```

---

## 3. Module Descriptions

### 3.1 Preprocessing Pipeline (`preprocessing.py`)

A **single, deterministic pipeline** applied identically during training and inference:

| Step | Method | Details |
|---|---|---|
| Color Correction | Gray-world white balance | Scales each BGR channel to match the global mean, removing underwater color cast |
| Contrast Enhancement | CLAHE on L-channel | `clipLimit=3.0`, `tileGrid=(8,8)` applied in LAB space |
| Normalization (RGB) | ImageNet stats | `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` |
| Normalization (LAB) | Min-max [0,1] | Raw LAB values divided by 255 |

**Training augmentation** (applied separately after preprocessing):
- Random horizontal flip (p=0.5), vertical flip (p=0.3)
- Random rotation (±15°)
- Color jitter (brightness=0.2, contrast=0.2)

### 3.2 Spatial Stream — ResNet50

- **Backbone:** `torchvision.models.resnet50` (ImageNet pretrained, fine-tuned)
- **Modification:** Original FC head removed; replaced with `Linear(2048, 512) → ReLU`
- **Input:** RGB tensor `(B, 3, 224, 224)`
- **Output:** `(B, 512)` feature vector

### 3.3 Contextual Stream — ViT-B/16

- **Backbone:** `torchvision.models.vit_b_16` (ImageNet pretrained, fine-tuned)
- **Modification:** Default 1000-class head replaced with `Identity → Linear(768, 512) → ReLU`
- **Input:** RGB tensor `(B, 3, 224, 224)`
- **Output:** `(B, 512)` CLS-token-projected feature vector

### 3.4 Spectral Stream — SpectralNet (LAB CNN)

> **Key change from v2.1:** Replaced heuristic HSV rules with a learned CNN on LAB color space.

| Block | Layers | Output |
|---|---|---|
| Block 1 | Conv2d(3→32) + BN + ReLU + MaxPool | (B, 32, 112, 112) |
| Block 2 | Conv2d(32→64) + BN + ReLU + MaxPool | (B, 64, 56, 56) |
| Block 3 | Conv2d(64→128) + BN + ReLU + MaxPool | (B, 128, 28, 28) |
| Block 4 | Conv2d(128→256) + BN + ReLU + AdaptiveAvgPool | (B, 256, 1, 1) |
| Projection | Flatten + Linear(256→512) + ReLU | (B, 512) |

### 3.5 Gated Fusion (`fusion.py`)

Trainable softmax-gated fusion combining three 512-dim feature vectors:

$$F_{fused} = \alpha \cdot F_{spatial} + \beta \cdot F_{contextual} + \gamma \cdot F_{spectral}$$

- **Constraint:** $\alpha + \beta + \gamma = 1$ enforced via `softmax` over 3 learnable logits
- **Initialization:** Uniform (each weight = 0.3333)
- **Logging:** `log_weights(step)` outputs current α, β, γ at each training step

### 3.6 Classification Head

```
Linear(512, 256) → BatchNorm1d → ReLU → Dropout(0.3)
Linear(256, 128) → BatchNorm1d → ReLU → Dropout(0.3)
Linear(128, 4)   → [raw logits]
```

---

## 4. Uncertainty Estimation (`inference.py`)

**Monte Carlo Dropout** with 10 stochastic forward passes during inference:

1. Set model to `eval()` mode (BN stays frozen)
2. Re-enable Dropout layers to `train()` mode
3. Run 10 forward passes on the same input
4. Compute:
   - **Mean probability** across passes → final prediction
   - **Max variance** across class probabilities → uncertainty score

| Condition | Label |
|---|---|
| `variance ≤ 0.15` | Standard prediction |
| `variance > 0.15` | **"Uncertain Prediction"** appended to class name |

---

## 5. Explainable AI (`explainability.py`)

Three complementary XAI methods merged into a **single unified heatmap overlay**:

| Method | Stream | What It Shows |
|---|---|---|
| **Grad-CAM++** | Spatial (ResNet50) | CNN attention on texture/structure features |
| **Attention Rollout** | Contextual (ViT-B/16) | Global patch-to-CLS attention flow |
| **Spectral Activation Map** | Spectral (SpectralNet) | Color anomaly activation regions |

**Unified heatmap formula:**

$$H_{unified} = w_s \cdot H_{spatial} + w_c \cdot H_{contextual} + w_{sp} \cdot H_{spectral}$$

Default blending weights: `(0.4, 0.35, 0.25)` — adjustable per analysis. Maps are resized to 224×224, normalized to [0,1], colorized with JET colormap, and alpha-blended (60% image / 40% heatmap) onto the original.

---

## 6. Performance Optimizations

| Technique | Implementation |
|---|---|
| **Mixed Precision Training** | `torch.cuda.amp.GradScaler` + `autocast` context manager |
| **Early Stopping** | Monitor validation loss; stop after N epochs without improvement |
| **Dropout Regularization** | `p=0.3` in every MLP layer |
| **Batch Normalization** | After every linear layer in the classification head |
| **Data Augmentation** | Flips, rotations, color jitter (applied post-preprocessing) |

---

## 7. Error Fixes Applied (v2.1 → v3.0)

| Issue | Fix |
|---|---|
| Feature dimension mismatch | All streams standardized to 512-dim with projection layers |
| Heuristic HSV spectral rules | Replaced with CNN-based SpectralNet on LAB color space |
| Duplicate preprocessing pipelines | Single `UnderwaterPreprocessor` class for training + inference |
| Inconsistent inference pipeline | Unified `CoralInferencePipeline` with consistent preprocessing |
| No uncertainty quantification | MC-Dropout with 10 passes + variance threshold at 0.15 |
| Fragmented XAI | Unified overlay combining Grad-CAM++, Attention Rollout, spectral maps |

---

## 8. File Structure

```
backend/cvn_system/
├── __init__.py          # Package exports
├── preprocessing.py     # Underwater image preprocessing pipeline
├── fusion.py            # Trainable gated fusion module
├── model.py             # Tri-stream architecture + classification head
├── inference.py          # MC-Dropout inference pipeline
├── explainability.py     # Unified XAI (Grad-CAM++, Attention Rollout, Spectral Maps)
└── test_cvn.py           # Verification test suite
```

---

## 9. Verification Results

All system tests passed on dummy tensor inputs:

```
TEST 1: Stream Dimensions     → Spatial [2,512], Contextual [2,512], Spectral [2,512]
TEST 2: Gated Fusion Weights  → α=0.3333, β=0.3333, γ=0.3333 (sum=1.000000)
TEST 3: Full Forward Pass     → Output shape [2, 4] (correct for 4-class)
TEST 4: Preprocessing         → RGB [3,224,224], LAB [3,224,224]
TEST 5: Monte Carlo Dropout   → Variance=0.038781, Uncertain=False
```

---

## 10. Usage Examples

### Inference
```python
from cvn_system.inference import CoralInferencePipeline

pipeline = CoralInferencePipeline(
    weights_path="path/to/trained_model.pth",
    device="cuda"
)

result = pipeline.predict("coral_image.jpg")
# {
#     "class": "Healthy",
#     "class_index": 0,
#     "confidence": 0.9234,
#     "probabilities": {"Healthy": 0.9234, "Bleached": 0.0312, ...},
#     "variance": 0.0087,
#     "uncertain": False
# }
```

### Explainability
```python
from cvn_system.explainability import UnifiedXAI

xai = UnifiedXAI(model)
overlay, maps = xai.explain(rgb_tensor, lab_tensor, class_idx=0,
                            original_image=bgr_image)
# overlay → BGR image with heatmap overlay
# maps → dict of individual attention maps
```

---

*Report generated from CoralVisionNet-IO v3.0 system evaluation — March 2026*

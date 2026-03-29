"""
CoralVisionNet-IO — Feature Extraction + Fast Training
========================================================
Strategy for CPU training:
  Phase 1: Extract 512-dim features from frozen ResNet50, ViT, SpectralNet
            for all images ONCE and cache to disk.
  Phase 2: Train only the GatedFusion + ClassificationHead on cached features.
            This is extremely fast — essentially training a small MLP.

Usage:
    python train_fast.py                    # runs both phases
    python train_fast.py --skip_extraction  # skip phase 1 if features exist
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
from cvn_system.model import (SpatialStream, ContextualStream, SpectralNet,
                               CoralVisionNet)
from cvn_system.fusion import GatedFusion
from cvn_system.preprocessing import UnderwaterPreprocessor

DATASET_ROOT = os.path.join(os.path.dirname(__file__), "Merged_Coral_Dataset")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "feature_cache")
SAVE_DIR = os.path.join(os.path.dirname(__file__), "trained_models")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


# ===================================================================
# Phase 1: Feature Extraction
# ===================================================================

def extract_features_for_split(split: str, spatial: SpatialStream,
                                contextual: ContextualStream,
                                spectral: SpectralNet,
                                preprocessor: UnderwaterPreprocessor,
                                device: torch.device):
    """Extract features for all images in a dataset split."""
    root = Path(DATASET_ROOT) / split
    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    class_to_idx = {d.name: i for i, d in enumerate(class_dirs)}

    all_spatial = []
    all_contextual = []
    all_spectral = []
    all_labels = []
    total = 0
    errors = 0

    for class_dir in class_dirs:
        label = class_to_idx[class_dir.name]
        images = [p for p in class_dir.iterdir()
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]

        for i, img_path in enumerate(images):
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    errors += 1
                    continue

                rgb_tensor, lab_tensor = preprocessor(img)
                rgb_tensor = rgb_tensor.unsqueeze(0).to(device)
                lab_tensor = lab_tensor.unsqueeze(0).to(device)

                with torch.no_grad():
                    f_s = spatial(rgb_tensor).cpu()
                    f_c = contextual(rgb_tensor).cpu()
                    f_sp = spectral(lab_tensor).cpu()

                all_spatial.append(f_s)
                all_contextual.append(f_c)
                all_spectral.append(f_sp)
                all_labels.append(label)
                total += 1

            except Exception as e:
                errors += 1
                continue

            if (total) % 200 == 0:
                logger.info(f"  [{split}] Extracted {total} images...")

    logger.info(f"  [{split}] Done: {total} images ({errors} errors)")

    return {
        "spatial": torch.cat(all_spatial, dim=0),
        "contextual": torch.cat(all_contextual, dim=0),
        "spectral": torch.cat(all_spectral, dim=0),
        "labels": torch.tensor(all_labels, dtype=torch.long),
        "class_to_idx": class_to_idx,
    }


def run_extraction(device):
    """Extract features from all splits and save to disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)

    logger.info("Loading pretrained backbones for feature extraction...")
    spatial = SpatialStream(pretrained=True).to(device).eval()
    contextual = ContextualStream(pretrained=True).to(device).eval()
    spectral = SpectralNet().to(device).eval()
    preprocessor = UnderwaterPreprocessor(image_size=224)

    for split in ["train", "val", "test"]:
        logger.info(f"Extracting features for [{split}]...")
        t0 = time.time()
        data = extract_features_for_split(
            split, spatial, contextual, spectral, preprocessor, device)
        elapsed = time.time() - t0
        logger.info(f"  [{split}] took {elapsed:.0f}s")

        cache_path = os.path.join(CACHE_DIR, f"{split}_features.pt")
        torch.save(data, cache_path)
        logger.info(f"  Saved to {cache_path}")

    # Free memory
    del spatial, contextual, spectral
    torch.cuda.empty_cache() if device.type == "cuda" else None


# ===================================================================
# Phase 2: Fast MLP Training on cached features
# ===================================================================

class FusionClassifier(nn.Module):
    """Lightweight model: GatedFusion + ClassificationHead.
    Trains on pre-extracted 512-dim features.
    """
    def __init__(self, num_classes=4, dropout=0.3):
        super().__init__()
        self.fusion = GatedFusion(feature_dim=512)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),

            nn.Linear(128, num_classes),
        )

    def forward(self, f_spatial, f_contextual, f_spectral):
        fused = self.fusion(f_spatial, f_contextual, f_spectral)
        return self.classifier(fused)


def load_cached_features(split: str):
    """Load pre-extracted features from disk."""
    path = os.path.join(CACHE_DIR, f"{split}_features.pt")
    return torch.load(path, map_location="cpu", weights_only=False)


class FeatureDataset(Dataset):
    def __init__(self, data_dict):
        self.spatial = data_dict["spatial"]
        self.contextual = data_dict["contextual"]
        self.spectral = data_dict["spectral"]
        self.labels = data_dict["labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (self.spatial[idx], self.contextual[idx],
                self.spectral[idx], self.labels[idx])


def get_class_weights(labels):
    counts = np.bincount(labels.numpy(), minlength=4).astype(float)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * len(weights)
    return torch.FloatTensor(weights)


def train_classifier(device, epochs=30, batch_size=128, lr=1e-3, patience=7):
    """Train fusion + classifier on cached features."""
    logger.info("Loading cached features...")
    train_data = load_cached_features("train")
    val_data = load_cached_features("val")
    test_data = load_cached_features("test")

    class_to_idx = train_data["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(class_to_idx))]

    logger.info(f"  Train: {len(train_data['labels'])} samples")
    logger.info(f"  Val:   {len(val_data['labels'])} samples")
    logger.info(f"  Test:  {len(test_data['labels'])} samples")
    logger.info(f"  Classes: {class_to_idx}")

    train_loader = DataLoader(FeatureDataset(train_data),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(FeatureDataset(val_data),
                            batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(FeatureDataset(test_data),
                             batch_size=batch_size, shuffle=False)

    # Class weights
    cw = get_class_weights(train_data["labels"]).to(device)
    logger.info(f"  Class weights: {cw.cpu().numpy()}")

    # Model
    model = FusionClassifier(num_classes=4, dropout=0.3).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Trainable params: {trainable:,}")

    criterion = nn.CrossEntropyLoss(weight=cw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = 0.0
    best_state = None
    no_improve = 0

    logger.info("=" * 60)
    logger.info(f"Training FusionClassifier for {epochs} epochs")
    logger.info("=" * 60)

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for f_s, f_c, f_sp, labels in train_loader:
            f_s, f_c, f_sp, labels = (f_s.to(device), f_c.to(device),
                                       f_sp.to(device), labels.to(device))
            optimizer.zero_grad()
            logits = model(f_s, f_c, f_sp)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += logits.argmax(1).eq(labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_acc = 100.0 * correct / total

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss_sum = 0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for f_s, f_c, f_sp, labels in val_loader:
                f_s, f_c, f_sp, labels = (f_s.to(device), f_c.to(device),
                                           f_sp.to(device), labels.to(device))
                logits = model(f_s, f_c, f_sp)
                loss = criterion(logits, labels)
                val_loss_sum += loss.item() * labels.size(0)
                preds = logits.argmax(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss = val_loss_sum / val_total
        val_acc = 100.0 * val_correct / val_total
        val_f1 = f1_score(val_labels, val_preds, average="weighted")

        scheduler.step()
        gw = model.fusion.get_weights()

        logger.info(
            f"Epoch {epoch:2d}/{epochs} | "
            f"Train Loss:{train_loss:.4f} Acc:{train_acc:.1f}% | "
            f"Val Loss:{val_loss:.4f} Acc:{val_acc:.1f}% F1:{val_f1:.4f} | "
            f"a={gw['alpha_spatial']:.3f} b={gw['beta_contextual']:.3f} "
            f"g={gw['gamma_spectral']:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
            logger.info(f"  >> New best! val_acc={val_acc:.2f}%")
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"  Early stopping at epoch {epoch}")
                break

    # Load best and evaluate on test set
    model.load_state_dict(best_state)
    model.eval()

    test_preds = []
    test_labels = []
    with torch.no_grad():
        for f_s, f_c, f_sp, labels in test_loader:
            f_s, f_c, f_sp, labels = (f_s.to(device), f_c.to(device),
                                       f_sp.to(device), labels.to(device))
            logits = model(f_s, f_c, f_sp)
            test_preds.extend(logits.argmax(1).cpu().numpy())
            test_labels.extend(labels.cpu().numpy())

    test_acc = 100.0 * np.mean(np.array(test_preds) == np.array(test_labels))
    test_f1 = f1_score(test_labels, test_preds, average="weighted")

    logger.info("=" * 60)
    logger.info("FINAL TEST SET RESULTS")
    logger.info("=" * 60)
    logger.info(f"  Accuracy: {test_acc:.2f}%")
    logger.info(f"  F1-Score: {test_f1:.4f}")

    report = classification_report(test_labels, test_preds,
                                   target_names=class_names, digits=4)
    logger.info(f"\n{report}")

    cm = confusion_matrix(test_labels, test_preds)
    logger.info(f"Confusion Matrix:\n{cm}")

    gw = model.fusion.get_weights()
    logger.info(f"\nLearned Gating Weights:")
    logger.info(f"  alpha (Spatial)    : {gw['alpha_spatial']:.4f}")
    logger.info(f"  beta  (Contextual) : {gw['beta_contextual']:.4f}")
    logger.info(f"  gamma (Spectral)   : {gw['gamma_spectral']:.4f}")

    # Save model and results
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Save the fusion+classifier weights
    fusion_path = os.path.join(SAVE_DIR, "fusion_classifier_best.pth")
    torch.save(best_state, fusion_path)
    logger.info(f"\nFusion+Classifier saved to {fusion_path}")

    # Also assemble and save the full CoralVisionNet
    full_model = CoralVisionNet(num_classes=4, pretrained=True, dropout=0.3)
    # Copy fusion weights
    full_model.fusion.load_state_dict(model.fusion.state_dict())
    # Copy classifier weights
    full_model.classifier.head.load_state_dict(
        {k.replace("classifier.", ""): v
         for k, v in model.classifier.state_dict().items()})
    full_path = os.path.join(SAVE_DIR, "coralvisionnet_best.pth")
    torch.save(full_model.state_dict(), full_path)
    logger.info(f"Full CoralVisionNet saved to {full_path}")

    # Save results JSON
    results = {
        "test_accuracy": round(test_acc, 2),
        "test_f1": round(test_f1, 4),
        "best_val_acc": round(best_val_acc, 2),
        "gating_weights": gw,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    results_path = os.path.join(SAVE_DIR, "training_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    return results


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Fast CoralVisionNet training via feature caching")
    parser.add_argument("--skip_extraction", action="store_true",
                        help="Skip feature extraction if cache exists")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Phase 1: Feature extraction
    cache_exists = all(
        os.path.exists(os.path.join(CACHE_DIR, f"{s}_features.pt"))
        for s in ["train", "val", "test"]
    )

    if args.skip_extraction and cache_exists:
        logger.info("Skipping feature extraction (cache exists)")
    else:
        logger.info("=" * 60)
        logger.info("PHASE 1: Feature Extraction")
        logger.info("=" * 60)
        run_extraction(device)

    # Phase 2: Train fusion + classifier
    logger.info("=" * 60)
    logger.info("PHASE 2: Training Fusion + Classifier")
    logger.info("=" * 60)
    train_classifier(device, epochs=args.epochs, batch_size=args.batch_size,
                     lr=args.lr, patience=args.patience)


if __name__ == "__main__":
    main()

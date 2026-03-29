"""
CoralVisionNet-IO v3.0 — Training Script
==========================================
Trains the tri-stream model on Merged_Coral_Dataset with:
  - Class-weighted CrossEntropy (handles imbalanced classes)
  - Mixed-precision training (AMP)
  - Early stopping
  - Learning rate scheduling (CosineAnnealing)
  - Gating weight logging
  - Full evaluation with accuracy, F1, classification report

Usage:
    python train.py
    python train.py --epochs 30 --batch_size 8 --device cuda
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
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score)

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
from cvn_system.model import CoralVisionNet
from cvn_system.preprocessing import UnderwaterPreprocessor, get_training_augmentation

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_ROOT = os.path.join(os.path.dirname(__file__), "Merged_Coral_Dataset")
CLASS_NAMES = ["Bleached", "Dead", "Healthy", "PartiallyBleached"]  # alphabetical
SAVE_DIR = os.path.join(os.path.dirname(__file__), "trained_models")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CoralDataset(Dataset):
    """PyTorch Dataset for coral reef images with dual RGB+LAB output."""

    def __init__(self, root_dir: str, split: str = "train",
                 image_size: int = 224, augment: bool = False):
        self.root = Path(root_dir) / split
        self.preprocessor = UnderwaterPreprocessor(image_size=image_size)
        self.augment = augment
        self.aug_transform = get_training_augmentation() if augment else None

        # Collect all image paths and labels
        self.samples = []
        self.class_to_idx = {}

        class_dirs = sorted([d for d in self.root.iterdir() if d.is_dir()])
        for idx, class_dir in enumerate(class_dirs):
            class_name = class_dir.name
            self.class_to_idx[class_name] = idx
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif"):
                    self.samples.append((str(img_path), idx))

        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        logger.info(f"  [{split}] Loaded {len(self.samples)} images | "
                     f"Classes: {self.class_to_idx}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, label = self.samples[index]

        # Read image
        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            # Fallback: return a black image
            image_bgr = np.zeros((224, 224, 3), dtype=np.uint8)

        # Preprocess (color correction + CLAHE + normalize)
        rgb_tensor, lab_tensor = self.preprocessor(image_bgr)

        # Apply augmentation to RGB tensor (training only)
        if self.augment and self.aug_transform is not None:
            rgb_tensor = self.aug_transform(rgb_tensor)

        return rgb_tensor, lab_tensor, label

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights for balanced loss."""
        counts = np.zeros(len(self.class_to_idx))
        for _, label in self.samples:
            counts[label] += 1
        weights = 1.0 / (counts + 1e-6)
        weights = weights / weights.sum() * len(self.class_to_idx)
        return torch.FloatTensor(weights)


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


# ---------------------------------------------------------------------------
# Training Functions
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (rgb, lab, labels) in enumerate(loader):
        rgb = rgb.to(device)
        lab = lab.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Mixed precision forward
        with autocast(device_type=device.type if device.type in ('cuda','cpu') else 'cpu', enabled=(device.type == "cuda")):
            logits = model(rgb, lab)
            loss = criterion(logits, labels)

        # Backward
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * rgb.size(0)
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if (batch_idx + 1) % 50 == 0:
            logger.info(
                f"  Epoch {epoch} | Batch {batch_idx+1}/{len(loader)} | "
                f"Loss: {loss.item():.4f} | "
                f"Acc: {100.*correct/total:.1f}%"
            )

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for rgb, lab, labels in loader:
        rgb = rgb.to(device)
        lab = lab.to(device)
        labels = labels.to(device)

        with autocast(device_type=device.type if device.type in ('cuda','cpu') else 'cpu', enabled=(device.type == "cuda")):
            logits = model(rgb, lab)
            loss = criterion(logits, labels)

        running_loss += loss.item() * rgb.size(0)
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return epoch_loss, epoch_acc, f1, all_preds, all_labels


# ---------------------------------------------------------------------------
# Full Evaluation
# ---------------------------------------------------------------------------

def full_evaluation(model, test_loader, device, class_names):
    """Run complete evaluation on test set with classification report."""
    logger.info("=" * 60)
    logger.info("FINAL EVALUATION ON TEST SET")
    logger.info("=" * 60)

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, test_f1, preds, labels = validate(
        model, test_loader, criterion, device)

    logger.info(f"  Test Accuracy : {test_acc:.2f}%")
    logger.info(f"  Test F1-Score : {test_f1:.4f}")
    logger.info(f"  Test Loss     : {test_loss:.4f}")

    # Classification report
    report = classification_report(labels, preds,
                                   target_names=class_names,
                                   digits=4)
    logger.info(f"\nClassification Report:\n{report}")

    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    logger.info(f"Confusion Matrix:\n{cm}")

    # Gating weights
    gw = model.fusion.get_weights()
    logger.info(f"\nLearned Gating Weights:")
    logger.info(f"  alpha (Spatial)    : {gw['alpha_spatial']:.4f}")
    logger.info(f"  beta  (Contextual) : {gw['beta_contextual']:.4f}")
    logger.info(f"  gamma (Spectral)   : {gw['gamma_spectral']:.4f}")

    return {
        "accuracy": round(test_acc, 2),
        "f1_score": round(test_f1, 4),
        "loss": round(test_loss, 4),
        "gating_weights": gw,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train CoralVisionNet-IO v3.0")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--patience", type=int, default=7,
                        help="Early stopping patience")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=224)
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # Datasets
    logger.info("Loading datasets...")
    train_dataset = CoralDataset(DATASET_ROOT, "train",
                                 image_size=args.image_size, augment=True)
    val_dataset = CoralDataset(DATASET_ROOT, "val",
                               image_size=args.image_size, augment=False)
    test_dataset = CoralDataset(DATASET_ROOT, "test",
                                image_size=args.image_size, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers,
                             pin_memory=(device.type == "cuda"))

    # Class weights for imbalanced dataset
    class_weights = train_dataset.get_class_weights().to(device)
    logger.info(f"Class weights: {class_weights.cpu().numpy()}")

    # Model
    logger.info("Building CoralVisionNet...")
    model = CoralVisionNet(num_classes=4, pretrained=True, dropout=0.3)

    # Freeze heavy pretrained backbones for faster CPU training
    # Only train: projection heads, SpectralNet, fusion, classifier
    logger.info("Freezing ResNet50 and ViT-B/16 backbones...")
    for param in model.spatial_stream.backbone.parameters():
        param.requires_grad = False
    for param in model.contextual_stream.backbone.parameters():
        param.requires_grad = False

    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Total params     : {total_params:,}")
    logger.info(f"  Trainable params : {trainable_params:,} (backbones frozen)")

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params_list, lr=args.lr,
                                  weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(device.type if device.type in ('cuda','cpu') else 'cpu', enabled=(device.type == "cuda"))

    early_stopping = EarlyStopping(patience=args.patience)

    # Training loop
    os.makedirs(SAVE_DIR, exist_ok=True)
    best_val_acc = 0.0
    best_model_path = os.path.join(SAVE_DIR, "coralvisionnet_best.pth")
    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "val_f1": []}

    logger.info("=" * 60)
    logger.info(f"Starting training for {args.epochs} epochs")
    logger.info(f"  Batch size: {args.batch_size} | LR: {args.lr}")
    logger.info(f"  Early stopping patience: {args.patience}")
    logger.info("=" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch)

        # Validate
        val_loss, val_acc, val_f1, _, _ = validate(
            model, val_loader, criterion, device)

        scheduler.step()
        elapsed = time.time() - t0

        # Log
        logger.info(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.0f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% F1: {val_f1:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )

        # Log gating weights
        model.fusion.log_weights(step=epoch)

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"  >> Saved best model (val_acc={val_acc:.2f}%)")

        # History
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        # Early stopping
        early_stopping(val_loss)
        if early_stopping.should_stop:
            logger.info(f"  Early stopping triggered at epoch {epoch}")
            break

    # Load best model and evaluate on test set
    logger.info(f"\nLoading best model from {best_model_path}")
    model.load_state_dict(torch.load(best_model_path, map_location=device))

    class_names = [train_dataset.idx_to_class[i]
                   for i in range(len(train_dataset.class_to_idx))]
    results = full_evaluation(model, test_loader, device, class_names)

    # Save results
    results_path = os.path.join(SAVE_DIR, "training_results.json")
    serializable_results = {
        "accuracy": results["accuracy"],
        "f1_score": results["f1_score"],
        "loss": results["loss"],
        "gating_weights": results["gating_weights"],
        "confusion_matrix": results["confusion_matrix"],
        "epochs_trained": len(history["train_loss"]),
        "best_val_acc": round(best_val_acc, 2),
        "history": history,
    }
    with open(results_path, "w") as f:
        json.dump(serializable_results, f, indent=2)
    logger.info(f"\nResults saved to {results_path}")
    logger.info(f"Best model saved to {best_model_path}")


if __name__ == "__main__":
    main()

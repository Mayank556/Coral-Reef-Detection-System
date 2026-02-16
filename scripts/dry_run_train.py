import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import timm
import random
import numpy as np
from PIL import Image

# --- Config ---
DATA_DIR = r"c:/Users/97798/OneDrive/Desktop/Coral/Merged_Coral_Dataset"
CLASSES = ['Healthy', 'Bleached', 'PartiallyBleached', 'Dead']
idx_to_class = {i: c for i, c in enumerate(CLASSES)}
IMG_SIZE = 224
BATCH_SIZE = 4 # Small batch for CPU dry run

# --- Model Arch ---
import sys
import os

# Add backend to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))

from coral_model import CoralVisionNet

def dry_run():
    print("Starting CoralVisionNet Dry Run (CPU)...")
    
    # 1. Init Model
    device = torch.device("cpu") # Force CPU for check
    try:
        model = CoralVisionNet(num_classes=4).to(device)
        print("Model Initialized Successfully.")
    except Exception as e:
        print(f"Model Init Failed: {e}")
        return

    # 2. Dummy Data
    print("Testing Forward Pass...")
    dummy_input = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE).to(device)
    try:
        outputs, _ = model(dummy_input)
        print(f"Forward Pass Successful. Output Shape: {outputs.shape}")
    except Exception as e:
        print(f"Forward Pass Failed: {e}")
        return

    # 3. Dummy Training Step
    print("Testing Training Step...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    labels = torch.randint(0, 4, (BATCH_SIZE,)).to(device)
    
    try:
        model.train()
        optimizer.zero_grad()
        outputs, _ = model(dummy_input)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        print(f"Training Step Successful. Loss: {loss.item()}")
    except Exception as e:
        print(f"Training Step Failed: {e}")
        return
        
    print("DRY RUN PASSED!")

if __name__ == "__main__":
    dry_run()

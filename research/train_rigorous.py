import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Fix path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))
from neural_architecture import CoralVisionResearchNet
from research.data_loader import get_kfold_loaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, hsv_images, labels in loader:
        images, hsv_images, labels = images.to(DEVICE), hsv_images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        
        # Forward pass (Multi-modal)
        outputs, gates = model(images, hsv_images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    return running_loss / len(loader), correct / total

def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, hsv_images, labels in loader:
            images, hsv_images, labels = images.to(DEVICE), hsv_images.to(DEVICE), labels.to(DEVICE)
            
            outputs, _ = model(images, hsv_images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return running_loss / len(loader), all_preds, all_labels

def run_experiment(data_dir, output_dir="outputs/research"):
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Starting K-Fold Cross Validation Research Experiment... Device: {DEVICE}")
    
    k_folds = get_kfold_loaders(data_dir, n_splits=3, batch_size=16) # 3 Folds for speed in demo
    
    fold_results = []
    
    for fold, (train_loader, val_loader) in enumerate(k_folds):
        print(f"\n=== Fold {fold+1} ===")
        
        # Init new model
        model = CoralVisionResearchNet(num_classes=4).to(DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss() # Can add class weights here
        
        # Train Loop (Simulated Short Epochs for Demo)
        for epoch in range(3): 
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
            print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f} Acc={train_acc:.4f}")
            
        # Validation
        val_loss, preds, labels = validate(model, val_loader, criterion)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro')
        
        print(f"Fold {fold+1} Result: Val Loss={val_loss:.4f} Acc={acc:.4f} F1={f1:.4f}")
        
        # Save metrics
        fold_results.append({
            "fold": fold+1,
            "accuracy": acc,
            "f1_score": f1,
            "confusion_matrix": confusion_matrix(labels, preds).tolist()
        })
        
        # Save Model Checkpoint
        torch.save(model.state_dict(), os.path.join(output_dir, f"model_fold{fold+1}.pt"))

    # Final Aggregation
    avg_acc = np.mean([r['accuracy'] for r in fold_results])
    std_acc = np.std([r['accuracy'] for r in fold_results])
    print(f"\n=== Experiment Complete ===")
    print(f"Average Accuracy: {avg_acc:.4f} (+/- {std_acc:.4f})")
    
    # Generate Research Report Snippet
    with open(os.path.join(output_dir, "experiment_summary.txt"), "w") as f:
        f.write(f"Research Experiment Results\n")
        f.write(f"Model: CoralVisionResearchNet (3-Stream Hybrid)\n")
        f.write(f"Validation: 3-Fold Stratified CV\n")
        f.write(f"Avg Accuracy: {avg_acc:.4f}\n")
        f.write(f"Std Dev: {std_acc:.4f}\n")

if __name__ == "__main__":
    # Point to your merged dataset
    DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Merged_Coral_Dataset'))
    if os.path.exists(DATA_DIR):
        run_experiment(DATA_DIR)
    else:
        print(f"Dataset not found at {DATA_DIR}")

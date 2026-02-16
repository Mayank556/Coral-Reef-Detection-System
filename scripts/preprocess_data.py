import os
import shutil
import cv2
import glob
import random
import logging
import hashlib
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

# --- Configuration & Logistics ---
SEED = 42
MIN_CROP_SIZE = 32
SPLIT_RATIOS = {'train': 0.7, 'val': 0.2, 'test': 0.1}
EXPECTED_CLASSES = ["Healthy", "Bleached", "PartiallyBleached", "Dead"]

# Logging Setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("preprocessing.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    logger.info(f"Random seed set to {seed}")

def get_file_hash(filepath):
    """Calculates MD5 hash of a file for deduplication."""
    hash_md5 = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception as e:
        logger.error(f"Error hashing {filepath}: {e}")
        return None

def validate_image(filepath):
    """Validates image integrity using PIL."""
    try:
        with Image.open(filepath) as img:
            img.verify()  # Verify integrity
        return True
    except Exception as e:
        logger.warning(f"Corrupted image skipped: {filepath} - {e}")
        return False

# --- Dataset Processing Functions ---

def process_classification_dataset(src_path, temp_output_dir, mapping):
    logger.info(f"Processing Classification Dataset: {src_path}")
    if not os.path.exists(src_path):
        logger.error(f"Dataset path not found: {src_path}")
        return

    # Handle various folder structures (e.g., train/valid/test or flat)
    # The user spec says "Coral Reef Bleach Detection.v2i.folder" contains train/valid/test
    files_processed = 0
    
    for root, _, files in os.walk(src_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                # Check parent folder for class name
                parent_folder = os.path.basename(root)
                target_class = mapping.get(parent_folder)
                
                # Careful mapping logic
                if not target_class:
                    # Recursive check if immediate parent isn't the class
                    # For v2i.folder, structure is train/Bleached/img.jpg
                    continue

                if not validate_image(os.path.join(root, file)):
                    continue

                dest_dir = os.path.join(temp_output_dir, target_class)
                os.makedirs(dest_dir, exist_ok=True)
                
                # Unique filename
                src_file_path = os.path.join(root, file)
                new_name = f"cls_{os.path.basename(src_file_path)}"
                shutil.copy2(src_file_path, os.path.join(dest_dir, new_name))
                files_processed += 1
                
    logger.info(f"Processed {files_processed} classification images.")

def process_detection_dataset(src_path, temp_output_dir, mapping, prefix):
    logger.info(f"Processing Detection Dataset: {src_path}")
    
    files_processed = 0
    crops_saved = 0
    
    # Locate data.yaml just to confirm valid dataset
    yaml_path = os.path.join(src_path, "data.yaml")
    if not os.path.exists(yaml_path):
        logger.warning(f"data.yaml not found in {src_path}, assuming standard YOLO structure.")

    for split in ['train', 'valid', 'test', 'val']: # Handle 'valid' vs 'val'
        img_dir = os.path.join(src_path, split, 'images')
        lbl_dir = os.path.join(src_path, split, 'labels')
        
        if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
            continue
            
        image_files = glob.glob(os.path.join(img_dir, "*.*"))
        
        for img_path in tqdm(image_files, desc=f"Processing {prefix} {split}"):
            if not validate_image(img_path):
                continue
                
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            
            # Label Trace
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, base_name + '.txt')
            
            if not os.path.exists(lbl_path):
                continue
                
            with open(lbl_path, 'r') as f:
                lines = f.readlines()
                
            for idx, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                    
                class_id = int(parts[0])
                target_class = mapping.get(class_id)
                # Skip 'None' mappings (Fish)
                if not target_class:
                    continue
                    
                # Parse normalized coords (x_c, y_c, w, h)
                try:
                    x_center, y_center, bbox_w, bbox_h = map(float, parts[1:5])
                except ValueError:
                    continue
                
                # Convert to absolute
                x1 = int((x_center - bbox_w / 2) * w)
                y1 = int((y_center - bbox_h / 2) * h)
                x2 = int((x_center + bbox_w / 2) * w)
                y2 = int((y_center + bbox_h / 2) * h)
                
                # Clip
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)
                
                # Minimum Size Check
                if (x2 - x1) < MIN_CROP_SIZE or (y2 - y1) < MIN_CROP_SIZE:
                    continue
                    
                crop = img[y1:y2, x1:x2]
                
                if crop.size == 0:
                    continue
                    
                dest_dir = os.path.join(temp_output_dir, target_class)
                os.makedirs(dest_dir, exist_ok=True)
                
                # Save
                new_name = f"{prefix}_{split}_{base_name}_crop{idx}.jpg"
                cv2.imwrite(os.path.join(dest_dir, new_name), crop)
                crops_saved += 1
                
    logger.info(f"Extracted {crops_saved} coral crops from {src_path}.")

def deduplicate_dataset(temp_dir):
    logger.info("Starting Deduplication...")
    hashes = set()
    duplicates = 0
    total_files = 0
    
    for root, _, files in os.walk(temp_dir):
        for file in files:
            path = os.path.join(root, file)
            img_hash = get_file_hash(path)
            
            if img_hash in hashes:
                os.remove(path)
                duplicates += 1
            else:
                hashes.add(img_hash)
            total_files += 1
            
    logger.info(f"Deduplication complete. Removed {duplicates} duplicates. Remaining files: {len(hashes)}")

def split_and_finalize(temp_dir, output_dir):
    logger.info("Performing Stratified Split...")
    
    # 1. Gather all file paths and labels
    data = []
    for cls in EXPECTED_CLASSES:
        cls_dir = os.path.join(temp_dir, cls)
        if not os.path.exists(cls_dir):
            logger.error(f"CRITICAL: Missing class directory {cls}")
            continue
        files = glob.glob(os.path.join(cls_dir, "*"))
        for f in files:
            data.append({'path': f, 'class': cls})
            
    df = pd.DataFrame(data)
    
    if df.empty:
        logger.error("No data found to split!")
        return
        
    X = df['path'].values
    y = df['class'].values
    
    # 2. Split Train (70%) vs Temp (30%)
    split1 = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
    train_idx, temp_idx = next(split1.split(X, y))
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_temp, y_temp = X[temp_idx], y[temp_idx]
    
    # 3. Split Temp into Val (20% of total -> 2/3 of 30%) and Test (10% of total -> 1/3 of 30%)
    # 0.2 / 0.3 = 0.666...
    split2 = StratifiedShuffleSplit(n_splits=1, test_size=1/3, random_state=SEED)
    val_idx, test_idx = next(split2.split(X_temp, y_temp))
    
    X_val, y_val = X_temp[val_idx], y_temp[val_idx]
    X_test, y_test = X_temp[test_idx], y_temp[test_idx]
    
    splits = {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test)
    }
    
    # 4. Move files
    for split_name, (paths, labels) in splits.items():
        logger.info(f"Moving {len(paths)} files to {split_name}...")
        for src, label in zip(paths, labels):
            dst = os.path.join(output_dir, split_name, label)
            os.makedirs(dst, exist_ok=True)
            shutil.move(src, os.path.join(dst, os.path.basename(src)))

    # Cleanup temp
    shutil.rmtree(temp_dir)

def generate_report(output_dir):
    logger.info("Generating Report...")
    stats = []
    
    for split in ['train', 'val', 'test']:
        for cls in EXPECTED_CLASSES:
            path = os.path.join(output_dir, split, cls)
            count = len(os.listdir(path)) if os.path.exists(path) else 0
            stats.append({'Split': split, 'Class': cls, 'Count': count})
            
    df_stats = pd.DataFrame(stats)
    
    # Console Table
    pivot = df_stats.pivot(index='Class', columns='Split', values='Count')
    pivot['Total'] = pivot.sum(axis=1)
    print("\n=== FINAL DATASET REPORT ===")
    print(pivot)
    print("============================\n")
    
    # Save Report JSON
    with open(os.path.join(output_dir, 'dataset_report.json'), 'w') as f:
        json.dump(df_stats.to_dict('records'), f, indent=4)
        
    # Validation Checklist
    assert not df_stats[df_stats['Count'] == 0].any().any(), "Validation FAILED: Zero samples in a class/split!"
    assert df_stats['Count'].sum() > 0, "Validation FAILED: No data!"
    
    # Bar Chart
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_stats, x='Class', y='Count', hue='Split')
    plt.title("Class Distribution per Split")
    plt.savefig(os.path.join(output_dir, "class_distribution.png"))
    plt.close()
    
    # Sample Grid
    fig, axes = plt.subplots(len(EXPECTED_CLASSES), 5, figsize=(15, 3 * len(EXPECTED_CLASSES)))
    for i, cls in enumerate(EXPECTED_CLASSES):
        # Determine a source for samples (prefer train)
        src = os.path.join(output_dir, 'train', cls)
        files = glob.glob(os.path.join(src, "*"))[:5]
        
        for j in range(5):
            ax = axes[i, j]
            ax.axis('off')
            if j < len(files):
                img = cv2.cvtColor(cv2.imread(files[j]), cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                if j == 2:
                    ax.set_title(cls, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "preview_grid.png"))
    plt.close()
    
    logger.info("PHASE 1 COMPLETED SUCCESSFULLY.")

def main():
    parser = argparse.ArgumentParser(description="CoralVisionNet Phase 1: Data Engineering")
    parser.add_argument("--data_root", type=str, default="Dataset", help="Input dataset folder")
    parser.add_argument("--output_dir", type=str, default="Merged_Coral_Dataset", help="Output folder")
    args = parser.parse_args()
    
    set_seed()
    
    # Clean Start
    if os.path.exists(args.output_dir):
        logger.warning(f"Removing existing output directory: {args.output_dir}")
        shutil.rmtree(args.output_dir)
        
    temp_dir = os.path.join(args.output_dir, "temp_staging")
    os.makedirs(temp_dir, exist_ok=True)
    
    # Define Mappings
    # Healthy -> Healthy, Healthy Coral
    # Bleached -> Bleached, Bleached Coral
    # PartiallyBleached -> Bleached Healthy
    # Dead -> Dead Coral
    
    # 1. Classification Mapping (Folder Names)
    map_cls = {
        "Healthy": "Healthy",
        "Bleached": "Bleached",
        "Bleached Healthy": "PartiallyBleached"
    }
    
    process_classification_dataset(
        os.path.join(args.data_root, "Coral Reef Bleach Detection.v2i.folder"),
        temp_dir,
        map_cls
    )
    
    # 2. Detection Mappings (ID -> Class) based on data.yaml
    # Note: These IDs are specific to the datasets provided in previous context.
    # Dataset 1: Coral Reef Bleaching.v17-fish-reefs.yolov8 -> ['Bleached', 'Fish', 'Healthy']
    map_det1 = {0: "Bleached", 1: None, 2: "Healthy"}
    
    # Dataset 2: Graduation Design.v1i.yolov8 -> ['Bleached Coral', 'Dead Coral', 'Healthy Coral']
    map_det2 = {0: "Bleached", 1: "Dead", 2: "Healthy"}
    
    # Dataset 3: marjan balance.v5i.yolov8 -> ['Bleached Coral', 'Dead Coral', 'Healthy Coral']
    map_det3 = {0: "Bleached", 1: "Dead", 2: "Healthy"}
    
    process_detection_dataset(os.path.join(args.data_root, "Coral Reef Bleaching.v17-fish-reefs.yolov8"), temp_dir, map_det1, "det1")
    process_detection_dataset(os.path.join(args.data_root, "Graduation Design.v1i.yolov8"), temp_dir, map_det2, "det2")
    process_detection_dataset(os.path.join(args.data_root, "marjan balance.v5i.yolov8"), temp_dir, map_det3, "det3")
    
    # 3. Quality Control
    deduplicate_dataset(temp_dir)
    
    # 4. Split
    split_and_finalize(temp_dir, args.output_dir)
    
    # 5. Report & Validation
    generate_report(args.output_dir)

if __name__ == "__main__":
    main()

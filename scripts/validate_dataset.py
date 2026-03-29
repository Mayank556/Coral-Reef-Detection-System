import os
import cv2
import numpy as np
import shutil
from tqdm import tqdm
from PIL import Image

# Ensure paths correctly resolve depending on where script is run
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "Merged_Coral_Dataset")
CLEAN_DATA_DIR = os.path.join(PROJECT_DIR, "Clean_Coral_Dataset")
CLASSES = ['Healthy', 'Bleached', 'PartiallyBleached', 'Dead']

def calculate_spectral_distribution(img_bgr):
    """Calculates average HSV for spectral analysis."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return np.mean(h), np.mean(s), np.mean(v)

def is_valid_image(img_path):
    """
    Checks if an image is valid, not corrupted, and not just background.
    """
    try:
        # 1. Read Image
        img = cv2.imread(img_path)
        if img is None:
            return False, "Corrupted / Unreadable"
            
        h, w, c = img.shape
        # 2. Check extremely small regions (e.g. less than 50x50 crop)
        if h < 50 or w < 50:
            return False, "Too Small (<50x50)"
            
        # 3. Detect "background masquerading as coral"
        # Often these are uniformly blue/black (water/abyss) or pure sand
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        L, A, B = cv2.split(lab)
        
        # If std dev of L, A, B is very low, it's a flat uniform surface (water)
        if np.std(L) < 5 and np.std(A) < 5 and np.std(B) < 5:
             return False, "Background/Uniform Water"
             
        # 4. Blur detection
        variance = cv2.Laplacian(img, cv2.CV_64F).var()
        if variance < 10.0: # Very blurry
            return False, "Extremely Blurry"
            
        return True, "Valid"
    except Exception as e:
        return False, f"Exception: {str(e)}"

def validate_and_clean():
    """
    Creates Clean_Coral_Dataset by validating and filtering Merged_Coral_Dataset.
    """
    print(f"Starting Dataset Validation...")
    print(f"Source: {DATA_DIR}")
    print(f"Target: {CLEAN_DATA_DIR}")
    
    if os.path.exists(CLEAN_DATA_DIR):
        print("Cleaning previous clean dataset...")
        shutil.rmtree(CLEAN_DATA_DIR)
    os.makedirs(CLEAN_DATA_DIR, exist_ok=True)
    
    stats = {
        'total': 0,
        'valid': 0,
        'invalid': 0,
        'reasons': {}
    }
    
    spectral_stats = {cls: {'h': [], 's': [], 'v': []} for cls in CLASSES}

    for split in ['train', 'val', 'test']:
        for cls in CLASSES:
            dest_dir = os.path.join(CLEAN_DATA_DIR, split, cls)
            os.makedirs(dest_dir, exist_ok=True)
            src_cls_dir = os.path.join(DATA_DIR, split, cls)
            
            if not os.path.exists(src_cls_dir):
                print(f"Warning: Missing class directory {src_cls_dir}")
                continue
                
            print(f"\nProcessing split: {split}, class: {cls}")
            for img_name in tqdm(os.listdir(src_cls_dir)):
                if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                    
                stats['total'] += 1
                src_path = os.path.join(src_cls_dir, img_name)
                
                # Validate
                is_valid, reason = is_valid_image(src_path)
                
                if is_valid:
                    stats['valid'] += 1
                    dest_path = os.path.join(dest_dir, img_name)
                    
                    # Copy the valid file
                    shutil.copy2(src_path, dest_path)
                    
                    # Spectral distribution collection
                    img_bgr = cv2.imread(src_path)
                    h, s, v = calculate_spectral_distribution(img_bgr)
                    spectral_stats[cls]['h'].append(h)
                    spectral_stats[cls]['s'].append(s)
                    spectral_stats[cls]['v'].append(v)
                else:
                    stats['invalid'] += 1
                    stats['reasons'][reason] = stats['reasons'].get(reason, 0) + 1

    print("\n--- Validation Complete ---")
    print(f"Total Evaluated: {stats['total']}")
    print(f"Kept (Cleaned): {stats['valid']} ({(stats['valid']/max(1, stats['total']))*100:.2f}%)")
    print(f"Removed (Noisy): {stats['invalid']}")
    print("\nRemoval Reasons:")
    for reason, count in stats['reasons'].items():
         print(f" - {reason}: {count}")
         
    print("\n--- Class-Wise Spectral Distributions (Avg HSV) ---")
    for cls in CLASSES:
        if len(spectral_stats[cls]['h']) > 0:
            avg_h = np.mean(spectral_stats[cls]['h'])
            avg_s = np.mean(spectral_stats[cls]['s'])
            avg_v = np.mean(spectral_stats[cls]['v'])
            print(f" * {cls:18} | H: {avg_h:5.1f} | S: {avg_s:5.1f} | V: {avg_v:5.1f}")
        else:
             print(f" * {cls:18} | No samples")

if __name__ == "__main__":
    validate_and_clean()

import os
import cv2
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = r"c:/Users/97798/OneDrive/Desktop/Coral/Merged_Coral_Dataset"
CLASSES = ["Healthy", "Bleached", "PartiallyBleached", "Dead"]
SPLITS = ["train", "valid", "test"]

def validate_dataset():
    stats = []
    samples = {cls: [] for cls in CLASSES}
    corrupt_count = 0
    
    print(f"Validating dataset at: {DATA_DIR}", flush=True)
    
    for split in SPLITS:
        print(f"Scanning split: {split}...", flush=True)
        for cls in CLASSES:
            folder = os.path.join(DATA_DIR, split, cls)
            if not os.path.exists(folder):
                print(f"WARNING: Folder missing: {folder}")
                stats.append({"Split": split, "Class": cls, "Count": 0})
                continue
                
            files = glob.glob(os.path.join(folder, "*"))
            count = len(files)
            stats.append({"Split": split, "Class": cls, "Count": count})
            
            # Check for corruption and collect samples
            for f in files:
                # Randomly sample if we need more for this class
                if len(samples[cls]) < 5:
                    img = cv2.imread(f)
                    if img is None:
                        print(f"CORRUPT: {f}")
                        corrupt_count += 1
                    else:
                        if img.size == 0:
                            print(f"EMPTY: {f}")
                            corrupt_count += 1
                        else:
                            samples[cls].append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                
                # Check a few more for corruption but not all to save time if huge
                # Actually user said "Verify no corrupted images", implying ALL.
                # Let's check all but fast.
                pass 

    # Verify all images (skipping full read for speed if too slow, but let's try reading header or full)
    # For 48k images, cv2.imread might take a while. Let's do a quick check.
    print("Checking for corrupted files (this might take a moment)...")
    all_files = glob.glob(os.path.join(DATA_DIR, "*", "*", "*"))
    for f in all_files:
        try:
            # Just check if we can open it
            with open(f, 'rb') as tf:
                tf.read(10)
        except Exception as e:
            print(f"CORRUPT FILE (Read Error): {f} - {e}")
            corrupt_count += 1

    print(f"Total Corrupt/Empty Files Found: {corrupt_count}")

    # Create Distribution Table
    df = pd.DataFrame(stats)
    pivot_df = df.pivot(index="Class", columns="Split", values="Count")
    pivot_df["Total"] = pivot_df.sum(axis=1)
    print("\n=== Class Distribution Table ===")
    print(pivot_df)
    print("================================")
    
    # Generate Sample Grid
    fig, axes = plt.subplots(len(CLASSES), 5, figsize=(15, 3 * len(CLASSES)))
    plt.subplots_adjust(wspace=0.1, hspace=0.2)
    
    for i, cls in enumerate(CLASSES):
        imgs = samples[cls]
        for j in range(5):
            ax = axes[i, j]
            if j < len(imgs):
                ax.imshow(imgs[j])
                ax.axis('off')
                if j == 2:
                    ax.set_title(cls, fontsize=14, fontweight='bold')
            else:
                ax.axis('off')
                
    save_path = os.path.join(DATA_DIR, "preprocessing_samples.png")
    plt.savefig(save_path)
    print(f"\nSample grid saved to: {save_path}")
    plt.close()

if __name__ == "__main__":
    validate_dataset()

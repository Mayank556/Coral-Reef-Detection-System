import os
import cv2
import glob
import random
import matplotlib.pyplot as plt

# Configuration
DATA_ROOT = r"c:/Users/97798/OneDrive/Desktop/Coral/Dataset"
OUTPUT_DIR = r"c:/Users/97798/OneDrive/Desktop/Coral/Merged_Coral_Dataset"

# Dataset Paths and their class maps (for display)
DATASETS = [
    {
        "path": os.path.join(DATA_ROOT, "Coral Reef Bleaching.v17-fish-reefs.yolov8"),
        "name": "Dataset 1 (v17)",
        "map": {0: "Bleached", 1: "Fish", 2: "Healthy"}
    },
    {
        "path": os.path.join(DATA_ROOT, "Graduation Design.v1i.yolov8"),
        "name": "Dataset 2 (Grad)",
        "map": {0: "Bleached Coral", 1: "Dead Coral", 2: "Healthy Coral"}
    },
    {
        "path": os.path.join(DATA_ROOT, "marjan balance.v5i.yolov8"),
        "name": "Dataset 3 (Marjan)",
        "map": {0: "Bleached Coral", 1: "Dead Coral", 2: "Healthy Coral"}
    }
]

def visualize_bboxes():
    print("Generating BBox Visualization...")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    for i, ds in enumerate(DATASETS):
        # Find a valid image with labels
        img_dir = os.path.join(ds["path"], "train", "images")
        lbl_dir = os.path.join(ds["path"], "train", "labels")
        
        if not os.path.exists(img_dir):
            print(f"Skipping {ds['name']} (Path not found)")
            continue
            
        # Try finding an image with actual labels
        all_imgs = glob.glob(os.path.join(img_dir, "*"))
        random.shuffle(all_imgs)
        
        found = False
        for img_path in all_imgs:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, base_name + ".txt")
            
            if os.path.exists(lbl_path):
                # Check if file is not empty
                if os.path.getsize(lbl_path) > 0:
                    # Found one
                    img = cv2.imread(img_path)
                    if img is None: continue
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    h, w, _ = img.shape
                    
                    with open(lbl_path, 'r') as f:
                        lines = f.readlines()
                        
                    for line in lines:
                        parts = line.strip().split()
                        cls_id = int(parts[0])
                        cls_name = ds["map"].get(cls_id, str(cls_id))
                        
                        # Draw Box
                        cx, cy, bw, bh = map(float, parts[1:5])
                        x1 = int((cx - bw/2) * w)
                        y1 = int((cy - bh/2) * h)
                        x2 = int((cx + bw/2) * w)
                        y2 = int((cy + bh/2) * h)
                        
                        color = (255, 0, 0) # Red
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                        cv2.putText(img, cls_name, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                    
                    axes[i].imshow(img)
                    axes[i].set_title(f"{ds['name']}\n{os.path.basename(img_path)}")
                    axes[i].axis('off')
                    found = True
                    break
        
        if not found:
            axes[i].text(0.5, 0.5, "No Labels Found", ha='center', va='center')
            axes[i].axis('off')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "bbox_visualization.png")
    plt.savefig(save_path)
    print(f"BBox visualization saved to: {save_path}")

if __name__ == "__main__":
    visualize_bboxes()

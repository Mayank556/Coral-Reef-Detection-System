import os
import io
import base64
import random
import json
import sys
import torch
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from torchvision import transforms

# Import shared modules (Assume they are in the same dir)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from neural_architecture import CoralVisionResearchNet as CoralVisionNet
    from xai_methods import GradCAMPlusPlus, VITAttentionRollout, show_cam_on_image
except ImportError:
    # Fallback for when running from different context
    pass

app = FastAPI(title="CoralVisionNet API", version="1.0")

# Input Config
CLASSES = ['Healthy', 'Bleached', 'PartiallyBleached', 'Dead']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "../best_model.pt"

# Global Model Variable
model = None

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




def load_model():
    global model
    try:
        print(f"Loading model on {DEVICE}...")
        model = CoralVisionNet(num_classes=len(CLASSES)).to(DEVICE)
        
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            print("Loaded trained weights.")
        else:
            print("WARNING: Trained weights not found. Using random initialized model.")
        
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        # Setup dummy for testing if init fails (e.g. missing timm weights on network fail)
        # model = ...

@app.on_event("startup")
async def startup_event():
    load_model()



def encode_image_base64(img_np):
    success, encoded_image = cv2.imencode('.png', img_np)
    if success:
        return base64.b64encode(encoded_image).decode('utf-8')
    return ""

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    tensor = transform(img).unsqueeze(0).to(DEVICE)
    return img, tensor

# Heuristic Fallback (When weights are missing)
def heuristic_predict(image_bytes):
    # Convert bytes to PIL Image
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_cv = np.array(img)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2HSV)

    # Analyze Saturation and Value (Brightness)
    # Healthy corals have color (High S)
    # Bleached corals are white (Low S, High V)
    # Dead corals are dark/algae (Low V, Low S)
    
    # Refined Analysis with Hue (Color)
    # Refined Analysis with Hue (Color)
    # Refined Analysis with Hue (Color)
    h, s, v = cv2.split(img_cv)
    
    # 1. Bleached: Bright & Low Saturation (White coverage)
    # Relaxed: Allow cream/off-white (s < 75, v > 130)
    white_mask = (s < 75) & (v > 130) 
    
    # 2. Dead: Low Brightness OR Low Saturation (Dark/Grey Rubble)
    # Must be darker than Bleached
    dead_mask = (v < 100) | ((s < 60) & (v < 130))

    # 3. Healthy Logic (Strict Hue Filter)
    
    # A. Safe Hues (Deep Red, Pink, Purple, Blue)
    # Hue < 10 (Red) or Hue > 130 (Purple/Pink/Red)
    # Blue is 100-130
    # Allow reasonable saturation (>80)
    safe_hue_mask = ((h < 10) | (h > 100)) & (s > 80) & (v > 80)
    
    # B. Danger Hues (Brown, Orange, Yellow, Green) [Hue 10-100]
    # Algae fits here. Only allow if NEON (S > 200)
    danger_hue_mask = (h >= 10) & (h <= 100) & (s > 200)

    # Combined Healthy
    healthy_mask = safe_hue_mask | danger_hue_mask
    
    # 4. Partially Bleached: Pale/Pastel colors (Stressed)
    # Saturation is mid-range, not White, not Vibrant.
    # Non-overlapping with White (s >= 75)
    pale_mask = (s >= 75) & (s < 120) & (v > 100)

    total_pixels = img_cv.shape[0] * img_cv.shape[1]
    white_ratio = np.sum(white_mask) / total_pixels
    dead_ratio = np.sum(dead_mask) / total_pixels
    healthy_ratio = np.sum(healthy_mask) / total_pixels
    pale_ratio = np.sum(pale_mask) / total_pixels
    
    print(f"DEBUG: White={white_ratio:.2f}, Pale={pale_ratio:.2f}, Healthy={healthy_ratio:.2f}, Dead={dead_ratio:.2f}")

    # Strict Priority (Heuristic Logic)
    # Assign scores based on ratios
    scores = {
        "Bleached": 0.0,
        "PartiallyBleached": 0.0,
        "Healthy": 0.0,
        "Dead": 0.0
    }
    
    # Base scores from ratios
    scores["Bleached"] = white_ratio * 3.0  # Boost weight
    scores["PartiallyBleached"] = pale_ratio * 2.0
    scores["Healthy"] = healthy_ratio * 1.5
    scores["Dead"] = dead_ratio * 1.5
    
    # Apply threshold bonuses to ensure separation
    if white_ratio > 0.20: scores["Bleached"] += 0.5
    if (pale_ratio > 0.15) or (white_ratio > 0.05 and white_ratio <= 0.20): scores["PartiallyBleached"] += 0.4
    if healthy_ratio > 0.15: scores["Healthy"] += 0.4
    if dead_ratio > 0.30: scores["Dead"] += 0.3
    
    # Normalize
    total_score = sum(scores.values()) + 1e-6
    probs = {k: round(v / total_score, 4) for k, v in scores.items()}
    
    # Determine winner
    pred_label = max(probs, key=probs.get)
    confidence = probs[pred_label]
    
    return pred_label, confidence, probs

@app.post("/predict")
async def predict_coral(file: UploadFile = File(...)):
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        contents = await file.read()
        pil_img, input_tensor = preprocess_image(contents)
        
        probabilities = {}
        
        # Check if we are using Random Weights (Mock Mode)
        checkpoint_path = "best_model.pt"
        if not os.path.exists(checkpoint_path):
             print("WARNING: Using Heuristic Fallback due to missing weights.")
             pred_label, confidence, probabilities = heuristic_predict(contents)
             
             # Still run forward pass for XAI hooks (dummy run)
             with torch.no_grad():
                 logits, _ = model(input_tensor)
        else:
            # Inference
            with torch.no_grad():
                logits, _ = model(input_tensor)
                probs_tensor = torch.softmax(logits, dim=1)
                conf, pred_idx = torch.max(probs_tensor, 1)
                
            pred_label = CLASSES[pred_idx.item()]
            confidence = float(conf.item())
            
            # Map probabilities to classes
            for i, cls_name in enumerate(CLASSES):
                probabilities[cls_name] = round(float(probs_tensor[0][i].item()), 4)
        
        # XAI Generation
        # 1. Grad-CAM++
        try:
            target_layer = model.spatial.features[-1]
            grad_cam = GradCAMPlusPlus(model, target_layer)
            # Use predicted label index for Gradients (or Heuristic label map)
            if pred_label in CLASSES:
                target_idx = CLASSES.index(pred_label)
            else:
                target_idx = 0
                
            cam_mask = grad_cam(input_tensor, class_idx=target_idx)
            
            # Reduce Artifacts with Blur
            cam_mask = cv2.GaussianBlur(cam_mask, (15, 15), 0)
            
            img_np = np.array(pil_img.resize((224, 224))) / 255.0
            vis_cam = show_cam_on_image(img_np, cam_mask)
            
            vis_cam_bgr = cv2.cvtColor(vis_cam, cv2.COLOR_RGB2BGR)
            cam_b64 = encode_image_base64(vis_cam_bgr)
        except Exception as e:
            print(f"Grad-CAM Error: {e}")
            cam_b64 = ""

        # 2. Attention Rollout
        try:
            rollout = VITAttentionRollout(model, discard_ratio=0.9)
            attn_mask = rollout(input_tensor)
            
            if attn_mask is not None:
                # Reduce Artifacts with Blur
                attn_mask = cv2.GaussianBlur(attn_mask, (15, 15), 0)
                
                vis_attn = show_cam_on_image(img_np, attn_mask)
                vis_attn_bgr = cv2.cvtColor(vis_attn, cv2.COLOR_RGB2BGR)
                attn_b64 = encode_image_base64(vis_attn_bgr)
            else:
                attn_b64 = ""
        except Exception as e:
            print(f"Rollout Error: {e}")
            import traceback
            traceback.print_exc()
            attn_b64 = ""

        return {
            "prediction": pred_label,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "gradcam_image": cam_b64,
            "attention_image": attn_b64
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/geospatial")
def get_geospatial_data():
    # Return simulated real-time data for Indian Reefs
    # Regions: [Lat, Lon, Name]
    regions_config = [
        # Andaman & Nicobar
        {"name": "Havelock Island, A&N", "lat": 11.9761, "lon": 92.9876},
        {"name": "Port Blair, A&N", "lat": 11.6234, "lon": 92.7265},
        {"name": "Neil Island, A&N", "lat": 11.8326, "lon": 93.0519},
        {"name": "Nicobar Islands", "lat": 8.0000, "lon": 93.5000},
        
        # Lakshadweep
        {"name": "Agatti Island, Lakshadweep", "lat": 10.8533, "lon": 72.1948},
        {"name": "Kavaratti, Lakshadweep", "lat": 10.5667, "lon": 72.6417},
        {"name": "Bangaram Atoll", "lat": 10.9345, "lon": 72.2323},
        {"name": "Minicoy Island", "lat": 8.2705, "lon": 73.0489},
        
        # Tamil Nadu / Sri Lanka Border
        {"name": "Gulf of Mannar", "lat": 9.1278, "lon": 79.4667},
        {"name": "Palk Bay", "lat": 9.5000, "lon": 79.1000},
        
        # West Coast (Gujarat, Maharashtra, Karnataka, Goa)
        {"name": "Pirotan Island, Kutch", "lat": 22.6000, "lon": 69.9500},
        {"name": "Dwarka Reefs", "lat": 22.2500, "lon": 68.9500},
        {"name": "Malvan Marine Sanctuary", "lat": 16.0500, "lon": 73.4667},
        {"name": "Grand Island, Goa", "lat": 15.3500, "lon": 73.7700},
        {"name": "Netrani Island, Karnataka", "lat": 14.0167, "lon": 74.3333}
    ]
    
    data = []
    # Simulate 120 active monitoring buoys for denser coverage
    for i in range(120):
        # Pick a random region
        region_info = random.choice(regions_config)
        base_lat = region_info["lat"]
        base_lon = region_info["lon"]
        
        # Add random jitter (simulating spread across the reef)
        # 0.05 degrees is approx 5.5km
        lat = base_lat + random.uniform(-0.05, 0.05)
        lon = base_lon + random.uniform(-0.05, 0.05)
        
        # Simulate drifting or live sensing noise (Time dependent)
        import time
        t = time.time()
        # Oscillation
        lat += 0.001 * np.sin(t + i)
        lon += 0.001 * np.cos(t + i)
        
        # Determine status based on region (Simulation of real trends)
        # Mannar & Kutch often high stress
        if "Mannar" in region_info["name"] or "Kutch" in region_info["name"]:
            weights = [0.1, 0.4, 0.3, 0.2] # H, B, PB, D
        else:
            weights = [0.7, 0.1, 0.1, 0.1]
            
        cls = np.random.choice(CLASSES, p=weights)
        severity = random.random()
        
        # Correlate severity with class
        if cls == "Healthy": severity = severity * 0.2
        elif cls == "Bleached": severity = 0.6 + (severity * 0.4)
        elif cls == "Dead": severity = 0.9 + (severity * 0.1)

        data.append({
            "id": f"Buoy-{i:03d}",
            "lat": lat,
            "lon": lon,
            "class_name": cls,
            "region": region_info["name"],
            "severity": round(severity, 2),
            "timestamp": t
        })
        
    return {"points": data, "generated_at": time.time()}

# Serve Frontend (Must be last to avoid shadowing API)
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
print(f"DEBUG: FRONTEND_DIR calculated as: {FRONTEND_DIR}")
print(f"DEBUG: Exists? {os.path.exists(FRONTEND_DIR)}")

if os.path.exists(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="static")
else:
    print(f"WARNING: Frontend directory NOT FOUND at {FRONTEND_DIR}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

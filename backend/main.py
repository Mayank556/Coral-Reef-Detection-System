"""
CoralVisionNet-IO v3.0 — FastAPI Backend
==========================================
Serves the trained tri-stream model with:
  - /predict    → Classification + XAI heatmaps + uncertainty
  - /geospatial → Simulated reef monitoring data
  - /           → Frontend static files
"""

import os
import io
import base64
import random
import time
import sys
import torch
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Add backend to path for cvn_system imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cvn_system.model import CoralVisionNet
from cvn_system.preprocessing import UnderwaterPreprocessor
from cvn_system.inference import CoralInferencePipeline
from cvn_system.explainability import UnifiedXAI

# =================================================================
# Configuration
# =================================================================
CLASSES = ['Bleached', 'Dead', 'Healthy', 'PartiallyBleached']
DISPLAY_CLASSES = ['Healthy', 'Bleached', 'PartiallyBleached', 'Dead']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths — look for model in trained_models/ directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "trained_models", "coralvisionnet_best.pth")

# =================================================================
# App Setup
# =================================================================
app = FastAPI(title="CoralVisionNet-IO API", version="3.0",
              description="Tri-Stream Coral Reef Health Classification")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global objects
inference_pipeline = None
model = None
xai_engine = None
preprocessor = UnderwaterPreprocessor(image_size=224)


# =================================================================
# Startup
# =================================================================
@app.on_event("startup")
async def startup_event():
    global inference_pipeline, model, xai_engine

    print(f"[CVN] Device: {DEVICE}")
    print(f"[CVN] Model path: {MODEL_PATH}")
    print(f"[CVN] Model exists: {os.path.exists(MODEL_PATH)}")

    # Load inference pipeline (handles MC-Dropout etc.)
    inference_pipeline = CoralInferencePipeline(
        weights_path=MODEL_PATH if os.path.exists(MODEL_PATH) else None,
        device=str(DEVICE),
        image_size=224,
        num_classes=4,
    )

    model = inference_pipeline.model

    # Setup XAI
    try:
        xai_engine = UnifiedXAI(model)
        print("[CVN] XAI engine initialized")
    except Exception as e:
        print(f"[CVN] XAI init warning: {e}")
        xai_engine = None

    print("[CVN] Server ready!")


# =================================================================
# Helpers
# =================================================================
def encode_image_base64(img_np):
    """Encode a BGR numpy image to base64 PNG string."""
    success, encoded = cv2.imencode('.png', img_np)
    if success:
        return base64.b64encode(encoded).decode('utf-8')
    return ""


# =================================================================
# /predict endpoint
# =================================================================
@app.post("/predict")
async def predict_coral(file: UploadFile = File(...)):
    """Classify coral image and return prediction + XAI visualizations."""
    if inference_pipeline is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        contents = await file.read()

        # Read image
        img_array = np.frombuffer(contents, np.uint8)
        image_bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid image")

        # Run inference with MC-Dropout uncertainty
        result = inference_pipeline.predict(image_bgr, use_mc_dropout=True)

        # Generate XAI heatmaps
        cam_b64 = ""
        attn_b64 = ""
        unified_b64 = ""

        if xai_engine is not None:
            try:
                rgb_tensor, lab_tensor = preprocessor(image_bgr)
                rgb_tensor = rgb_tensor.unsqueeze(0).to(DEVICE)
                lab_tensor = lab_tensor.unsqueeze(0).to(DEVICE)

                class_idx = result["class_index"]
                overlay, maps = xai_engine.explain(
                    rgb_tensor, lab_tensor,
                    class_idx=class_idx,
                    original_image=image_bgr,
                    image_size=224,
                )

                # Encode individual maps
                if "spatial_gradcam" in maps:
                    spatial_color = cv2.applyColorMap(
                        (maps["spatial_gradcam"] * 255).astype(np.uint8),
                        cv2.COLORMAP_JET)
                    resized_orig = cv2.resize(image_bgr, (224, 224))
                    cam_vis = cv2.addWeighted(resized_orig, 0.5,
                                             spatial_color, 0.5, 0)
                    cam_b64 = encode_image_base64(cam_vis)

                if "contextual_attention" in maps:
                    attn_color = cv2.applyColorMap(
                        (maps["contextual_attention"] * 255).astype(np.uint8),
                        cv2.COLORMAP_JET)
                    resized_orig = cv2.resize(image_bgr, (224, 224))
                    attn_vis = cv2.addWeighted(resized_orig, 0.5,
                                              attn_color, 0.5, 0)
                    attn_b64 = encode_image_base64(attn_vis)

                if overlay is not None:
                    unified_b64 = encode_image_base64(overlay)

            except Exception as e:
                print(f"[CVN] XAI Error: {e}")
                import traceback
                traceback.print_exc()

        # Get gating weights
        gating_weights = model.fusion.get_weights()

        return {
            "prediction": result["class"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "variance": result["variance"],
            "uncertain": result["uncertain"],
            "gating_weights": gating_weights,
            "gradcam_image": cam_b64,
            "attention_image": attn_b64,
            "unified_xai_image": unified_b64,
        }

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# =================================================================
# /geospatial endpoint
# =================================================================
@app.get("/geospatial")
def get_geospatial_data():
    """Return simulated real-time monitoring data for Indian reef zones."""
    regions_config = [
        {"name": "Havelock Island, A&N", "lat": 11.9761, "lon": 92.9876},
        {"name": "Port Blair, A&N", "lat": 11.6234, "lon": 92.7265},
        {"name": "Neil Island, A&N", "lat": 11.8326, "lon": 93.0519},
        {"name": "Nicobar Islands", "lat": 8.0000, "lon": 93.5000},
        {"name": "Agatti Island, Lakshadweep", "lat": 10.8533, "lon": 72.1948},
        {"name": "Kavaratti, Lakshadweep", "lat": 10.5667, "lon": 72.6417},
        {"name": "Bangaram Atoll", "lat": 10.9345, "lon": 72.2323},
        {"name": "Minicoy Island", "lat": 8.2705, "lon": 73.0489},
        {"name": "Gulf of Mannar", "lat": 9.1278, "lon": 79.4667},
        {"name": "Palk Bay", "lat": 9.5000, "lon": 79.1000},
        {"name": "Pirotan Island, Kutch", "lat": 22.6000, "lon": 69.9500},
        {"name": "Dwarka Reefs", "lat": 22.2500, "lon": 68.9500},
        {"name": "Malvan Marine Sanctuary", "lat": 16.0500, "lon": 73.4667},
        {"name": "Grand Island, Goa", "lat": 15.3500, "lon": 73.7700},
        {"name": "Netrani Island, Karnataka", "lat": 14.0167, "lon": 74.3333},
    ]

    display_classes = ['Healthy', 'Bleached', 'PartiallyBleached', 'Dead']
    data = []

    for i in range(120):
        region_info = random.choice(regions_config)
        lat = region_info["lat"] + random.uniform(-0.05, 0.05)
        lon = region_info["lon"] + random.uniform(-0.05, 0.05)

        t = time.time()
        lat += 0.001 * np.sin(t + i)
        lon += 0.001 * np.cos(t + i)

        if "Mannar" in region_info["name"] or "Kutch" in region_info["name"]:
            weights = [0.1, 0.4, 0.3, 0.2]
        else:
            weights = [0.7, 0.1, 0.1, 0.1]

        cls = np.random.choice(display_classes, p=weights)
        severity = random.random()

        if cls == "Healthy":
            severity *= 0.2
        elif cls == "Bleached":
            severity = 0.6 + severity * 0.4
        elif cls == "Dead":
            severity = 0.9 + severity * 0.1

        data.append({
            "id": f"Buoy-{i:03d}",
            "lat": lat,
            "lon": lon,
            "class_name": cls,
            "region": region_info["name"],
            "severity": round(severity, 2),
            "timestamp": t,
        })

    return {"points": data, "generated_at": time.time()}


# =================================================================
# /health endpoint
# =================================================================
@app.get("/health")
def health_check():
    """Quick health check endpoint."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "model_path": MODEL_PATH,
        "classes": CLASSES,
    }


# =================================================================
# Serve Frontend
# =================================================================
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
print(f"[CVN] Frontend dir: {FRONTEND_DIR} (exists: {os.path.exists(FRONTEND_DIR)})")

if os.path.exists(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="static")
else:
    print(f"[CVN] WARNING: Frontend not found at {FRONTEND_DIR}")


# =================================================================
# Main
# =================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

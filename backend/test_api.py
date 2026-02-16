import sys
import os
import io

from fastapi.testclient import TestClient
from PIL import Image

# Ensure we can import main
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from main import app


def test_read_root():
    with TestClient(app) as client:
        response = client.get("/")
        print(f"DEBUG: Root Response Status: {response.status_code}")
        print(f"DEBUG: Root Response Headers: {response.headers}")
        
        # Try explicit index.html
        response_index = client.get("/index.html")
        print(f"DEBUG: /index.html Status: {response_index.status_code}")

        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

def test_geospatial_endpoint():
    with TestClient(app) as client:
        response = client.get("/geospatial")
        assert response.status_code == 200
        data = response.json()
        assert "points" in data
        assert len(data["points"]) == 60

def test_predict_endpoint_dummy_image():
    # Create a dummy white image
    img = Image.new('RGB', (224, 224), color='white')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    
    files = {'file': ('test.png', img_byte_arr, 'image/png')}
    
    # Send request
    with TestClient(app) as client:
        response = client.post("/predict", files=files)
        
        if response.status_code != 200:
            print("Error:", response.json())
            
        assert response.status_code == 200
        data = response.json()
        
        assert "prediction" in data
        assert "confidence" in data
        assert "gradcam_image" in data

    assert "attention_image" in data
    
    # Check XAI returned something (base64 string)
    assert isinstance(data["gradcam_image"], str) 
    # Note: It might be empty string if GradCAM fails on dummy/CPU-only-dry-run mode, 
    # but the key should exist.

if __name__ == "__main__":
    # Test runner
    print("Running Helper Tests manually...")
    test_read_root()
    test_geospatial_endpoint()
    test_predict_endpoint_dummy_image()
    print("ALL TESTS PASSED!")

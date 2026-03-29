import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image

def apply_gray_world(img):
    """
    Applies Gray-World White Balance algorithm.
    Assumes average scene color should be gray.
    """
    img = img.astype(np.float32)
    b, g, r = cv2.split(img)
    
    avg_b = np.mean(b)
    avg_g = np.mean(g)
    avg_r = np.mean(r)
    
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    
    # Avoid division by zero
    avg_b = max(avg_b, 1e-5)
    avg_g = max(avg_g, 1e-5)
    avg_r = max(avg_r, 1e-5)
    
    b = b * (avg_gray / avg_b)
    g = g * (avg_gray / avg_g)
    r = r * (avg_gray / avg_r)
    
    img_corrected = cv2.merge((b, g, r))
    img_corrected = np.clip(img_corrected, 0, 255).astype(np.uint8)
    return img_corrected

def apply_lab_clahe(img):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to the L-channel of the LAB color space.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    limg = cv2.merge((cl, a, b))
    img_corrected = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return img_corrected

def apply_gamma_correction(img, gamma=1.2):
    """
    Applies Gamma Correction to brighten deep-water images.
    """
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img, table)

def restore_image_cv2(img_bgr):
    """
    Full restoration pipeline on a single BGR OpenCV image.
    1. Gray-World White Balance
    2. LAB CLAHE
    3. Gamma Correction
    """
    # 1. White Balance
    img_wb = apply_gray_world(img_bgr)
    # 2. LAB Normalization / CLAHE
    img_clahe = apply_lab_clahe(img_wb)
    # 3. Gamma Correction
    img_restored = apply_gamma_correction(img_clahe, gamma=1.2)
    return img_restored

def restore_image(image):
    """
    Restores a single image.
    Can accept a PIL Image, a NumPy array (RGB or BGR), or a PyTorch Tensor.
    Returns the same format as input.
    """
    if isinstance(image, Image.Image):
        # PIL to BGR
        img_np = np.array(image)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
        restored_bgr = restore_image_cv2(img_bgr)
        restored_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(restored_rgb)
        
    elif isinstance(image, np.ndarray):
        # Assume RGB if shape is HxWx3 without explicitly knowing, but typically openCV uses BGR
        # For safety, let's assume it's RGB if it came from matplotlib/PIL, but if it came from cv2 it's BGR
        # Provide a simple check or just process as BGR directly (assuming user passes BGR if numpy)
        # We will assume RGB for standard ML pipelines
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        restored_bgr = restore_image_cv2(img_bgr)
        return cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
        
    elif isinstance(image, torch.Tensor):
        # Tensor [C, H, W] -> numpy [H, W, C]
        img_np = image.permute(1, 2, 0).cpu().numpy()
        # Assume tensor is 0-1
        img_np = (img_np * 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
        restored_bgr = restore_image_cv2(img_bgr)
        restored_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
        
        restored_tensor = torch.from_numpy(restored_rgb).permute(2, 0, 1).float() / 255.0
        return restored_tensor

    else:
        raise TypeError("Unsupported image type. Use PIL Image, NumPy array, or PyTorch Tensor.")

def restore_batch(images):
    """
    Restores a batch of images (PyTorch Tensor [B, C, H, W]).
    """
    if not isinstance(images, torch.Tensor):
        raise TypeError("restore_batch expects a PyTorch Tensor of shape [B, C, H, W].")
    
    restored_tensors = []
    for i in range(images.size(0)):
        img_tensor = images[i]
        restored = restore_image(img_tensor)
        restored_tensors.append(restored)
        
    return torch.stack(restored_tensors, dim=0)

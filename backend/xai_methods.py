import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

# -----------------------------------------------------
# 1. Grad-CAM++ (For CNN Stream)
# -----------------------------------------------------
class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx=None):
        self.model.eval()
        
        # Forward pass
        logits, _ = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
            
        # Backward pass
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()
        
        # Check if we captured valid gradients
        if self.gradients is None or self.activations is None:
            raise ValueError("Gradients/Activations not captured. Ensure Hooks are registered correctly.")

        # Grad-CAM++ Logic
        gradients = self.gradients
        activations = self.activations
        b, k, u, v = gradients.size()

        alpha_num = gradients.pow(2)
        alpha_denom = 2 * gradients.pow(2) + \
            torch.sum(activations * gradients.pow(3), dim=(2, 3), keepdim=True)
        alpha_denom = torch.where(alpha_denom != 0.0, alpha_denom, torch.ones_like(alpha_denom))
        alphas = alpha_num / alpha_denom
        
        weights = torch.max(gradients, torch.zeros_like(gradients))
        weights = torch.sum(weights * alphas, dim=(2, 3), keepdim=True)
        
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        
        cam = F.interpolate(cam, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        cam = cam.detach().cpu().numpy()[0, 0]
        
        # Normalize
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

# -----------------------------------------------------
# 2. Attention Rollout (For ViT Stream)
# -----------------------------------------------------
# -----------------------------------------------------
# 2. Attention Rollout (For ViT Stream)
# -----------------------------------------------------


class VITAttentionRollout:
    def __init__(self, model, attention_layer_name='attn_drop', head_fusion="mean", discard_ratio=0.9):
        self.model = model
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio
        self.attentions = []
        self.attention_layer_name = attention_layer_name
        self.original_modules = {}

    def __call__(self, x):
        self.model.eval()
        self.attentions = []
        self.original_modules = {}
        
    def __call__(self, x):
        self.model.eval()
        self.attentions = []
        self.original_methods = {}
        
        # Define the Custom Forward Method
        def custom_forward(module, x, attn_mask=None):
            # Based on timm.layers.attention.Attention.forward
            B, N, C = x.shape
            # Reconstruct qkv
            # module.qkv is Linear
            qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = module.q_norm(q), module.k_norm(k)

            # Manual Attention (Force this path)
            q = q * module.scale
            attn = (q @ k.transpose(-2, -1))
            # We skip maybe_add_mask for standard ViT inference if not present
            if attn_mask is not None:
                attn += attn_mask

            attn = attn.softmax(dim=-1)
            
            # --- CAPTURE HOOK ---
            # Capture inputs before dropout
            self.attentions.append(attn.detach())
            # --------------------
            
            # Continue
            attn = module.attn_drop(attn)
            x = (attn @ v)

            x = x.transpose(1, 2).reshape(B, N, C)
            x = module.norm(x)
            x = module.proj(x)
            x = module.proj_drop(x)
            return x

        # 1. Swap Forward Methods
        import types
        try:
             # Direct access to blocks
             blocks = self.model.context.vit.blocks
             for i, block in enumerate(blocks):
                 # Save original
                 self.original_methods[i] = block.attn.forward
                 # Bind new method (bound with 'self' as 'module')
                 block.attn.forward = types.MethodType(custom_forward, block.attn)
        except AttributeError as e:
            print(f"WARNING: XAI Setup Failed: {e}")
            return None

        # 2. Run Forward
        with torch.no_grad():
            try:
                self.model(x)
            except Exception as e:
                print(f"XAI Forward Error: {e}")
            finally:
                # 3. Restore Methods (CRITICAL)
                if self.original_methods:
                    blocks = self.model.context.vit.blocks
                    for i, original in self.original_methods.items():
                         blocks[i].attn.forward = original
            
        if not self.attentions:
            print("Error: No attention maps captured.")
            return None

        # Compute Rollout
        # Standard ViT Rollout: A_rolled = A_rolled * A_new
        # We process from Input -> Output, so we iterate blocks 0 -> N
        
        # Init with Identity matrix of size (N, N) where N is number of tokens
        # self.attentions[0] shape: (B, Heads, N, N)
        print(f"DEBUG: Captured {len(self.attentions)} attention maps.")
        if len(self.attentions) > 0:
            print(f"DEBUG: First map shape: {self.attentions[0].shape}")
            
        num_tokens = self.attentions[0].size(-1)
        result = torch.eye(num_tokens).to(x.device)
        
        with torch.no_grad():
            for attention in self.attentions:
                # 1. Fuse Heads
                if self.head_fusion == "mean":
                    attention_heads_fused = attention.mean(axis=1) # (B, N, N)
                elif self.head_fusion == "max":
                    attention_heads_fused = attention.max(axis=1)[0]
                elif self.head_fusion == "min":
                    attention_heads_fused = attention.min(axis=1)[0]

                # 2. Extract batch item 0 (Assume Batch Size=1 for XAI)
                attention_heads_fused = attention_heads_fused[0] # (N, N)

                # 3. Add Residual Connection (Approximation for V = X + Attn(X))
                I = torch.eye(num_tokens).to(x.device)
                a = (attention_heads_fused + I) / 2
                a = a / a.sum(dim=-1, keepdim=True) # Normalize rows

                # 4. Multiply with accumulated rollout
                result = torch.matmul(a, result)
        
        # 5. Extract Attention Mask from [CLS] token (Index 0) to patches
        mask = result[0, 1:] # Exclude CLS itself (index 0)
        
        # 6. Reshape to 2D
        # ViT-B/16 on 224x224 -> 14x14 patches (196 tokens)
        width = int(mask.size(0)**0.5)
        mask = mask.reshape(width, width).cpu().numpy()
        
        # 7. Normalize
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        
        # 8. Resize to Input Image Size
        mask = cv2.resize(mask, (x.size(2), x.size(3)))
        return mask

# -----------------------------------------------------
# 3. Utilities
# -----------------------------------------------------
def show_cam_on_image(img_numpy, mask):
    # generate heatmap (BGR by default in OpenCV)
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    
    # Convert to RGB to match img_numpy
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    heatmap = np.float32(heatmap) / 255.0

    # Alpha Blending for "Glassy" Look
    # High activation = Heatmap visible
    # Low activation = Original image visible
    alpha = 0.6 * mask[..., None] # 0.6 max opacity
    
    # Blend: (1 - alpha) * Img + alpha * Heatmap
    cam = (1 - alpha) * img_numpy + alpha * heatmap
    
    # Clip to valid range
    cam = np.clip(cam, 0, 1)
    
    return np.uint8(255 * cam)

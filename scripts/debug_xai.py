import torch
import sys
import os

# Add backend to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))

from coral_model import CoralVisionNet
from xai_methods import VITAttentionRollout
import sys

def debug():
    print("Initializing Model...")
    model = CoralVisionNet(num_classes=4)
    model.eval()
    
    print("\n--- Inspecting Context Stream modules ---")
    mapped = False
    for name, module in model.named_modules():
        if "attn" in name and "drop" in name:
            print(f"Found candidate: {name} -> {type(module)}")
            mapped = True
            
    if not mapped:
        print("CRITICIAL: No attn_drop layers found in named_modules!")

    print("\n--- Testing Rollout Hook ---")
    x = torch.randn(1, 3, 224, 224)
    
    # Force 'attn_drop' as layer name
    rollout = VITAttentionRollout(model, attention_layer_name='attn_drop')
    
    print("Running Forward Pass...")
    try:
        mask = rollout(x)
        if mask is not None:
            print("Success! Mask shape:", mask.shape)
        else:
            print("Failure: Mask is None")
    except Exception as e:
        print(f"Exception during rollout: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug()

import torch
import timm

def inspect():
    model = timm.create_model('vit_base_patch16_224', pretrained=False)
    print("Listing modules containing 'attn':")
    for name, module in model.named_modules():
        if "attn" in name:
            print(f"{name} -> {type(module)}")

if __name__ == "__main__":
    inspect()

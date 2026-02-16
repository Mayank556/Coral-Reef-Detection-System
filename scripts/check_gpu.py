import torch
import sys

def check_gpu():
    print("Checking GPU Availability...")
    if torch.cuda.is_available():
        print(f"GPU Available: YES")
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"Device Count: {torch.cuda.device_count()}")
    else:
        print("GPU Available: NO")
        print("Running on CPU.")

if __name__ == "__main__":
    check_gpu()

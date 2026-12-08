"""
Quick GPU test for PyTorch
Run this to check if PyTorch can use your GPU
"""

import torch
import time

print("=" * 50)
print("🔍 PyTorch GPU Test")
print("=" * 50)

# Basic CUDA info
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"Current GPU: {torch.cuda.current_device()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    
    # Device test
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Memory test
    print(f"GPU memory allocated: {torch.cuda.memory_allocated()/1e6:.1f} MB")
    print(f"GPU memory cached: {torch.cuda.memory_reserved()/1e6:.1f} MB")
    
    # Computation test
    print("\n🧪 Testing GPU computation...")
    
    # Create test tensors
    x = torch.randn(1000, 1000).to(device)
    y = torch.randn(1000, 1000).to(device)
    
    print(f"Test tensor device: {x.device}")
    
    # Time a computation
    start_time = time.time()
    for i in range(100):
        z = torch.mm(x, y)  # Matrix multiplication
    torch.cuda.synchronize()  # Wait for GPU to finish
    end_time = time.time()
    
    print(f"100 matrix multiplications took: {end_time - start_time:.3f} seconds")
    print(f"GPU memory after test: {torch.cuda.memory_allocated()/1e6:.1f} MB")
    
    # Check if computation actually used GPU
    if torch.cuda.memory_allocated() > 0:
        print("✅ GPU computation SUCCESSFUL!")
    else:
        print("❌ GPU computation FAILED - no memory allocated")
        
else:
    print("❌ CUDA not available - PyTorch will use CPU only")
    print("Possible issues:")
    print("  - CUDA drivers not installed")
    print("  - PyTorch CPU-only version installed")
    print("  - GPU not detected")

print("=" * 50)
print("🔍 Device Selection Test")
print("=" * 50)

# Test the same device selection logic as your battery model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device selected: {device}")

# Test tensor creation and movement
test_tensor = torch.randn(5, 5)
print(f"Original tensor device: {test_tensor.device}")

test_tensor = test_tensor.to(device)
print(f"Moved tensor device: {test_tensor.device}")

if device.type == 'cuda':
    print(f"✅ Tensor successfully moved to GPU")
    print(f"GPU memory now: {torch.cuda.memory_allocated()/1e6:.1f} MB")
else:
    print("ℹ️ Using CPU (this is why your training might be slow)")

print("=" * 50)
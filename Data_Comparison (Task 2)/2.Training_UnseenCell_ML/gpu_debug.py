import torch
import torch.nn as nn
import time
import threading
import psutil

def monitor_gpu_realtime():
    """Monitor GPU usage in real-time"""
    if not torch.cuda.is_available():
        return
    
    def monitor():
        while getattr(monitor, 'running', True):
            try:
                allocated = torch.cuda.memory_allocated() / 1e9
                reserved = torch.cuda.memory_reserved() / 1e9
                total = torch.cuda.get_device_properties(0).total_memory / 1e9
                utilization = (allocated / total) * 100
                
                print(f"[GPU Monitor] Memory: {allocated:.2f}GB/{total:.2f}GB ({utilization:.1f}%), Reserved: {reserved:.2f}GB")
                time.sleep(1)
            except:
                break
    
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor.running = True
    monitor_thread.start()
    return monitor

def test_pytorch_gpu_utilization():
    """Test if PyTorch can actually utilize GPU efficiently"""
    print("=== PYTORCH GPU UTILIZATION TEST ===")
    
    if not torch.cuda.is_available():
        print("CUDA not available!")
        return False
    
    device = torch.device('cuda')
    print(f"Using device: {device}")
    
    # Test 1: Large tensor operations
    print("\n1. Testing large tensor operations...")
    size = 4096
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    
    print(f"Created tensors of size {size}x{size}")
    print(f"GPU memory after tensor creation: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    
    # Start monitoring
    monitor = monitor_gpu_realtime()
    
    start_time = time.time()
    for i in range(10):
        c = torch.matmul(a, b)
        torch.cuda.synchronize()  # Ensure operation completes
    end_time = time.time()
    
    print(f"10 matrix multiplications took: {end_time - start_time:.2f} seconds")
    print(f"GPU memory after operations: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    
    # Test 2: Neural network training
    print("\n2. Testing neural network training...")
    
    # Create a larger model
    model = nn.Sequential(
        nn.Linear(1000, 2048),
        nn.ReLU(),
        nn.Linear(2048, 2048),
        nn.ReLU(),
        nn.Linear(2048, 1000),
        nn.ReLU(),
        nn.Linear(1000, 100)
    ).to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Create training data
    batch_size = 64  # Larger batch size
    x = torch.randn(batch_size, 1000, device=device)
    y = torch.randn(batch_size, 100, device=device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    print(f"Training batch size: {batch_size}")
    print(f"GPU memory after model creation: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    
    # Training loop
    print("Starting training loop...")
    start_time = time.time()
    
    for epoch in range(50):
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(x)
        loss = criterion(outputs, y)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}, GPU Memory: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    
    end_time = time.time()
    print(f"Training completed in: {end_time - start_time:.2f} seconds")
    print(f"Final GPU memory: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    
    # Stop monitoring
    monitor.running = False
    time.sleep(2)
    
    return True

def test_your_model_architecture():
    """Test your specific model architecture"""
    print("\n=== TESTING YOUR MODEL ARCHITECTURE ===")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Simplified version of your model
    class SimpleSeq2Seq(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_gru = nn.GRU(2, 64, batch_first=True)
            self.decoder_gru = nn.GRU(1, 64, batch_first=True)
            self.output_layer = nn.Linear(64, 1)
            
        def forward(self, encoder_input, decoder_input):
            # Encoder
            encoder_output, encoder_hidden = self.encoder_gru(encoder_input)
            
            # Decoder
            decoder_output, _ = self.decoder_gru(decoder_input, encoder_hidden)
            
            # Output
            output = self.output_layer(decoder_output)
            return output
    
    model = SimpleSeq2Seq().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    # Test with realistic data sizes
    batch_size = 32
    seq_len = 100
    output_len = 50
    
    encoder_input = torch.randn(batch_size, seq_len, 2, device=device)
    decoder_input = torch.randn(batch_size, output_len, 1, device=device)
    target = torch.randn(batch_size, output_len, 1, device=device)
    
    print(f"Batch size: {batch_size}")
    print(f"Sequence length: {seq_len}")
    print(f"Model on device: {next(model.parameters()).device}")
    print(f"Input on device: {encoder_input.device}")
    
    # Start monitoring
    monitor = monitor_gpu_realtime()
    
    print("Training your model architecture...")
    start_time = time.time()
    
    for epoch in range(20):
        optimizer.zero_grad()
        
        output = model(encoder_input, decoder_input)
        loss = criterion(output, target)
        
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    end_time = time.time()
    print(f"Your model training took: {end_time - start_time:.2f} seconds")
    
    # Stop monitoring
    monitor.running = False
    
    return True

if __name__ == "__main__":
    print("Running comprehensive GPU tests...")
    
    # Test 1: Basic PyTorch GPU utilization
    if test_pytorch_gpu_utilization():
        print("\n✓ PyTorch GPU utilization test passed")
    else:
        print("\n✗ PyTorch GPU utilization test failed")
        exit(1)
    
    # Test 2: Your model architecture
    if test_your_model_architecture():
        print("\n✓ Your model architecture test passed")
    else:
        print("\n✗ Your model architecture test failed")
    
    print("\n=== SUMMARY ===")
    print("If you see high GPU memory usage (>1GB) and the monitor shows increasing memory,")
    print("then PyTorch is using your GPU correctly.")
    print("If memory stays low (<0.1GB), there might be an issue with your training loop.")
# PyTorch-Compatible Tensor Runtime in RudyLang

RudyLang provides a high-performance, native **`torch`** module written in ANSI C (C11) that mirrors the modern PyTorch tensor API with automatic hardware acceleration, dynamic autograd computation graphs, and native memory efficiency.

---

## 🚀 Overview & Key Highlights

* **Native C11 Tensor Engine**: Contiguous n-dimensional double-precision (`double`) buffers with zero C++ runtime overhead.
* **Unified Memory & GC Safety**: Tensors are managed by Rudy's Generational Mark-and-Sweep GC (`ObjTensor`) with automatic write barriers.
* **Dynamic Autograd Integration**: Seamless gradient tracking with `requires_grad=True` and reverse-mode topological backpropagation.
* **CUDA Hardware Acceleration**: Direct dispatch to NVIDIA GPU cores with host-device memory transfers via `t.to_gpu()` and `t.to_cpu()`.
* **Zero-Dependency Persistence**: Built-in tensor serialization (`torch.save` / `torch.load`) and SafeTensors integration.

---

## 📦 API Reference

### 1. Tensor Creation & Factory Functions

```python
import torch

# Create from nested Rudy lists
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
print("Tensor x:", x)
print("Shape   :", x.shape()) # [2, 2]

# Constant initializers
zeros = torch.zeros([3, 3])
ones  = torch.ones([2, 4])
full  = torch.full([2, 2], 7.5)
eye   = torch.eye(3) # 3x3 Identity Matrix

# Random distributions
randn = torch.randn([64, 128]) # Standard normal distribution N(0, 1)
rand  = torch.rand([10, 10])   # Uniform distribution U(0, 1)

# Sequence generators
arr = torch.arange(0, 10, 2)     # [0, 2, 4, 6, 8]
lin = torch.linspace(0.0, 1.0, 5) # [0.0, 0.25, 0.5, 0.75, 1.0]
```

---

### 2. Matrix Multiplication & Linear Algebra

```python
import torch

a = torch.randn([32, 64])
b = torch.randn([64, 128])

# 2D Matrix Multiplication (GEMM)
c = torch.matmul(a, b) # Shape: [32, 128]
# or object method:
c2 = a.matmul(b)

# Batch Matrix Multiplication (BMM)
batch_a = torch.randn([8, 16, 32])
batch_b = torch.randn([8, 32, 64])
batch_c = torch.bmm(batch_a, batch_b) # Shape: [8, 16, 64]
```

---

### 3. Mathematical & Elementwise Operations

All mathematical operators support automatic differentiation and broadcasting:

```python
import torch

t = torch.tensor([1.0, 2.0, 3.0, 4.0])

# Elementary math
print("Exp   :", torch.exp(t))
print("Log   :", torch.log(t))
print("Sqrt  :", torch.sqrt(t))
print("Abs   :", torch.abs(t))
print("Pow   :", torch.pow(t, 2.0))

# Trigonometric & Activations
print("Sin    :", torch.sin(t))
print("Cos    :", torch.cos(t))
print("Tanh   :", torch.tanh(t))
print("Sigmoid:", torch.sigmoid(t))
print("ReLU   :", torch.relu(t))
print("Softmax:", torch.softmax(t, dim=-1))

# Reductions
print("Sum   :", torch.sum(t))
print("Mean  :", torch.mean(t))
print("Max   :", torch.max(t))
print("Min   :", torch.min(t))
print("Norm  :", torch.norm(t))
```

---

### 4. Tensor Shape Transformations

```python
import torch

t = torch.randn([2, 3, 4])

# Reshaping & Flattening
flat = torch.flatten(t)           # Shape: [24]
reshaped = torch.reshape(t, [6, 4]) # Shape: [6, 4]
viewed   = torch.view(t, [4, 6])    # Shape: [4, 6]

# Dimension Squeezing & Unsqueezing
t_unsqueezed = torch.unsqueeze(t, 0) # Shape: [1, 2, 3, 4]
t_squeezed   = torch.squeeze(t_unsqueezed, 0) # Shape: [2, 3, 4]

# Transposition
t_t = torch.transpose(t, 0, 1) # Shape: [3, 2, 4]
matrix = torch.randn([4, 8])
print("Matrix Transpose:", matrix.T.shape()) # [8, 4]

# Concatenation & Stacking
t1 = torch.ones([2, 3])
t2 = torch.zeros([2, 3])
cat_dim0 = torch.cat([t1, t2], dim=0) # Shape: [4, 3]
cat_dim1 = torch.cat([t1, t2], dim=1) # Shape: [2, 6]
stacked  = torch.stack([t1, t2], dim=0) # Shape: [2, 2, 3]
```

---

### 5. Hardware Acceleration (`torch.cuda`)

RudyLang queries NVIDIA GPU drivers and WebGPU backends natively:

```python
import torch

if torch.cuda.is_available():
    print("GPU Detected     :", torch.cuda.get_device_name(0))
    print("Device Count     :", torch.cuda.device_count())
    print("Memory Allocated :", torch.cuda.memory_allocated(), "bytes")

    # Transfer tensor to GPU memory
    x = torch.randn([1024, 1024])
    x_gpu = x.to_gpu() # or x.cuda()

    # Perform computation on GPU
    y_gpu = torch.randn([1024, 1024]).to_gpu()
    z_gpu = torch.matmul(x_gpu, y_gpu)

    # Bring back to CPU
    z_cpu = z_gpu.to_cpu()
    torch.cuda.empty_cache()
else:
    print("Running on CPU SIMD / AVX2 fallback.")
```

---

### 6. Persistence & Serialization

```python
import torch

model_weights = {
    'w1': torch.randn([64, 32]),
    'b1': torch.zeros([32]),
    'w2': torch.randn([32, 1])
}

# Save tensor dictionary to file
torch.save(model_weights, "checkpoint.pt")

# Load tensor dictionary
loaded = torch.load("checkpoint.pt")
print("Loaded w1 shape:", loaded['w1'].shape())
```

---

## 🔒 Safety & Memory Model

1. **GC Root Tracking**: When performing iterative tensor loops, intermediate tensors are automatically allocated through `newTensor()` and collected during Gen-0 sweep cycles.
2. **Buffer Bounds Checking**: Out-of-bounds index slicing and mismatched matrix inner dimensions (e.g. `[M, K] x [K', N]` where `K != K'`) throw descriptive runtime errors before any memory access.
3. **Thread Safety**: Tensors passed across isolated actors or threads are copied with flat memory buffers, preventing shared-memory race conditions.

---

## 🔗 See Also

* [`autograd.md`](autograd.md) — Reverse-mode automatic differentiation engine.
* [`nn.md`](nn.md) — Neural network layers, optimizers, and training pipelines.
* [`gpu.md`](gpu.md) — Tensor SIMD optimizations and GPU acceleration.
* [`gguf.md`](gguf.md) — Large Language Model on-device inference with GGUF.

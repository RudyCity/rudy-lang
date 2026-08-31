# Neural Networks & Deep Learning Framework in RudyLang

RudyLang features a comprehensive, PyTorch-aligned deep learning framework (`torch.nn`, `torch.optim`, `torch.utils.data`) written in pure C11. It provides high-level modular neural network layers, state-of-the-art optimizers, learning rate schedulers, LoRA parameter-efficient fine-tuning, SafeTensors serialization, and ASCII loss visualization.

---

## 🏗️ Architectural Overview

```
                          +-------------------------------+
                          ¦    torch.nn.Module / Sequential¦
                          +-------------------------------+
                                         ¦
           +-----------------------------+-----------------------------+
           ¦                             ¦                             ¦
   Core Layers & Activations       PEFT & 1-Bit Layers            Loss Criteria
 (Linear, Conv2d, MHA, LayerNorm) (LoRALinear, BitLinear)   (MSE, CrossEntropy, BCE)
           ¦                             ¦                             ¦
           +-----------------------------+-----------------------------+
                                         ¦
                            Dynamic Autograd Engine
                                         ¦
           +-----------------------------+-----------------------------+
           ¦                                                           ¦
   Optimizers & Schedulers                                   Data Utilities & Export
(AdamW, SGD, CosineAnnealingLR)                           (DataLoader, SafeTensors, ONNX)
```

---

## 📦 API Reference & Guide

### 1. Defining Neural Network Architectures

#### Using `nn.Sequential`
```python
import torch
import torch.nn as nn

# Construct multi-layer perceptron (MLP)
model = nn.Sequential([
    nn.Linear(16, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.GELU(),
    nn.Linear(32, 1)
])

# Forward pass with batched tensor
x = torch.randn([128, 16])
output = model(x)
print("Output Shape:", output.shape()) # [128, 1]
```

#### Transformer & Vision Layers
```python
import torch.nn as nn

# Vision: 2D Convolution & Pooling
conv = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
pool = nn.MaxPool2d(kernel_size=2, stride=2)

# Transformer Building Blocks
mha = nn.MultiheadAttention(embed_dim=256, num_heads=8)
norm = nn.LayerNorm(256)
rms_norm = nn.RMSNorm(256)
embed = nn.Embedding(num_embeddings=32000, embedding_dim=512)
```

---

### 2. Parameter-Efficient Fine-Tuning (PEFT & LoRA)

RudyLang includes built-in native support for **Low-Rank Adaptation (LoRA)** and **1-Bit Quantized Linear Layers (BitLinear)**:

```python
import torch.nn as nn

# LoRA Layer: W = W_0 + (B * A) * (alpha / rank)
# Only low-rank matrices A and B track gradients; base weights remain frozen.
lora_layer = nn.LoRALinear(in_features=512, out_features=512, rank=8, alpha=16.0)

# BitLinear Layer: 1.58-bit ternary weights {-1, 0, 1} for ultra-fast on-device inference
bit_layer = nn.BitLinear(in_features=512, out_features=512)
```

---

### 3. Loss Functions & Criteria

```python
import torch.nn as nn

mse_criterion = nn.MSELoss()
ce_criterion  = nn.CrossEntropyLoss()
bce_criterion = nn.BCELoss()
l1_criterion  = nn.L1Loss()
```

---

### 4. Optimizers & Learning Rate Schedulers

```python
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

params = model.parameters()

# 1. Choose Optimizer
optimizer = optim.AdamW(params, lr=0.01, weight_decay=1e-4)
# Also available: optim.SGD, optim.Adam, optim.RMSprop

# 2. Attach LR Scheduler
scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-4)
# Also available: lr_scheduler.StepLR, lr_scheduler.LinearLR
```

---

### 5. Dataset & Batched DataLoader

```python
import torch
from torch.utils.data import TensorDataset, DataLoader

# Prepare synthetic dataset of 10,000 samples
x_data = torch.randn([10000, 16])
y_data = torch.randn([10000, 1])

# Create Dataset & Batched DataLoader
dataset = TensorDataset(x_data, y_data)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

print("Total mini-batches per epoch:", len(dataloader))
```

---

### 6. Complete End-to-End Training Loop

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import TensorDataset, DataLoader
import plot

# 1. Dataset & DataLoader
X = torch.randn([5000, 16])
Y = torch.randn([5000, 1])
dataset = TensorDataset(X, Y)
loader = DataLoader(dataset, batch_size=256, shuffle=True)

# 2. Architecture & Criterion
model = nn.Sequential([
    nn.Linear(16, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
])
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.01)
scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

# 3. Training Loop
loss_history = []
for epoch in range(5):
    epoch_loss = 0.0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        preds = model(batch_x)
        loss = criterion(preds, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    scheduler.step()
    avg_loss = epoch_loss / len(loader)
    loss_history.append(avg_loss)
    print("Epoch", epoch + 1, "| Loss:", avg_loss, "| LR:", scheduler.get_last_lr())

# 4. Render ASCII Training Loss Curve
plot.plot_loss(loss_history, title="MLP Training Convergence")
```

---

### 7. Model Formats: SafeTensors & ONNX

```python
import safetensors
import torch.onnx

# Save and load model state with zero-copy SafeTensors
safetensors.save(model.state_dict(), "model.safetensors")
loaded_state = safetensors.load("model.safetensors")

# Export to open ONNX standard format for cross-framework deployment
sample_input = torch.randn([1, 16])
torch.onnx.export(model, sample_input, "model.onnx")
```

---

## 🔗 See Also

* [`torch.md`](torch.md) — Tensor operators, broadcasting, and factory functions.
* [`autograd.md`](autograd.md) — Reverse-mode automatic differentiation DAG.
* [`gguf.md`](gguf.md) — Large Language Model on-device inference with GGUF.
* [`psutil.md`](psutil.md) — Hardware utilization and telemetry monitoring during training.

# Reverse-Mode Automatic Differentiation Engine (Autograd) in RudyLang

RudyLang includes a native, tape-based **`autograd`** engine built into its C11 runtime. It tracks operations on tensors to construct dynamic Directed Acyclic Graphs (DAGs) and executes reverse-mode topological backpropagation.

---

## ⚡ How Rudy Autograd Works

```
[Forward Pass: Tape Recording DAG]
   x (Leaf, requires_grad=True) ---\
                                    +---> [*] ---> y ---> [+] ---> Loss
   w (Leaf, requires_grad=True) ---/                       ^
                                                           |
   b (Leaf, requires_grad=True) ---------------------------/

[Backward Pass: Reverse Topological Traversal]
   dL/dx <--- [*] <--- dL/dy <--- [+] <--- dL/dLoss (1.0)
   dL/dw <---/                      \---> dL/db
```

1. **Leaf Tensors**: Tensors initialized with `requires_grad=True` are designated as leaf nodes.
2. **Operation Graph Nodes**: Every mathematical operation (addition, matrix multiplication, activation, reduction) creates an intermediate node storing pointers to its parent tensors and the local vector-Jacobian product (VJP) derivative formula.
3. **Reverse Topological Sort**: Calling `loss.backward()` traverses the DAG in reverse topological order, accumulating gradients into each leaf tensor's `.grad` buffer.

---

## 📦 API Reference & Workflow

### 1. Basic Gradient Computation

```python
import torch

# 1. Initialize leaf tensors with gradient tracking
x = torch.tensor([[2.0, 3.0]], requires_grad=True)
w = torch.tensor([[4.0], [5.0]], requires_grad=True)
b = torch.tensor([1.0], requires_grad=True)

# 2. Forward computation graph construction
y = torch.matmul(x, w) + b # y = [[2*4 + 3*5]] + 1 = 24.0
loss = torch.sum(y)

# 3. Reverse topological backpropagation
loss.backward()

# 4. Inspect computed analytical gradients
print("x.grad:", x.grad) # [[4.0, 5.0]] (dL/dx = w^T)
print("w.grad:", w.grad) # [[2.0], [3.0]] (dL/dw = x^T)
print("b.grad:", b.grad) # [1.0]
```

---

### 2. Supported Autograd Operations

The Rudy autograd engine supports exact analytical gradients for:

| Category | Operations | Gradient Formula (VJP) |
|---|---|---|
| **Arithmetic** | `+`, `-`, `*`, `/`, `neg`, `pow` | Standard chain rule derivatives with scalar broadcasting |
| **Linear Algebra** | `matmul`, `mm`, `bmm`, `transpose` | Matrix transposition derivatives: $G_A = G \cdot B^T, G_B = A^T \cdot G$ |
| **Non-Linear Activations**| `relu`, `gelu`, `sigmoid`, `tanh`, `leaky_relu`, `softmax` | Exact activation derivatives (e.g. $\sigma(x)(1 - \sigma(x))$, $1 - \tanh^2(x)$) |
| **Reductions** | `sum`, `mean`, `norm` | Distributed gradient expansion over reduction dimensions |
| **Loss Criteria** | `mse_loss`, `cross_entropy`, `bce_loss`, `l1_loss` | Direct loss gradient formulation for neural training |
| **Deep Learning Primitives** | `conv2d`, `max_pool2d`, `avg_pool2d`, `layer_norm`, `rms_norm`, `attention`, `embedding` | Full convolutional & multi-head attention backpropagation |

---

### 3. Inference Mode (`torch.no_grad`)

When running inference, evaluation, or validation loops, disable gradient tape recording to save memory and eliminate graph construction overhead:

```python
import torch

model = torch.nn.Linear(64, 10)
x_test = torch.randn([32, 64])

# Disable autograd recording
torch.no_grad()

# Forward evaluation runs with zero graph allocation
preds = model(x_test)
print("Predictions shape:", preds.shape())
```

---

### 4. Gradient Clearing (`zero_grad`)

Gradients in Rudy autograd **accumulate** across multiple backward calls (useful for gradient accumulation in large batch training). Always reset gradients before each training iteration:

```python
import torch

# Clear gradient for a single tensor
x.zero_grad()

# Or clear all parameters in an optimizer
optimizer.zero_grad()
```

---

## 🔒 Memory Safety & Lifecycle

* **GC Integration**: Intermediate autograd graph nodes are managed under GC Gen-0 nursery. Once `.backward()` completes and tensors are no longer referenced, temporary nodes are automatically collected.
* **In-place Operations**: Modifying a tensor in-place that is required for backward computation triggers a runtime safety error, protecting the integrity of derivative calculations.

---

## 🔗 See Also

* [`torch.md`](torch.md) — PyTorch-compatible Tensor runtime and factory functions.
* [`nn.md`](nn.md) — Neural network layers, optimizers, and loss criteria.
* [`gpu.md`](gpu.md) — GPU compute acceleration and tensor operations.

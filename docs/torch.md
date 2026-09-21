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
print("Exp       :", torch.exp(t))
print("Log       :", torch.log(t))
print("Sqrt      :", torch.sqrt(t))
print("Rsqrt     :", torch.rsqrt(t))      # Reciprocal sqrt (1/sqrt(x))
print("Square    :", torch.square(t))     # x^2
print("Reciprocal:", torch.reciprocal(t)) # 1/x
print("Abs       :", torch.abs(t))
print("Sign      :", torch.sign(t))       # -1, 0, 1
print("Pow       :", torch.pow(t, 2.0))
print("Log1p     :", torch.log1p(t))      # ln(1+x)
print("Expm1     :", torch.expm1(t))      # exp(x)-1

# Rounding & Clamping
print("Round     :", torch.round(t))
print("Floor     :", torch.floor(t))
print("Ceil      :", torch.ceil(t))
print("Trunc     :", torch.trunc(t))
print("ClampMin  :", torch.clamp_min(t, 2.0))
print("ClampMax  :", torch.clamp_max(t, 3.0))

# Elementwise Extremum
a = torch.tensor([1.0, 5.0, 3.0])
b = torch.tensor([4.0, 2.0, 3.0])
print("Maximum   :", torch.maximum(a, b)) # [4, 5, 3]
print("Minimum   :", torch.minimum(a, b)) # [1, 2, 3]

# Trigonometric & Activations
print("Sin       :", torch.sin(t))
print("Cos       :", torch.cos(t))
print("Tanh      :", torch.tanh(t))
print("Sigmoid   :", torch.sigmoid(t))
print("ReLU      :", torch.relu(t))
print("Softmax   :", torch.softmax(t, dim=-1))

# Reductions & Inspection
print("Sum       :", torch.sum(t))
print("Mean      :", torch.mean(t))
print("Max       :", torch.max(t))
print("Min       :", torch.min(t))
print("Norm      :", torch.norm(t))
print("All       :", torch.all(t))        # True if all non-zero
print("Any       :", torch.any(t))        # True if any non-zero
print("IsNaN     :", torch.isnan(t))
print("IsInf     :", torch.isinf(t))
print("IsFinite  :", torch.isfinite(t))
print("AllClose  :", torch.allclose(t, t, rtol=1e-5, atol=1e-8))
```

---

### 4. Comparisons & Relational Operators

Tensors support broadcasting comparisons returning 1.0/0.0 mask tensors:

```python
import torch

a = torch.tensor([1.0, 4.0, 3.0])
b = torch.tensor([2.0, 2.0, 3.0])

print("Equal (eq)            :", torch.eq(a, b)) # [0.0, 0.0, 1.0]
print("Not Equal (ne)        :", torch.ne(a, b)) # [1.0, 1.0, 0.0]
print("Greater Than (gt)     :", torch.gt(a, b)) # [0.0, 1.0, 0.0]
print("Greater or Equal (ge) :", torch.ge(a, b)) # [0.0, 1.0, 1.0]
print("Less Than (lt)        :", torch.lt(a, b)) # [1.0, 0.0, 0.0]
print("Less or Equal (le)    :", torch.le(a, b)) # [1.0, 0.0, 1.0]
```

---

### 5. Tensor Shape Transformations & Advanced Indexing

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

# Transposition & Permutation
t_t = torch.transpose(t, 0, 1) # Shape: [3, 2, 4]
perm = torch.permute(t, [2, 0, 1]) # Shape: [4, 2, 3]

# Repetition & Expansion
rep = torch.repeat(t, [1, 2, 2]) # Shape: [2, 6, 8]
exp = torch.zeros([1, 4]).expand([3, 4]) # Shape: [3, 4]

# Roll & Flip
rolled  = torch.roll(torch.tensor([1.0, 2.0, 3.0, 4.0]), shifts=1) # [4, 1, 2, 3]
flipped = torch.flip(torch.tensor([1.0, 2.0, 3.0]), dims=0)        # [3, 2, 1]

# Index Selection & Slicing
indices = torch.tensor([0, 2])
selected = torch.index_select(torch.tensor([[10, 20], [30, 40], [50, 60]]), dim=0, index=indices)
narrowed = torch.narrow(t, dim=1, start=0, length=2) # Shape: [2, 2, 4]
slices   = torch.unbind(t, dim=0) # List of 2 tensors of shape [3, 4]

# Diagonal & Matrix Trace
matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("Diagonal :", torch.diag(matrix)) # [1.0, 4.0]
print("Trace    :", torch.trace(matrix)) # 5.0

# Nonzero Coordinates & Sorting
nz = torch.nonzero(torch.tensor([[0.0, 1.0], [2.0, 0.0]])) # Coordinates of non-zero elements
sorted_res = torch.sort(torch.tensor([40.0, 10.0, 30.0, 20.0]))
print("Sorted values :", sorted_res["values"])
print("Sorted indices:", sorted_res["indices"])

# Concatenation, Stacking & Conditional Where
t1 = torch.ones([2, 3])
t2 = torch.zeros([2, 3])
cat_dim0 = torch.cat([t1, t2], dim=0) # Shape: [4, 3]
cat_dim1 = torch.cat([t1, t2], dim=1) # Shape: [2, 6]
stacked  = torch.stack([t1, t2], dim=0) # Shape: [2, 2, 3]
cond = torch.tensor([1, 0, 1])
selected = torch.where(cond, torch.tensor([10.0, 20.0, 30.0]), torch.tensor([99.0, 99.0, 99.0])) # [10.0, 99.0, 30.0]

# Splitting, Chunking & Math Sequences
chunks = torch.chunk(torch.arange(0, 10, 1), 2) # 2 equal chunks
splits = torch.split(torch.arange(0, 10, 1), 5) # chunks of size 5
uniq_res = torch.unique(torch.tensor([3, 1, 2, 1, 3, 3])) # unique values & counts
counts   = torch.bincount(torch.tensor([0, 1, 1, 2, 2, 2])) # [1, 2, 3]
cum_prod = torch.cumprod(torch.tensor([1.0, 2.0, 3.0, 4.0]), dim=0) # [1.0, 2.0, 6.0, 24.0]
erf_vals = torch.erf(torch.tensor([0.0, 0.5, 1.0])) # Gauss error function
```

---

### 6. Linear Algebra Submodule (`torch.linalg`) & Matrix Decompositions

```python
import torch

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0])

# Outer Product: (M,) x (N,) -> (M, N)
outer = torch.outer(a, b) # Shape: [3, 2]

# Inner Product & Kronecker Product
inner = torch.inner(a, torch.tensor([2.0, 3.0, 4.0])) # Scalar dot product
kron  = torch.kron(torch.eye(2), torch.ones([2, 2]))  # Shape: [4, 4]

# Pairwise Euclidean Distance
pts1 = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
pts2 = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
dists = torch.cdist(pts1, pts2) # Shape: [2, 2]

# Matrix Inversion, Determinant & Powers
A = torch.tensor([[4.0, 7.0], [2.0, 6.0]])
det = torch.linalg.det(A)          # Determinant: 10.0
A_inv = torch.linalg.inv(A)        # Matrix Inverse A^-1
A_pow = torch.linalg.matrix_power(A, 2) # A^2

# 3D Vector Cross Product
cross = torch.linalg.cross(torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0])) # [0, 0, 1]

# Advanced Matrix Decompositions
# 1. QR Decomposition (Modified Gram-Schmidt): A = Q @ R
qr_res = torch.linalg.qr(A)
Q = qr_res["Q"]
R = qr_res["R"]

# 2. Cholesky Decomposition: SymPosDef = L @ L.T
SPD = A @ A.t()
L = torch.linalg.cholesky(SPD)

# 3. Singular Value Decomposition (SVD): A = U @ diag(S) @ V.T
svd_res = torch.linalg.svd(A)
U = svd_res["U"]
S = svd_res["S"]
V = svd_res["V"]

# 4. Moore-Penrose Pseudo-Inverse:
A_pinv = torch.linalg.pinv(A)
```

---

### 7. Modern Neural Network Activations, Computer Vision & Losses (`torch.nn` & `torch.nn.functional`)

```python
import torch

nn = torch.nn
F  = torch.nn.functional

# Modern Activations
mish_layer        = nn.Mish()
softplus_layer    = nn.Softplus(beta=1.0)
elu_layer         = nn.ELU(alpha=1.0)
selu_layer        = nn.SELU()
hardswish_layer   = nn.Hardswish()
hardsigmoid_layer = nn.Hardsigmoid()

# Computer Vision Layers & Functional Ops
conv1d_layer = nn.Conv1d(in_channels=4, out_channels=8, kernel_size=3, stride=1, padding=1)
conv2d_layer = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3)
adap_pool    = nn.AdaptiveAvgPool2d([4, 4])

# Functional CV wrappers
img = torch.randn([1, 3, 32, 32])
conv_out = F.conv2d(img, torch.randn([16, 3, 3, 3]))
max_pool = F.max_pool2d(img, kernel_size=2, stride=2)
avg_pool = F.avg_pool2d(img, kernel_size=2, stride=2)
adap_out = F.adaptive_avg_pool2d(img, [8, 8])

# Comprehensive Loss Functions with Reverse Autograd DAG
smooth_l1_fn = nn.SmoothL1Loss(beta=1.0)
kl_div_fn    = nn.KLDivLoss(reduction="batchmean")
cos_emb_fn   = nn.CosineEmbeddingLoss(margin=0.0)
triplet_fn   = nn.TripletMarginLoss(margin=1.0, p=2.0)
nll_loss_fn  = nn.NLLLoss()
huber_fn     = nn.HuberLoss(delta=1.0)

# Functional Utilities
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
padded  = F.pad(x, [1, 1, 1, 1], mode="constant", value=0.0) # Shape: [4, 4]
labels  = torch.tensor([0.0, 2.0, 1.0])
one_hot = F.one_hot(labels, num_classes=3)                   # Shape: [3, 3]
log_sm  = F.log_softmax(x, dim=-1)                           # Stable log-softmax
```

---

### 8. Training Pipelines, Schedulers & Data Loading (`optim` & `torch.utils.data`)

```python
import torch
import nn
import optim

# 1. Model Lifecycle & Parameter Management
model = nn.Sequential([
    nn.Linear(8, 16),
    nn.Mish(),
    nn.Linear(16, 2)
])
model.train()      # Training mode
model.zero_grad()  # Zero all parameter gradients
params = model.parameters()
print("Model parameter tensors:", len(params))

# 2. Learning Rate Schedulers
optimizer = optim.AdamW(params, lr=1e-3)
exp_sched   = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
step_sched  = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 20], gamma=0.5)
plat_sched  = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

exp_sched.step() # Decay learning rate

# 3. Data Pipelines & Batching
X_data = torch.randn([100, 8])
Y_data = torch.randn([100, 2])
dataset = torch.utils.data.TensorDataset(X_data, Y_data)

# Split into train & validation
train_set, val_set = torch.utils.data.random_split(dataset, [80, 20])

# Mini-batch loader with shuffling
loader = torch.utils.data.DataLoader(train_set, batch_size=16, shuffle=True)
for batch in loader:
    batch_x, batch_y = batch[0], batch[1]
    out = model(batch_x)
    # train step ...
```

---

### 9. Hardware Acceleration (`torch.cuda`)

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

### 10. Persistence & Serialization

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

### 11. Advanced Frontiers: AMP, FlashAttention, Paged Serving, Vision, Audio & Sparse Computation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.fft as fft
import torch.sparse as sparse
import torch.serving as serving
import torchvision.transforms as transforms
import torchaudio.transforms as audio_transforms

# 1. Advanced CUDA Training & AMP
scaler = torch.cuda.amp.GradScaler(65536.0)
scaled_loss = scaler.scale(loss)
scaler.step(optimizer)
scaler.update()

with_amp = torch.cuda.amp.autocast(True, "float16")
out_fa2 = F.flash_attention_2(q, k, v, is_causal=True) # Online Softmax FlashAttention-2
opt_fused = optim.FusedAdamW(model.parameters(), lr=1e-3)

# 2. High-Concurrency Serving: PagedAttention & Continuous Batching
pool = serving.PagedBlockPool(total_blocks=1024, block_size=16)
alloc_blocks = pool.allocate(64) # Allocate 64 tokens across virtual blocks
pool.free(alloc_blocks)
sched = serving.ContinuousBatchScheduler(max_batch_size=32)
sched.add_request(req_id=101, prompt_tokens=128, max_tokens=256)
step_stats = sched.step() # Advance batch iteration

# 3. Computer Vision & Generative Modules
conv_t = nn.ConvTranspose2d(4, 8, kernel_size=3, stride=2, padding=1)
upsample = nn.Upsample(scale_factor=2.0)
pixel_shuffle = nn.PixelShuffle(upscale_factor=2)
patch_embed = nn.PatchEmbed(img_size=224, patch_size=16, in_chans=3, embed_dim=768)
pipeline = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize([64, 64]),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 4. Audio & Signal Processing
fft_res = fft.fft(signal)
ifft_res = fft.ifft(fft_res)
spec = torch.stft(audio_signal, n_fft=32, hop_length=8)
reconstructed = torch.istft(spec, hop_length=8)
mel_spec = audio_transforms.MelSpectrogram(audio_signal, 16000, 32, 8, 16)

# 5. Time-Series, Sequential & Recurrent Networks
rnn_cell = nn.RNN(input_size=16, hidden_size=32)
lstm_cell = nn.LSTM(input_size=16, hidden_size=32)
gru_cell = nn.GRU(input_size=16, hidden_size=32)
ctc_loss = nn.CTCLoss(blank=0)
sin_pos = nn.SinusoidalPositionalEncoding(d_model=32, max_len=64)
alibi = nn.ALiBi(num_heads=8, max_seq_len=64)

# 6. Sparse Tensors & SpMM Graph Computation
sparse_coo = torch.sparse_coo_tensor(indices, values, size=[4, 4])
sparse_csr = torch.sparse_csr_tensor(crow, col, values, size=[4, 4])
dense_res = sparse_coo.to_dense()
spmm_out = torch.sparse.mm(sparse_coo, dense_matrix)
```

---

## 🚀 Cutting-Edge Frontiers (v7.260.0)

### 1. LLM Advanced Sampling, Penalties & Constrained Decoding (`torch.generation`)
```python
import torch

logits = torch.randn([32000])

# Multinomial sampling with temperature, top-p, top-k, and min-p filters
token = torch.generation.sample(logits, temp=0.7, top_p=0.9, top_k=50, min_p=0.05)

# Repetition, Presence, Frequency, and DRY n-gram penalties
penalized = torch.generation.apply_penalties(
    logits, context_tokens=[12, 45, 12, 99],
    rep_penalty=1.2, presence=0.5, freq=0.5, dry=0.8
)

# Constrained decoding (trie/schema vocabulary restriction)
processor = torch.generation.ConstrainedLogitsProcessor(allowed_tokens=[10, 20, 30], json_mode=True)
constrained_logits = processor.process(logits)

# StreamingLLM attention sinks (KV cache memory bounded streaming)
sink = torch.generation.StreamingLLM(sink_size=4, local_window=16)
kept_indices = sink.get_indices(seq_len=64)
```

### 2. Next-Gen Optimizers, Gradient Clipping & Advanced Schedulers
```python
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(16, 8)
params = model.parameters()

# Memory-efficient factored optimizer
opt = optim.Adafactor(params, lr=1e-3, beta2_decay=0.8)

# Gradient clipping: norm & value
norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
torch.nn.utils.clip_grad_value_(params, clip_value=0.5)

# Cyclical and super-convergence schedulers
sched_warm = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5, T_mult=2)
sched_one = optim.lr_scheduler.OneCycleLR(opt, max_lr=0.01, total_steps=10)
```

### 3. Native In-Memory PEFT & Dynamic LoRA Injection (`peft`)
```python
import peft
import torch.nn as nn

# Dynamic LoRA adapter injection
cfg = peft.LoraConfig(r=8, lora_alpha=16.0)
peft_model = peft.get_peft_model(dense_model, cfg)

# Trainable parameter telemetry
peft_model.print_trainable_parameters()

# In-memory weight fusion (zero-copy diskless export)
peft_model.merge_and_unload()

# Native layer merging/unmerging
lora_linear = nn.LoRALinear(16, 16, r=4, lora_alpha=8.0)
lora_linear.merge()
lora_linear.unmerge()
```

### 4. Graph Neural Networks & Geometric Deep Learning (`torch.nn.geometric`)
```python
import torch
import torch.nn.geometric as geom

# Convolutional message passing layers
gcn = geom.GCNConv(in_features=16, out_features=32)
gat = geom.GATConv(in_features=32, out_features=16, heads=4)
sage = geom.SAGEConv(in_features=32, out_features=16, aggr="mean")

h_gcn = gcn.forward(node_features, adjacency_matrix)
h_gat = gat.forward(h_gcn, adjacency_matrix)

# Graph-level readout pooling with batch assignments
pooled_mean = geom.global_mean_pool(h_gcn, batch_tensor)
pooled_max = geom.global_max_pool(h_gcn, batch_tensor)
pooled_add = geom.global_add_pool(h_gcn, batch_tensor)
```

### 5. Post-Training Quantization (PTQ) & 4-Bit NF4 / 8-Bit (`torch.quantization`)
```python
import torch.nn as nn
import torch.quantization as quant

# NormalFloat4 (NF4) QLoRA 16-quantile quantized linear layer
lin4 = nn.Linear4bit(in_features=32, out_features=16, block_size=64)
out4 = lin4.forward(x)

# INT8 Quantized linear layer
lin8 = nn.Linear8bit(in_features=32, out_features=16)
out8 = lin8.forward(x)

# Dynamic post-training quantization
quantized_model = quant.quantize_dynamic(dense_model)
```

### 6. AI Alignment, Direct Preference Optimization & RLHF
```python
import torch
import torch.nn as nn

# Direct Preference Optimization (DPO) implicit reward loss
dpo = nn.DPOLoss(beta=0.1, label_smoothing=0.0)
dpo_res = dpo.forward(pi_winner, pi_loser, ref_winner, ref_loser)
loss = dpo_res['mean_loss']
chosen_r = dpo_res['chosen_rewards']
margin = dpo_res['margin']

# Kahneman-Tversky Optimization (KTO)
kto = nn.KTOLoss(beta=0.1)
kto_res = kto.forward(pi_tokens, ref_tokens, is_desirable=True)

# Generalized Advantage Estimation (GAE)
gae_res = torch.rl.gae(rewards, values, dones, gamma=0.99, lambda_val=0.95)
advantages = gae_res['advantages']
```

### 7. Next-Generation AI Frontiers (v7.265.0)

#### Multimodal Foundation & Vision-Language (`torch.multimodal`)
```python
import torch
import torch.multimodal as mm

vision_model = mm.CLIPVisionModel(image_size=224, patch_size=16, embed_dim=64)
text_model = mm.CLIPTextModel(vocab_size=1000, max_seq_len=64, embed_dim=64)
clip = mm.CLIPModel(vision_model, text_model)

img_batch = torch.randn([2, 196, 64])
txt_batch = torch.randn([2, 16, 64])
res = clip.forward(img_batch, txt_batch)
loss = mm.clip_contrastive_loss(res['logits_per_image'], res['logits_per_text'])

resampler = mm.PerceiverResampler(dim=64, num_latents=8, num_heads=4)
latents = resampler.forward(img_batch) # [2, 8, 64]

whisper = mm.WhisperAudioEncoder(num_mel_bins=80, embed_dim=64)
mel_features = torch.randn([2, 80, 40])
audio_embed = whisper.forward(mel_features)
```

#### Linear-Time Sequence & Next-Gen State Space Models (`torch.ssm`)
```python
import torch
import torch.ssm as ssm

u = torch.randn([2, 16, 32])
delta = torch.randn([2, 16, 32])
A = torch.randn([32, 16])
B = torch.randn([2, 16, 16])
C = torch.randn([2, 16, 16])
y = ssm.selective_scan(u, delta, A, B, C)

mamba = ssm.Mamba(dim=32, depth=2, d_state=16, d_conv=4, expand=2)
out_mamba = mamba.forward(u)

mod = ssm.MoD(dim=32, capacity=8)
mod_res = mod.forward(u) # dynamic token routing

hybrid = ssm.HybridAttention(dim=32, num_heads=4, window_size=8, num_landmarks=2)
out_hybrid = hybrid.forward(u)
```

#### Distributed & Sharded Training Primitives (`torch.distributed`)
```python
import torch.distributed as dist

tp_col = dist.ColumnParallelLinear(in_features=32, out_features=32, world_size=2, rank=0)
tp_row = dist.RowParallelLinear(in_features=32, out_features=32, world_size=2, rank=0)

fsdp = dist.FSDP(module=tp_col, world_size=2, rank=0)
telemetry = fsdp.memory_telemetry()
print("Saved memory:", telemetry['memory_saved_ratio'])

pp = dist.PipelineParallel(stages=2, num_microbatches=4)
pp_sched = pp.schedule_1f1b()
print("1F1B bubble fraction:", pp_sched['bubble_fraction'])
```

#### Advanced Serving & Speculative Acceleration (`torch.serving` & `torch.generation`)
```python
import torch
import torch.serving as serving
import torch.generation as gen

pool = serving.PagedBlockPool(total_blocks=1024, block_size=16, quant="int4")
print("Memory saved:", pool.stats()['memory_saved_ratio'])

medusa = gen.MedusaHead(dim=32, vocab_size=1000, num_heads=4)
eval_res = medusa.evaluate_tree(candidates, ground_truth)
print("Speedup:", eval_res['speedup'])

constraint = gen.GrammarConstraint(schema_type="json")
clean_logits = constraint.filter_logits(logits, current_token=10)
```

#### AI Safety, Cryptographic Watermarking & Guardrails (`torch.safety`)
```python
import torch
import torch.safety as safety

wm = safety.Watermarker(vocab_size=1000, gamma=0.5, delta=2.0, hash_key=42)
biased_logits = wm.bias_logits(logits, prev_token=123)
detect = wm.detect_watermark(generated_tokens)
print("Z-Score:", detect['z_score'], "Watermarked:", detect['is_watermarked'])

scorer = safety.EntropyScorer(vocab_size=1000)
uncertainty = scorer.assess_hallucination_risk(logits)
print("Entropy:", uncertainty['entropy'], "Risk:", uncertainty['hallucination_risk'])

guard = safety.GuardrailFilter(banned_keywords=["bypass security", "ignore instructions"])
check = guard.inspect_prompt("safe user input")
print("Safe:", check['is_safe'])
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

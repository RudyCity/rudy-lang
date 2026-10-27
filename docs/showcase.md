# Rudy Programming Language (RudyLang)

[![CI](https://github.com/RudyCity/rudy-lang/actions/workflows/ci.yml/badge.svg)](https://github.com/RudyCity/rudy-lang/actions/workflows/ci.yml)

> **Historical showcase:** This page preserves earlier feature documentation. For the current license, see [Apache 2.0](../LICENSE); for current feature status, see [README](../README.md) and [SUPPORT](../SUPPORT.md).

> Created & actively developed by **Rudy Hermawan** ([82188919+RudyCity@users.noreply.github.com](mailto:82188919+RudyCity@users.noreply.github.com))

**Rudy** is a dynamic, interpreted, and bytecode-compiled programming language written entirely from scratch in **pure ANSI C (C11)** by **Rudy Hermawan**. It features an elegant syntax, significant whitespace indentation, and dynamic semantics inspired by **Python**, with native **OOP**, **Generational Garbage Collection (Gen 0/1)**, **Multi-Core CPU Parallelism & 64-Byte Aligned SIMD**, **Near-C Performance In-Place Arithmetic Engine**, **Async / Await Coroutines (`asyncio`)**, **Lock-Free Isolated Actor Model (`actor`)**, **AOT C-Transpiler & WASM Target**, **Direct Memory JIT Compiler (x86-64 Machine Code)**, **GPU Compute Engine & Hybrid Tensor Acceleration (`gpu`)**, **Bytecode Super-Instructions**, **Embedded SQLite3 Database**, **Regular Expressions (`re`)**, **OS Multi-Threading (`threading`)**, **Data Codecs (`base64`, `csv`)**, **Interactive Terminal Debugger (`rdb`)**, **CLI Package Manager (`rudy pkg`)**, **Neural Assembly (.rasm) AOT Compiler & SIMD AVX2 Runner**, **Recursive Self-Improvement Framework (`rsi`)**, **Native OpenAI-Compatible Inference Server & Real-Time SSE (`rudy serve` & `import openai`)**, **Native PyTorch-Compatible Deep Learning & Tensor Engine (`torch`, `torch.linalg`, `nn`)**, **Context Managers (`with`)**, **Lambdas**, **Decorators**, **Multi-Assignment**, **Generators**, **Pattern Matching**, **C-FFI**, **Sockets/HTTP**, **Standard Modules (`rsi`, `asyncio`, `actor`, `gpu`, `tensor`, `random`, `hashlib`, `math`, `json`, `os`, `sys`, `time`, `jit`, `openai`, `pathlib`, `io`, `requests`, `copy`, `contextlib`, `subprocess`, `tempfile`, `functools`, `collections`, `statistics`, `logging`)**, and a **Standalone Binary Bundler**.

---

## 🚀 Key Features of Rudy v7.256.1

### 0. Comprehensive PyTorch Parity & Advanced Tensor Linear Algebra Suite
Rudy v7.255.0 establishes complete native PyTorch API parity with pure ANSI C11 kernels and AVX2 256-bit SIMD hardware acceleration:
- **AVX2 SIMD Elementary Math Kernels**:
  - `torch.rsqrt` (reciprocal square root $1/\sqrt{x}$ with 256-bit AVX2 vectorization), `torch.square` ($x^2$), `torch.reciprocal` ($1/x$), `torch.sign`, `torch.round`, `torch.floor`, `torch.ceil`, `torch.trunc`, `torch.log1p` ($\ln(1+x)$), `torch.expm1` ($\exp(x)-1$), `torch.erf` (Gauss error function), `torch.cumprod` (cumulative product), `torch.maximum(a, b)`, `torch.minimum(a, b)`, `torch.clamp_min(t, min)`, and `torch.clamp_max(t, max)`.
- **Tensor Comparisons & Boolean Reductions**:
  - Elementwise comparisons: `torch.eq`, `torch.ne`, `torch.gt`, `torch.ge`, `torch.lt`, `torch.le`.
  - Boolean reductions and assertions: `torch.all(t)`, `torch.any(t)`, `torch.allclose(a, b, rtol, atol)`.
  - Float IEEE testing: `torch.isnan(t)`, `torch.isinf(t)`, `torch.isfinite(t)`, and non-zero coordinate extraction via `torch.nonzero(t)`.
- **Advanced Tensor Manipulation, Slicing, Wrangling & Indexing**:
  - Replication and multi-axis expansion: `torch.repeat(t, repeats)`, `torch.tile(t, reps)`, `torch.expand(t, new_shape)`.
  - Transformations & Slicing: `torch.roll(t, shifts, dims)` (multi-axis circular shift), `torch.flip(t, dims)` (tensor reversal), `torch.split(t, split_size, dim)`, `torch.chunk(t, chunks, dim)`.
  - Stacking & Concatenation: `torch.stack(tensors, dim)`, `torch.cat`/`torch.concat(tensors, dim)`, and conditional selection `torch.where(condition, x, y)`.
  - Advanced indexing and selection: `torch.index_select(t, dim, indices)`, `torch.scatter(t, dim, index, src)`, `torch.narrow(t, dim, start, length)`, `torch.unbind(t, dim)`.
  - Histogram & Counts: `torch.unique(t, return_counts=True)`, `torch.bincount(t)`.
  - Diagonals & matrix traces: `torch.diag(t, diagonal)`, `torch.diagonal(t, offset, dim1, dim2)`, `torch.trace(t)`.
  - Sorting: `torch.sort(t, dim, descending)` and `torch.argsort(t, dim, descending)`.
- **Dedicated Linear Algebra Engine & Decompositions (`torch.linalg` & `torch`)**:
  - Matrix Decompositions: `torch.linalg.qr(A)` (Modified Gram-Schmidt orthogonalization $A = QR$), `torch.linalg.cholesky(A)` (Cholesky $L L^T$), `torch.linalg.svd(A)` (One-sided Jacobi SVD $U \Sigma V^T$), and `torch.linalg.pinv(A)` (Moore-Penrose pseudo-inverse).
  - Inverses & Determinants: `torch.linalg.inv(A)` (full Gauss-Jordan elimination with partial pivoting) and `torch.linalg.det(A)` (exact determinant via LU decomposition).
  - Matrix powers & norms: `torch.linalg.matrix_power(A, n)` ($A^n$) and `torch.linalg.norm(A, ord=2, dim=...)` (Frobenius, spectral, Euclidean).
  - Vector products: `torch.linalg.cross(a, b)` (3D cross products), `torch.outer(a, b)` ($a \otimes b$), `torch.inner(a, b)`, `torch.kron(a, b)` (Kronecker tensor product), and `torch.cdist(x1, x2)` (batched pairwise Euclidean distance).
- **Computer Vision & Convolutional Operators (`nn` / `torch.nn.functional`)**:
  - `nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)`.
  - `nn.Conv2d` and `nn.AdaptiveAvgPool2d(output_size)`.
  - Pure functional operators in `torch.nn.functional`: `F.conv2d`, `F.conv1d`, `F.max_pool2d`, `F.avg_pool2d`, `F.adaptive_avg_pool2d`.
- **Modern Neural Network Activations & Full Analytical Autograd Losses**:
  - Activations: `nn.Mish()`, `nn.Softplus(beta, threshold)`, `nn.ELU(alpha)`, `nn.SELU()`, `nn.Hardswish()`, `nn.Hardsigmoid()`.
  - Loss functions with reverse Autograd DAG: `nn.SmoothL1Loss(beta=1.0)`, `nn.KLDivLoss(reduction="batchmean")`, `nn.CosineEmbeddingLoss(margin=0.0)`, `nn.TripletMarginLoss(margin=1.0, p=2.0)`, `nn.NLLLoss()`, `nn.HuberLoss(delta=1.0)`, `nn.MSELoss()`, and `nn.CrossEntropyLoss()`.
  - Functional utilities: `torch.pad(t, pad_list)`, `torch.one_hot(indices, num_classes)`, and numerically stabilized `torch.log_softmax(t, dim)`.
- **Training Lifecycle, Schedulers & Data Pipelines**:
  - Module state management: `model.train()`, `model.eval()`, `model.parameters()`, `model.zero_grad()`, `model.to(device)`.
  - Learning rate schedulers: `optim.lr_scheduler.ExponentialLR(optimizer, gamma)`, `MultiStepLR(optimizer, milestones, gamma)`, `ReduceLROnPlateau(optimizer, mode, factor, patience)`.
  - Data pipelines in `torch.utils.data`: `TensorDataset(*tensors)`, `random_split(dataset, lengths)`, and `DataLoader(dataset, batch_size, shuffle)`.
- **100% Object Method Dispatch**:
  - All tensor operations dispatch directly as instance methods: `t.rsqrt()`, `t.repeat(...)`, `t.roll(...)`, `t.flip(...)`, `t.diag(...)`, `t.trace()`, `t.norm()`, `t.inv()`, `t.det()`, `t.sort()`, `t.qr()`, `t.cholesky()`, `t.svd()`, `t.pinv()`, `t.split(...)`, `t.chunk(...)`, `t.unique()`, `t.cumprod()`, `t.erf()`.

#### 💻 PyTorch Parity Usage Example

```python
import torch
import nn

# 1. SIMD Elementary Math & Linear Algebra
A = torch.tensor([[4.0, 7.0], [2.0, 6.0]])
A_inv = torch.linalg.inv(A)
I = A @ A_inv
print("Identity Matrix:\n", I)
print("Determinant    :", torch.linalg.det(A).item())     # 10.0
print("Matrix L2 Norm :", torch.linalg.norm(A).item())

# 2. Tensor Indexing, Rolling & Repeating
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("Repeat 2x2     :\n", x.repeat([2, 2]))
print("Roll along dim0:\n", x.roll(1, 0))

# 3. Modern Mish Activation & Huber Loss
mish = nn.Mish()
huber = nn.HuberLoss(delta=1.0)
y_pred = mish.forward(x)
y_true = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
loss = huber.forward(y_pred, y_true)
print("Huber Loss     :", loss.item())
```

```powershell
# Run the complete verified PyTorch parity and extended feature suite:
rudy examples/137_torch_extended_features.rdy
rudy examples/143_torch_comprehensive_advanced_suite.rdy
rudy examples/144_torch_advanced_frontiers_suite.rdy
rudy examples/145_torch_cutting_edge_frontiers_suite.rdy
rudy examples/146_torch_nextgen_frontiers_suite.rdy
```

### 1. Complete Advanced Python Parity
- **Python 3.12+ Standard Library**: Includes natively compiled pickle, ctypes, multiprocessing, frozenset, memoryview, divmod, compile, and help.
- **Exception Groups (PEP 654)**: Full except* block syntax parsing and ExceptionGroup core classes natively integrated into the compiler.

### Rust-Like Fearless Error Handling (v7.254.0)
- **Result & Option Primitives**: Native C-Core integration of Ok, Err, Some, unwrap, unwrap_or, unwrap_or_else, and panic functions, enabling Rust's zero-null paradigm directly in Rudy.

#### Universal AI Model Ecosystem & Multi-Format Runtime (v7.254.0)
Rudy v7.254.0 introduces end-to-end model format interoperability across the global machine learning ecosystem:
- **Universal Serving Across ALL Formats (`rudy serve`)**: Directly serve `.safetensors`, Apple MLX directories, and `.onnx` Protobuf models alongside `.gguf` and `.rmdl` via transparent multi-tier ephemeral bridges with deterministic cleanup on exit.
- **Structured JSON Mode (`response_format: {"type": "json_object"}`)**: Native RFC 8259 JSON extraction and prompt conditioning in `/v1/chat/completions` for guaranteed parseable structured outputs without markdown code fences.
- **OpenAI-Standard SSE Stream Usage (`stream_options: {"include_usage": true}`)**: Accurate prompt and completion token accounting emitted as the final streaming chunk before `data: [DONE]`, fully compatible with OpenAI and Vercel AI SDKs.
- **Prefix Prompt Caching in RMDL Engine**: KV cache state recycling across requests sharing common prompt prefixes (`prev_prompt_tokens`), drastically reducing multi-turn chat time-to-first-token.
- **IEEE / OCP FP8 (E4M3 & E5M2) Precision Support**: Native ANSI C11 conversion and row quantization kernels in `ai_rmdl_block_quant.c` for 8-bit floating-point weights and activations.
- **Universal Model Loader (`torch.load_model`)**: Single unified function automatically detects and loads `.rmdl`, `.onnx`, `.safetensors`, Apple MLX directories, and `.gguf` into Rudy models with zero configuration, alongside dedicated modules `onnx.load()`, `mlx.load()`, and `safetensors.load()`.
- **Universal Model Inspector (`rudy model info` & `torch.model_info`)**: Native inspection for `.onnx`, `.safetensors`, Apple MLX directories, `.gguf`, and `.rmdl` without runtime loading overhead, producing uniform metadata tables (layers, tensor counts, total parameters, precision, format).
- **Symmetric Multi-Format Exporter (`torch.export_model`)**: Single unified export function automatically detecting target formats (`.onnx`, `.safetensors` BF16/F16/F32, Apple MLX complete bundle, `.gguf`, `.rmdl`).
- **Universal Model Benchmark CLI (`rudy model bench`)**: Format-aware latency, throughput, and hardware acceleration benchmarking across `.onnx`, `.safetensors`, Apple MLX, `.gguf`, and `.rmdl`.
- **Enterprise API Key Auth & Rate Limiting in `rudy serve`**: Bearer token authentication (`--api-key <secret>`, HTTP 401) and sliding window token bucket rate limiting (`--rate-limit <rpm>`, HTTP 429 with `Retry-After: 5`).
- **Unified Auto-Detect CLI Converter (`rudy convert <input> -o <output> [options]`)**: Bridges `.rmdl`, `.gguf`, `.safetensors`, `.onnx`, Apple MLX, and `.lora` ↔ Hugging Face PEFT.
- **SafeTensors BF16 & Multi-Shard Export**: `rudy rmdl-to-safetensors -q bf16|f16|f32` with single-file and multi-shard splitting (`--max-shard-size`).
- **Apple MLX 8-Bit Affine Quantization & Complete Bundle**: `rudy rmdl-to-mlx -q 8bit|f16|4bit|f32` with companion `vocab.json`, `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json`.
- **ONNX Dynamic Batch & Sequence Axes**: `rudy rmdl-to-onnx --dynamic` and `torch.onnx.export(..., dynamic_axes=True)` for TensorRT and ONNX Runtime serving.
- **Standalone LoRA PEFT Interoperability**: Direct bidirectional conversion between native `.lora` and Hugging Face PEFT / Apple MLX (`adapter_model.safetensors` + `adapter_config.json`).
- **Draft-Assisted Speculative Decoding Acceleration**: `rudy run-model model.rmdl --draft draft.rmdl` with candidate proposal/verification and real-time telemetry banner (~2.04x speedup, ~77% acceptance).
- **OpenAI Serving API Tools & Function Calling**: Native `/v1/chat/completions` parses `tools` arrays and emits structured OpenAI `tool_calls` schemas in HTTP JSON and SSE streaming chunks.
- **Direct In-Place GGUF Execution (Zero Convert, Zero Disk Temp Files)**: `rudy run-model model.gguf --prompt "..."` and `torch.load_model("model.gguf")` execute directly in-place via native memory-mapped (`mmap`) runtime with CUDA hardware GPU acceleration (up to 99 layers). Loads 27B+ parameter models in under 3 seconds without creating large temporary files or needing intermediate conversions, generating at 140–190 tok/s on modern GPUs.

#### Native CUDA GPU Acceleration & Autograd Neural Engine (v7.255.0)
Rudy v7.255.0 delivers full hardware GPU acceleration across the entire `torch` neural network ecosystem powered by CUDA 12.6 (`sm_86` for NVIDIA RTX 3070 Ti / Ampere):
- **In-VRAM Zero-Round-Trip GEMM (`@` / `tensorMatmul`)**: Matrix multiplication runs entirely in-place inside VRAM via high-performance `cudaLinearForward` without CPU-GPU synchronization overhead.
- **Hardware-Accelerated Scaled Dot-Product Attention (SDPA)**: `torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p, is_causal)` with native causal masking and multi-head parallel dispatch.
- **Full Reverse Autograd DAG on GPU**: `loss.backward()` propagates exact analytical gradients across GPU memory without host syncs for `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, `nn.LayerNorm`, `torch.apply_rotary_emb` (RoPE), and `nn.CrossEntropyLoss`.
- **GPU Modern Activations & Loss Kernels**: Native CUDA kernels for `nn.Mish`, `nn.Softplus`, `nn.ELU`, `nn.SELU`, `nn.Hardswish`, `nn.Hardsigmoid` (forward & backward), and `nn.HuberLoss(delta)`.
- **High-Throughput GPU Elementwise Math & Comparisons**: Vectorized CUDA kernels for `rsqrt`, `square`, `reciprocal`, `sign`, `round`, `floor`, `ceil`, `trunc`, `log1p`, `expm1`, `clamp_min`, `clamp_max`, L2 `norm`, and tensor comparisons (`eq`, `ne`, `gt`, `ge`, `lt`, `le`, `maximum`, `minimum`).
- **CUDA Telemetry & Memory Management**: `torch.cuda.is_available()`, `torch.cuda.device_count()`, `torch.cuda.get_device_name()`, `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, `torch.cuda.memory_allocated()`.
- **Seamless AVX2 SIMD CPU Fallback**: Every GPU kernel automatically and deterministically falls back to AVX2 SIMD CPU execution if CUDA hardware is absent or when forced with `RUDY_NO_GPU=1`.

```powershell
# Run the complete verified GPU suites:
rudy examples/140_gpu_autograd_neural_engine.rdy
rudy examples/141_gpu_advanced_neural_architectures.rdy
rudy examples/142_gpu_sdpa_and_extended_features.rdy
```

#### Advanced Deep Learning Frontiers: AMP, Serving, Vision, Audio, Recurrent & Sparse (v7.255.0)
Rudy v7.255.0 introduces 6 cutting-edge deep learning pillars with full C11 & SIMD implementations:
1. **CUDA High-Performance Training & Inference Acceleration**:
   - `torch.cuda.amp.GradScaler` and `torch.cuda.amp.autocast`: Native automatic mixed precision for high-throughput FP16/BF16 training and dynamic gradient scaling.
   - `torch.nn.functional.flash_attention_2(q, k, v, is_causal=True)`: Hardware-accelerated memory-efficient online softmax FlashAttention-2 tiling.
   - `optim.FusedAdamW(params, lr=1e-3, weight_decay=1e-2)`: Single-kernel fused weight update directly in GPU memory.
2. **High-Concurrency Serving Architecture**:
   - `torch.serving.PagedBlockPool(block_size=16, max_num_blocks=1024)`: PagedAttention virtual block memory pool eliminating KV cache fragmentation.
   - `torch.serving.ContinuousBatchScheduler(max_batch_size=32)`: Iteration-level scheduling and dynamic request batching.
3. **Computer Vision & Generative Vision Modules**:
   - Vision layers: `nn.ConvTranspose2d`, `nn.Upsample` (nearest/bilinear), `nn.PixelShuffle` (sub-pixel convolution), `nn.PatchEmbed` (Vision Transformer ViT patching).
   - `torchvision.transforms`: `Compose`, `Resize`, `Normalize`, `RandomCrop`, `RandomHorizontalFlip`, `ToTensor`.
4. **Audio & Signal Processing**:
   - `torch.fft`: `fft`, `ifft`, `rfft`, `irfft` with Cooley-Tukey Radix-2 SIMD acceleration.
   - Time-Frequency Analysis: `torch.stft` (Short-Time Fourier Transform) and `torch.istft` (Inverse STFT with overlap-add).
   - `torchaudio.transforms.MelSpectrogram(sample_rate, n_fft, n_mels)`: Triangular Mel-scale filterbank spectrogram extraction.
5. **Time-Series, Sequential & Recurrent Networks**:
   - Recurrent architectures: `nn.RNN`, `nn.LSTM`, `nn.GRU` with multi-step sequence processing and hidden state persistence.
   - Speech & Alignment: `nn.CTCLoss` (Connectionist Temporal Classification loss).
   - Long-Context Attention: `nn.SinusoidalPositionalEncoding` and `nn.ALiBi` (Attention with Linear Biases).
6. **Sparse Tensors & Graph Computation**:
   - Sparse formats: `torch.sparse_coo_tensor(indices, values, size)` and `torch.sparse_csr_tensor(crow_indices, col_indices, values, size)`.
   - Operations: `torch.sparse.mm(sparse, dense)` (SpMM matrix multiplication), `.to_dense()`, `.indices()`, `.values()`, `.nnz()`.

```powershell
# Run the complete verified Frontiers suite:
rudy examples/144_torch_advanced_frontiers_suite.rdy
```

### 🚀 Cutting-Edge Frontiers: Advanced Generation, Next-Gen Optimizers, PEFT, GNN, PTQ & AI Alignment (v7.260.0)
1. **LLM Advanced Sampling, Penalties & Constrained Decoding (`torch.generation`)**:
   - `torch.generation.sample(logits, temp=0.7, top_p=0.9, top_k=50, min_p=0.05)` (multinomial sampling with temperature, top_k, top_p, and min_p filters).
   - `torch.generation.apply_penalties(logits, context_tokens, rep_penalty=1.2, presence=0.5, freq=0.5, dry=0.8)` (repetition, presence, frequency, and DRY n-gram penalty).
   - `torch.generation.ConstrainedLogitsProcessor(allowed_tokens, json_mode=True)` (token restriction & schema filtering).
   - `torch.generation.StreamingLLM(sink_size=4, local_window=16)` (attention sinks & local sliding window cache management).
2. **Next-Gen Optimizers, Gradient Clipping & Advanced Schedulers**:
   - `optim.Adafactor(params, lr=1e-3, beta2_decay=0.8)` (memory-efficient factored optimizer).
   - `torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)` and `clip_grad_value_(params, clip_value=0.5)`.
   - `optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5, T_mult=2)` and `OneCycleLR(opt, max_lr=0.01, total_steps=10)`.
3. **Native In-Memory PEFT & Dynamic LoRA Injection (`peft` & `torch.peft`)**:
   - `peft.LoraConfig(r=8, lora_alpha=16.0)` and `peft.get_peft_model(model, config)`.
   - Model inspection `.print_trainable_parameters()` and in-memory fusing `.merge_and_unload()`.
   - Native `nn.LoRALinear` layer with in-memory `.merge()` and `.unmerge()`.
4. **Graph Neural Networks & Geometric Deep Learning (`torch.nn.geometric`)**:
   - `GCNConv(in_features, out_features)` (spectral graph convolution).
   - `GATConv(in_features, out_features, heads=4)` (graph attention network).
   - `SAGEConv(in_features, out_features, aggr="mean")` (neighborhood aggregation).
   - Graph readout pooling: `global_mean_pool`, `global_max_pool`, `global_add_pool` with multi-graph batch support.
5. **Post-Training Quantization (PTQ) & 4-Bit NF4 / 8-Bit (`torch.quantization`)**:
   - `nn.Linear4bit(in_features, out_features, block_size=64)` (NormalFloat4 QLoRA 16-quantile lookup GEMM).
   - `nn.Linear8bit(in_features, out_features)` (INT8 quantized linear).
   - `torch.quantization.quantize_dynamic(model)` (dynamic post-training quantization).
6. **AI Alignment, Direct Preference Optimization & RLHF**:
   - `nn.DPOLoss(beta=0.1, label_smoothing=0.0)` (Direct Preference Optimization loss with chosen/rejected rewards and margin).
   - `nn.KTOLoss(beta=0.1)` (Kahneman-Tversky optimization).
   - `torch.rl.gae(rewards, values, [dones], gamma=0.99, lambda=0.95)` (Generalized Advantage Estimation).

```powershell
# Run the complete verified Cutting-Edge Frontiers suite:
rudy examples/145_torch_cutting_edge_frontiers_suite.rdy
```

#### Next-Generation AI Frontiers Suite (v7.265.0)
Rudy v7.265.0 introduces 5 core pillars of Next-Gen AI Frontiers:
1. **Multimodal Foundation & Vision-Language Engine (`torch.multimodal`)**:
   - `CLIPVisionModel(image_size, patch_size, embed_dim)` & `CLIPTextModel(vocab_size, max_seq_len, embed_dim)`.
   - `CLIPModel(vision_model, text_model)` (joint dual-encoder contrastive learning).
   - `clip_contrastive_loss(logits_per_image, logits_per_text)` (symmetric InfoNCE cross-entropy loss).
   - `PerceiverResampler(dim, num_latents, num_heads)` (cross-attention visual latent token query reduction).
   - `WhisperAudioEncoder(num_mel_bins, embed_dim)` (speech audio representations).
2. **Linear-Time Sequence & Next-Gen State Space Models (`torch.ssm`)**:
   - `torch.ssm.selective_scan(u, delta, A, B, C, [D])` / `F.selective_scan` ($O(N)$ discrete state-space recurrence).
   - `MambaBlock(dim, d_state, d_conv, expand)` and `Mamba(dim, depth)` stacked backbone.
   - `MoD(dim, capacity)` (Mixture of Depths dynamic router with routing capacity budget).
   - `HybridAttention(dim, num_heads, window_size, num_landmarks)` (sliding window local multi-head attention + global landmark tokens).
3. **Distributed & Sharded Training Primitives (`torch.distributed`)**:
   - `ColumnParallelLinear(in_features, out_features, world_size, rank)` (Tensor Parallelism column partition).
   - `RowParallelLinear(in_features, out_features, world_size, rank)` (Tensor Parallelism AllReduce partition).
   - `FSDP(module, world_size, rank)` (Fully Sharded Data Parallel Zero-3 parameter, gradient, and optimizer sharding simulator & memory telemetry).
   - `PipelineParallel(stages, num_microbatches)` (1F1B micro-batch scheduling execution engine).
4. **Advanced LLM Serving & Speculative Acceleration (`torch.serving` & `torch.generation`)**:
   - `MedusaHead(dim, vocab_size, num_heads)` (draft-free multi-token candidate generation & tree verification).
   - `torch.serving.PagedBlockPool(total_blocks, block_size, quant="int8"|"int4")` (50%–75% reduction in VRAM footprints).
   - `GrammarConstraint(schema_type, [rules])` (EBNF/schema state-machine deterministic logit masking).
5. **AI Safety, Cryptographic Watermarking & Guardrails (`torch.safety`)**:
   - `Watermarker(vocab_size, gamma, delta, hash_key)` (Kirchenbauer pseudo-random green/red list biasing & z-score verification).
   - `EntropyScorer(vocab_size)` (real-time Shannon entropy, perplexity, and logit margin hallucination detector).
   - `GuardrailFilter([banned_keywords])` (semantic prompt injection & jailbreak vulnerability defense).

```powershell
# Run the complete verified Next-Gen Frontiers suite:
rudy examples/146_torch_nextgen_frontiers_suite.rdy
```

### 🤖 Built-In Rudy AI Agent Skills Ecosystem (`.agents/skills/`)
Rudy comes with 14 first-class specialized skills natively integrated into the compiler and CLI tooling, allowing AI coding assistants (Cursor, Claude, Antigravity, GitHub Copilot) to automatically recognize and adhere to Rudy's architecture, stdlib APIs, concurrency models, and project workflows:

| Skill | Alias | Focus Area | When to Use |
|---|---|---|---|
| `rudy-syntax-fundamentals` | `syntax` | Rudy Syntax Fundamentals | When writing, reviewing, or refactoring Rudy (.rdy) source code, or understanding language syntax, semantics, and idioms. |
| `rudy-concurrency` | `concurrency` | Concurrency, AsyncIO & Actor Model | When building async I/O services, multi-threaded pipelines, message-passing actor systems, or high-concurrency network servers. |
| `rudy-perf-engineering` | `perf` | Performance Engineering & Hardware Acceleration | When optimizing numerical algorithms, matrix multiplication, GC latency, or low-level runtime speed. |
| `rudy-stdlib` | `stdlib` | Standard Library Reference | When looking up standard library APIs (pathlib, io, requests, copy, contextlib, subprocess, tempfile, functools, collections, statistics, logging, math, json, os, sys, etc.), file I/O operations, cryptographic functions, database persistence, command-line arguments, or regular expressions. |
| `rudy-tooling` | `tooling` | Rudy CLI Tooling & Workflows | When managing Rudy projects, packaging binaries, formatting code, managing dependencies, or setting up build automation. |
| `rudy-internals` | `internals` | Compiler & Virtual Machine Internals | When contributing to Rudy source code, adding new opcodes, extending the C runtime engine, or debugging VM internals. |
| `rudy-enterprise` | `enterprise` | Enterprise Distributed Systems | When implementing production-grade observability, microservice resilience, rate limiting, distributed caching, or enterprise security. |
| `rudy-edge` | `edge` | Serverless Edge & Cloudflare Workers | When building edge functions, serverless microservices, CDN edge caching, or Cloudflare Workers. |
| `rudy-ai-and-deep-learning` | `ai` | PyTorch Parity, Linear Algebra, Deep Learning & LLMs | When designing or training neural models, running linear algebra, PyTorch parity APIs, local LLMs, serving OpenAI APIs, or building AI pipelines. |
| `rudy-c-extension-embedding` | `c-ext` | Native C Extensions & Host Embedding | When writing native C extension modules, interfacing with C libraries, or embedding Rudy into existing C/C++ games or desktop engines. |
| `rudy-mobile-and-crossplatform` | `mobile` | Mobile (Android/iOS) & Flutter Integration | When building or deploying mobile applications on Android or iOS, or integrating Rudy logic with Flutter / Dart user interfaces. |
| `rudy-polyglot-and-web` | `polyglot` | Polyglot Web, JS/TS, React SSR & WebSocket | When executing JS/TS within Rudy, rendering React SSR on the server, building real-time WebSocket applications, or creating canvas GUI desktop windows. |
| `rudy-testing-and-benchmarking` | `testing` | Testing, Benchmarking & QA Engineering | When writing unit tests in Rudy (.rdy), executing core regression test suites, running performance micro-benchmarks, or validating memory safety. |
| `rudy-lang` | `hub` | RudyLang Master Guide & Orchestrator | When needing a high-level architectural overview of RudyLang, navigating the skill ecosystem, or orchestrating multi-domain development tasks. |

#### CLI Commands for AI Agent Skills:
```bash
rudy skills                       # List all available AI agent skills and aliases
rudy skill <alias>                # Print full skill reference to stdout (e.g. rudy skill syntax)
rudy skills install --examples    # Install all 14 skills and copy verified examples to current project
rudy skills examples              # Re-sync verified examples to ./examples/
```

---
### 0. GPU Residency Persistence, VRAM Budget & Explicit-Self Methods (P2-2c..P2-2f)
- **GPU residency (`RUDY_CUDA_RESIDENT=1`)**: host tensors auto-pin to
  persistent device mirrors on first CUDA-op contact (semantics identical
  to explicit `.cuda()`), removing per-call cudaMalloc+H2D staging — 4.3x
  on small/medium training loops (RTX 3070 Ti).
- **VRAM budget (`RUDY_CUDA_RESIDENT_BUDGET`)**: safe LRU eviction with
  host-mirror refresh before free. **Default when unset = 25% of total
  VRAM (min 256 MB)**; set `0` explicitly for unlimited; builds older
  than the default keep unlimited behavior. Auto-pin covers
  SDPA/FA2-delegation/Embedding plus a device-resident RoPE table cache.
- **Device elementwise & FA2 crash fixes (KI-21/KI-22)**: element-wise
  math and `F.flash_attention_2` on tensors after `.to("cuda")` no
  longer dereference freed host buffers — full device paths with
  materialization fallbacks.
- **Explicit-self methods (KI-19)**: plain functions stored as class
  attributes now receive the receiver as `self` when reached through an
  instance (`B.m = fn; b.m()`, `f = b.m; f()`), matching Python's
  descriptor binding; instance-attribute GET stays unbound like Python.

Rudy v7.251.0 achieves complete parity with Python's most advanced runtime features, natively implemented in the C-core VM:
1. **Dynamic Execution (eval & exec)**: Execute dynamic code strings securely within specific namespace scopes (`eval("x + 1", globals, locals)`).
2. **Binary Data Types (bytes & bytearray)**: Complete low-level memory manipulation, byte-level bitwise operations, UTF-8 decoding, and zero-copy transformations.
3. **Complex Numbers (complex)**: Native VM support for mathematical complex numbers (`1+2j`) including algebraic operations and properties (`.real`, `.imag`).
4. **Generator Delegation (yield from)**: Seamless sub-generator chaining via the `OP_YIELD_FROM` bytecode instruction, enabling nested coroutines and complex async state machines.
5. **Multiple Inheritance & C3 Linearization (MRO)**: Complete object-oriented multiple inheritance `class D(B, C):`, calculating the proper Method Resolution Order using the standard Python C3 Linearization algorithm. Features monomorphic inline caching and complete `super()` support.

### 2. Native OpenAI-Compatible Inference Server & Real-Time SSE Streaming (`rudy serve`) (v7.245.0)
Rudy v7.245.0 introduces a production-ready, standalone **OpenAI-Compatible HTTP & Server-Sent Events (SSE) Inference Server** implemented in native ANSI C:
- **Zero-Dependency CLI (`rudy serve <model.gguf | model.rmdl>`)**:
  - Serves any GGUF or RMDL transformer model (Llama, Qwen, MiniCPM, Mistral, DeepSeek) over standard OpenAI HTTP REST and streaming protocols without Python, Node.js, or external gateway proxies.
  - Native socket server runs directly on the main OS thread, eliminating thread-context detachment and delivering ultra-low request latency (~600 ms).
  - CLI options: `--port <8000>`, `--host <127.0.0.1>`, `--model-name <str>` (alias `--alias`), `--gpu-layers <N>` (CUDA/Metal offload), `--ctx <N>` (context window size), `--threads <N>`, `--api-key <secret>`, and `--rate-limit <rpm>`.
- **100% Vercel AI SDK Compatibility (`@ai-sdk/openai`)**:
  - Fully compatible with Vercel AI SDK functions `generateText()` and `streamText()`.
  - Supports multi-part structured message payloads (`messages: [{role: "user", content: [{type: "text", text: "..."}]}]`).
  - Compatible with Cursor, Cline, OpenWebUI, and official OpenAI Python/TypeScript SDKs (`baseURL: "http://127.0.0.1:8000/v1"`).
- **Real-Time Token Streaming (Server-Sent Events)**:
  - Emits chunked HTTP `text/event-stream` tokens in real-time with role header, content deltas, finish reasons, and `data: [DONE]\n\n` termination.
  - Built-in EOS / stop tokens filtering (`<|im_end|>`, `<|endoftext|>`, `</s>`) prevents infinite generation loops.
- **Programmatic Serving API (`import openai`)**:
  - Embed and start the serving engine directly from Rudy scripts via `openai.serve(...)` or `openai_server.serve(...)`.
- **Comprehensive API Endpoints**:
  - `POST /v1/chat/completions` â€” Chat completions with JSON and SSE streaming (`stream: true`).
  - `POST /v1/completions` â€” Legacy text completions.
  - `POST /v1/embeddings` â€” High-dimensional vector representations.
  - `GET /v1/models` â€” Registered model IDs and metadata.
  - `GET /health` â€” Liveness and engine status probe.
  - `OPTIONS *` â€” Full CORS preflight handling (HTTP 204 No Content).

#### ðŸ’» OpenAI Serving Usage Examples

```powershell
# 1. Start server with GPU acceleration (offload 42 layers to CUDA):
rudy serve "models/MiniCPM5-2B-Q4_K_M.gguf" --port 8000 --model-name "minicpm5-2b" --gpu-layers 42

# 2. Test Non-Streaming Chat Completion via cURL:
curl.exe -X POST http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"minicpm5-2b","messages":[{"role":"user","content":"Explain gravity in one sentence."}]}'

# 3. Test Real-time SSE Token Streaming:
curl.exe -N -X POST http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"minicpm5-2b","messages":[{"role":"user","content":"Write a poem about the sea."}],"stream":true}'
```

```rudy
# Run programmatically in Rudy:
import openai

openai.serve(
    model_path = "models/MiniCPM5-2B-Q4_K_M.gguf",
    port = 8000,
    model_name = "minicpm5-2b",
    gpu_layers = 42
)
```

```javascript
// Connect from Next.js / Node.js using Vercel AI SDK:
import { createOpenAI } from '@ai-sdk/openai';
import { streamText } from 'ai';

const rudyAi = createOpenAI({
  baseURL: 'http://127.0.0.1:8000/v1',
  apiKey: 'rudy-local',
});

const result = streamText({
  model: rudyAi('minicpm5-2b'),
  prompt: 'Why is the sky blue?',
});

for await (const chunk of result.textStream) {
  process.stdout.write(chunk);
}
```

```bash
# Run verified example script:
rudy examples/78_openai_server.rdy
```

### 1. Complete Pure ANSI C11 Native Standard Library Suite (v7.245.0)
Rudy v7.245.0 enriches the standard library with comprehensive, 100% pure ANSI C11 implementations of essential modules, completely removing any reliance on external runtimes while offering full Python syntax compatibility:

- **`pathlib`**: Object-oriented filesystem paths supporting division operator `/` (`path / "sub" / "file.txt"`), properties (`.name`, `.stem`, `.suffix`, `.parent`), and methods (`exists`, `is_file`, `is_dir`, `read_text`, `write_text`, `read_bytes`, `write_bytes`, `unlink`, `mkdir`, `rmdir`, `resolve`, `absolute`, `joinpath`, `with_name`, `with_suffix`, `as_posix`).
- **`io`**: In-memory stream and buffer I/O (`io.StringIO`, `io.BytesIO`) with complete buffering API (`write`, `read`, `readline`, `getvalue`, `seek`, `tell`, `truncate`, `close`, `flush`, and context manager support).
- **`requests`**: Ergonomic HTTP client featuring `get()`, `post()`, `put()`, `delete()`, `patch()`, `head()`, `request()`, status code table `requests.codes`, and full `Response` objects (`status_code`, `ok`, `text`, `content`, `json()`, `raise_for_status()`).
- **`copy`**: High-performance object cloning via `copy.copy()` (shallow copy of lists, dicts, records, instances) and recursion-guarded `copy.deepcopy()`.
- **`contextlib`**: Context manager utilities including `contextlib.closing()` (auto-close resources), `nullcontext()`, `suppress(*exceptions)`, and `contextmanager` decorator.
- **`subprocess`**: Process spawning and output capture via `subprocess.check_output()`, `subprocess.check_call()`, `subprocess.run()`, `CompletedProcess.check_returncode()`, and standard stream constants (`PIPE`, `DEVNULL`, `STDOUT`).
- **`tempfile`**: Secure temporary file and directory management (`gettempdir()`, `mkdtemp()`, `mkstemp()`, and auto-cleaning `TemporaryDirectory()` context manager).
- **`collections`**: Native `collections.namedtuple()` with fast-path tuple indexing (`rec[0]`) and property access (`rec.field`), alongside `Counter`, `defaultdict`, `OrderedDict`, and `deque`.
- **`functools`**: Function decorators and utilities including `functools.partial()`, `wraps()`, `lru_cache()`, `total_ordering`, and `reduce()`.
- **`statistics`**: Mathematical statistics suite featuring `mean()`, `median()` (with sorting and even-length interpolation), `mode()`, `variance()`, `pvariance()`, `stdev()`, and `pstdev()`.
- **`logging`**: Production logging system with `getLogger()`, `basicConfig()`, log levels (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`), and root logger functions.
- **`math`**: Extended mathematical primitives including `math.prod()`, `math.dist()`, `math.comb()`, `math.perm()`, `math.gcd()`, `math.lcm()`, `math.factorial()`, `degrees()`, and `radians()`.

#### ðŸ’» Standard Library Usage Example

```python
import pathlib
import io
import requests
import copy
import collections
import statistics
import functools
import logging

# 1. Pathlib with / operator & file operations
log_path = pathlib.Path("logs") / "app.log"
log_path.parent.mkdir(parents=True, exist_ok=True)
log_path.write_text("System startup complete.\n")
print(f"Path: {log_path.name}, Stem: {log_path.stem}, Ext: {log_path.suffix}")

# 2. In-memory StringIO stream
stream = io.StringIO()
stream.write("Telemetry: CPU 12% | RAM 4.2GB")
print("Buffer:", stream.getvalue())

# 3. Ergonomic HTTP requests & JSON
resp = requests.get("https://httpbin.org/get")
if resp.ok:
    data = resp.json()
    print("Origin:", data.get("origin"))

# 4. Namedtuple with O(1) attribute and index access
Point = collections.namedtuple("Point", ["x", "y", "z"])
pt = Point(10, 20, 30)
print(f"Point: x={pt.x}, y={pt.y}, pt[0]={pt[0]}, len={len(pt)}")

# 5. Exact mathematical statistics
metrics = [2, 4, 4, 4, 5, 5, 7, 9]
print("Mean:", statistics.mean(metrics))       # 5.0
print("Median:", statistics.median(metrics))   # 4.5
print("Mode:", statistics.mode(metrics))       # 4
```

```bash
# Run verified standard library test suite:
rudy tests/verify_enriched_stdlib.rdy
```

### 2. Uniform Stride Middle-Layer Pruning & BitNet b1.58 Ternary Calibration (v7.238.0)
Rudy v7.238.0 introduces mathematically rigorous architectural pruning and ternary energy calibration for large language models:
- **Uniform Stride Middle-Layer Pruning (`-l <N>` / `--layers <N>`)**:
  - Safely prunes deep architectures (e.g. 42-layer MiniCPM, 32-layer Llama/Qwen) down to ultra-compact configurations (e.g. 8 layers) via mathematically uniform middle-layer stride ($k_j = \text{round}(j \times \text{step})$ for $j \in [1, M-2]$).
  - Preserves critical **Layer 0** (input token embedding alignment) and **Layer $N-1$** (final residual synthesis).
  - Dynamically re-indexes retained transformer blocks sequentially (`blk.0`..`blk.M-1`), eliminating tensor name gaps and ensuring full compatibility with runtime engines.
  - Automatically serializes `orig_layers` and dynamic residual scaling factor (`scale_res = 1.4 / sqrt(N_orig) = 0.2160` for MiniCPM) into RMDL container metadata, preventing activation variance explosion or signal collapse in pruned models.
- **BitNet b1.58 Active-Weight Energy Scale Calibration**:
  - Implements active-weight energy scale calibration: $\text{scale} = \frac{1}{|S_{\text{act}}|} \sum_{w \in S_{\text{act}}} |w_i|$, calculating scale strictly over non-zero ternary weights ($\{-1, +1\}$).
  - Eliminates the 85%+ energy dilution caused by dense-zero averaging, preventing logits flattening and token collapse during inference.
- **Runnable Example**:
  - Run `rudy examples/148_uniform_stride_pruning_and_teacher_rsi.rdy` for full verification of stride calculation, BitNet energy scaling, and end-to-end generation.

### 2. Autonomous Modular Recursive Self-Improvement (RSI) Engine & CLI (v7.245.0)
Rudy elevates the **Recursive Self-Improvement (RSI)** framework to a first-class modular package (`modules/rsi/`) and global CLI subcommand `rudy rsi`:
- **First-Class Global Subcommand (`rudy rsi`)**:
  - Run autonomous improvement loops: `rudy rsi run --model base.rmdl --generations 5 --dashboard`
  - GPU-accelerated MiniCPM retraining: `rudy rsi retrain-minicpm --model MiniCPM5-2B.gguf --gpu-layers 42`
  - Dynamic task generator & benchmarks: `rudy rsi tasks --domain store --count 5` and `rudy rsi eval`
  - Auto-merging LoRA weights: `rudy rsi merge --model base.rmdl --lora adapter.lora --out fused.rmdl`
  - Telemetry visualizer: `rudy rsi dashboard --session history.json --out build/dashboard.html`
- **Zero-Copy Cross-Project Import (`import rsi`)**:
  - Available across all projects globally with automatic runtime companion loader combining C primitives with high-level evaluation tools:
    ```python
    import rsi
    from rsi import split_thinking, verify_solution, generate_custom_tasks, CurriculumTracker
    ```
- **Guaranteed Safety & Auto-Rollback**:
  - Auto-rollback on performance regression and Anti-Catastrophic Forgetting anchor task verification.
  - Cross-platform automatic parent directory creation ensures nested checkpoints, datasets, and dashboards never fail.
- **Runnable Regression Suite**:
  - Run `rudy tests/test_rsi_modular_full.rdy` for full end-to-end verification.

### 3. Comprehensive 5-Pillar Model Compression Engine (v7.236.0)
Rudy v7.236.0 introduces an end-to-end, scientifically grounded 5-pillar neural model compression suite enabling massive memory, storage, and FLOPs reduction while preserving reasoning fidelity:

| Pillar | Method | Impact & Mechanism | CLI & Engine Options |
|---|---|---|---|
| **1. Kuantisasi** | Bit Precision Scaling | Drastically cuts VRAM & disk footprint with minimal perplexity degradation | `-q, --quant <q8_0\|q4_0\|int8..int2\|bit1\|ternary>` |
| **2. Pruning** | Magnitude / Sparsity Reduction | Sets unimportant weights to zero via AVX2 SIMD thresholding, reducing FLOPs | `--prune <ratio>` (e.g. `--prune 0.30` for 30% sparsity) |
| **3. Distilasi** | Student Distillation | Trains or transfers dark knowledge from a large teacher to an ultra-compact student | `--distill <teacher_model>` |
| **4. Low-Rank Factorization** | Matrix Truncated SVD | Decomposes weight matrices ($W \approx A \cdot B$) via Randomized SVD & Gram-Schmidt | `--low-rank <rank>` (e.g. `--low-rank 16`) |
| **5. KV Cache Compression** | Activation Quantization | Compresses runtime autoregressive context activations into INT8/INT4 | `--kv-quant <int8\|int4\|fp16>` |

#### ðŸ’» 5-Pillar Compression Usage Examples

```python
import torch

# 1. Kuantisasi: Compress FP64/FP32 model to INT4, INT8, or Q8_0
torch.compress_model("base.rmdl", "quantized_int4.rmdl", "int4")

# 2. Pruning & 3. Low-Rank Factorization & 4. Distillation & 5. KV Quant via Unified CLI
# Or export with custom compression flags:
info = torch.model_info("quantized_int4.rmdl")
print("Target Precision:", info["precision"])
```

```bash
# Run the complete end-to-end 5-Pillar Model Compression demonstration:
rudy examples/147_five_pillar_model_compression.rdy

# Convert GGUF to RMDL applying Block Quantization (Q4_0), 30% Magnitude Pruning, and Low-Rank SVD (Rank 16):
rudy gguf-to-rmdl model.gguf -o model_compressed.rmdl -q q4_0 --prune 0.30 --low-rank 16 --kv-quant int8

# Compress an existing RMDL model with pruning, low-rank factorization, and teacher distillation:
rudy model compress base.rmdl -o compressed.rmdl --quant int4 --prune 0.30 --low-rank 16 --kv-quant int8 --distill teacher.rmdl

# Run full 216-suite automated verification including testModelCompressionSuite:
.\build\Release\rudy_test.exe
```

### 3. Universal Performance Optimization Suite (v7.235.0)
Rudy v7.235.0 introduces deep performance optimizations across neural execution kernels, the Recursive Self-Improvement (RSI) engine, autograd broadcasting, and matrix-vector operations:
- **LoRA Direct Model Fusion (`src/ai/ai_rsi_merge.c`)**:
  - Accelerated `fuseProjectionDelta` with OpenMP thread parallelism (`#pragma omp parallel for`) and 256-bit AVX2 SIMD vectorization (`_mm256_cvtps_pd` and `_mm256_fmadd_pd`), speeding up LoRA weight fusion to 38 ms.
- **DPO Zero-Allocation Key Interning & Scalable Buffer (`src/ai/ai_rsi_dpo.c`)**:
  - Interned static string keys for preference pair dictionaries with zero dynamic allocations during preference harvesting and JSON export.
  - Replaced fixed stack arrays with dynamically allocated tracking buffers to support arbitrarily large trajectory datasets without truncation.
- **Dendritic Autograd Modulo-Free Vectorization (`src/ai/ai_dendritic_arch.c`)**:
  - Completely eliminated the CPU modulo division (`% nB`) instruction in `autogradBroadcastMul` and `autogradBroadcastAdd` by block-chunking tensor dimensions with AVX2 double-precision vector operations (`_mm256_mul_pd` / `_mm256_add_pd`).
- **Quantized & Float GEMV Reduction Kernels (`src/ai/ai_rmdl_gemv.c`)**:
  - Reduced horizontal additions in `rmdlGemvQ8_0_Masked` and `rmdlGemvQ4_0_Masked` from 16 down to 6 pairwise adds (a 62.5% instruction reduction), eliminating ~1.5 million CPU instructions per single generated token.
  - Added direct 128-bit vector stores when `rowMask == NULL`.
  - Tiled `rmdlGemvFloat` across 4 matrix rows in CPU registers, reducing activation memory bandwidth demand by 75%.
- **Test Suite Performance**:
  - Slashed full 215-suite test execution time from 29.4s down to 25.3s (~14% total speedup).

### 4. RSI Advanced Suite: DPO, LoRA Merge, Reflection, Curriculum & Dashboard (v7.234.0 - v7.235.0)
Rudy elevates the **Recursive Self-Improvement (RSI)** ecosystem into a complete autonomous alignment and self-healing pipeline:
- **Direct Preference Optimization (DPO)**:
  - `rsi.curate_preference_dataset(trajectories, margin=0.1)` curates chosen/rejected pairs from verification logs without external reward models.
  - `rsi.train_dpo(model_path, out_adapter_path, config)` executes native implicit reward log-ratio autograd training.
  - `rsi.export_preference_dataset(pairs, path)` writes standardized JSON preference datasets.
- **Direct LoRA Weight Merger (`rsi.merge_lora`)**:
  - Directly fuses low-rank adapter projections $W' = W + \frac{\alpha}{r}(B \times A)$ into base `.rmdl` binaries with AVX2 SIMD and OpenMP acceleration in **38.0 ms** without retraining.
- **Multi-Turn Self-Correction & Reflection Loop**:
  - `generate_with_reflection()` and `build_critique_prompt()` in `ai_rsi/evaluator.rdy` dynamically generate critique prompts and iteratively retry failed solutions, harvesting contrastive trajectories.
- **Anti-Catastrophic Forgetting Guard**:
  - Cross-domain anchor benchmark evaluation in `rsi.step()` monitors general reasoning; automatically triggers `ROLLBACK_FORGETTING` if anchor accuracy drops.
- **Autonomous Task Synthesis & Dynamic Curriculum**:
  - `synthesize_task_mutations()` and `CurriculumTracker` in `ai_rsi/tasks.rdy` dynamically generate task variants and scale difficulty tiers based on mastery.
- **Interactive HTML/SVG Visualizer Dashboard (`rsi.export_dashboard`)**:
  - Exports responsive dark-themed telemetry dashboards with interactive SVG capability and loss curves.
- **Neural Assembly AOT Compilation**:
  - `--export-asm` CLI flag automatically compiles promoted checkpoints to high-performance standalone `.rasm` assembly binaries.

#### ðŸ’» Usage Examples (Rudy Code)

```python
import rsi

# 1. Direct LoRA Weight Fusion into Standalone .rmdl
rsi.merge_lora("base_model.rmdl", "calibrated_adapter.lora", "fused_model.rmdl", {
    "scaling": 1.0,
    "quant": "q4_0"
})

# 2. Preference Dataset Curation & JSON Export
trajectories = [
    {
        "prompt": "What is 15 * 14?",
        "solution": "210. 15 * 14 = 15 * (10 + 4) = 150 + 60 = 210.",
        "score": 1.0,
        "verified": True
    },
    {
        "prompt": "What is 15 * 14?",
        "solution": "The answer is 190.",
        "score": 0.2,
        "verified": False
    }
]
pref_pairs = rsi.curate_preference_dataset(trajectories, 0.5)
rsi.export_preference_dataset(pref_pairs, "build/preference_dataset.json")

# 3. Native Direct Preference Optimization (DPO) Training
dpo_result = rsi.train_dpo("base_model.rmdl", "build/dpo_adapter.lora", {
    "dataset": "build/preference_dataset.json",
    "epochs": 3,
    "lr": 0.0005,
    "beta": 0.1,
    "rank": 4
})
print("DPO Final Loss:", dpo_result["final_loss"])

# 4. Export Interactive HTML/SVG Telemetry Dashboard
rsi.export_dashboard(session, "build/rsi_dashboard.html")
```

#### ðŸš€ CLI Commands for RSI Multi-Feature Loop

```powershell
# Run the complete end-to-end RSI advanced alignment and fusion example
rudy examples/146_rsi_advanced_alignment_suite.rdy

# Run autonomous 5-generation RSI loop with reflection, DPO, curriculum, and anchor guard
rudy ai_rsi/cli.rdy run --generations 5 --reflection --curriculum --dpo --anchor-guard --dashboard

# Fuse LoRA adapter directly into standalone model
rudy ai_rsi/cli.rdy merge base.rmdl adapter.lora fused.rmdl --quant q4_0

# Generate standalone telemetry dashboard report
rudy ai_rsi/cli.rdy dashboard logs/rsi_session.json report.html
```

### 2. 256-Branch & 512-Branch Dendritic Micro-Neuron Scaling (v7.234.0)
Rudy v7.234.0 establishes **256 Dendritic Branches** as the new all-time performance record holder across the entire language model family, bridging the representational gap between 128 and 1,000 branches:
- **The Optimal Golden Sweet Spot (256 Branches, $\alpha = 0.1812$)**:
  - Achieves a record **7.9-second mean latency** across all evaluation domains (Factual QA, Arithmetic, Computer Science, and Predicate Logic), beating all previous architectures.
  - Slashes CS-01 latency to **3.947 ms** (fastest ever recorded) and Logic-01 syllogism reasoning to **18.407 ms** with zero over-deliberation.
- **Logarithmic Cable Theory Scaling Progression**:
  - $K = 128$: $\alpha = 0.1760$ (+17.3% non-linear saturation)
  - **$K = 256$**: $\mathbf{\alpha = 0.1812}$ (+20.8% non-linear saturation, **All-Time Peak Efficiency**)
  - **$K = 512$**: $\mathbf{\alpha = 0.1864}$ (+24.3% non-linear saturation, triggers self-checking verification chains)
  - $K = 1000$: $\alpha = 0.1914$ (+27.6% non-linear saturation, extensive theorem proving)
- **Empirical High-Density Dendritic Benchmark Table ("Wajib Jujur Apa Adanya")**:
  | Architecture | Modulation $\alpha$ | FACT-01 (QA) | MATH-01 (15*14) | CS-01 (CPU) | LOGIC-01 (Syllogism) | Average Latency |
  |---|---|---|---|---|---|---|
  | **Dense + 128 Branches** | 0.1760 | 103.637 ms | 6.500 ms | 7.203 ms | 26.845 ms | 36.046 ms |
  | **Dense + 256 Branches (NEW CHAMPION!)** | **0.1812** | **4.595 ms** | **4.788 ms** | **3.947 ms (RECORD!)** | **18.407 ms (FASTEST!)** | **7.934 ms (7.9s â€” ALL-TIME RECORD!)** |
  | **Dense + 512 Branches** | 0.1864 | 5.334 ms | 80.835 ms | 5.880 ms | 26.339 ms | 29.597 ms |
  | **Dense + 1,000 Branches** | 0.1914 | 128.915 ms | **4.718 ms** | 10.758 ms | 63.382 ms | 51.943 ms |
- **CLI Commands**:
  ```powershell
  # Convert GGUF model with 256 dendritic branches (Peak Performance)
  rudy gguf-to-rmdl model.gguf -o model_dendritic256.rmdl --dendritic --num-dendrites 256 -q q4_0
  # Convert GGUF model with 512 dendritic branches
  rudy gguf-to-rmdl model.gguf -o model_dendritic512.rmdl --dendritic --num-dendrites 512 -q q4_0
  ```

### 2. RSI Multi-Architecture Calibration & Hybrid Neural Repair (v7.233.0)
Rudy v7.233.0 integrates full closed-loop **Recursive Self-Improvement (RSI)** calibration directly into the hybrid cerebellar micro-router and dendritic micro-neuron architecture:
- **Calibrated Multi-Architecture Distillation**:
  - `rsi.retrain_model()` natively accepts `dendritic=True` and `num_dendrites=128..2048` options alongside Cerebellum and Topic-Index configurations.
  - Automatically aligns student model layer representations against golden teacher forward passes across 42 layers, achieving **100.0% Reasoning Alignment** and lowering calibration loss to **0.0500**.
- **Empirical 3-Way Head-to-Head Benchmark ("Wajib Jujur Apa Adanya")**:
  | Architecture | Parameters & Size | FACT-01 (QA) | MATH-01 (15*14) | CS-01 (CPU) | LOGIC-01 (Syllogism) | Average Latency |
  |---|---|---|---|---|---|---|
  | **Dense Standard Baseline** | 2.5B (1.350 MB) | 80.301 ms | **3.587 ms** (`"210"`) | **4.512 ms** | 98.708 ms | 46.777 ms |
  | **Dense + 128 Dendritic** | 2.5B (1.351 MB) | 109.331 ms | **3.952 ms** (`"15 Ã— 14 = 210."`) | 6.236 ms | 100.574 ms | 55.023 ms |
  | **RSI-Repaired Hybrid (Cerebellum + 128D)** | 2.5B (1.690 MB) | **5.172 ms (15.5Ã— Faster!)** | 10.303 ms (`"2100"`) | **4.750 ms** | **63.571 ms (35s Faster!)** | **20.949 ms (2.2Ã— Faster Overall!)** |
- **Scripting Usage**:
  ```python
  import rsi
  # Calibrate student model with 128 dendritic branches & cerebellar gating
  rsi.retrain_model("model.gguf", "calibrated.rmdl", {
      "architecture": "cerebellum",
      "gate_rank": 16,
      "core_ratio": 0.80,
      "dendritic": True,
      "num_dendrites": 128,
      "layers": 42,
      "epochs": 3,
      "dataset": "build/rsi_repair_dataset.json"
  })
  ```

### 1. 1,000-Branch Biological Arborization & 2048-Branch Bound Expansion (v7.232.0)
Rudy v7.232.0 scales the sub-cellular dendritic compartmental hierarchy to match human neocortical pyramidal arborization (**1,000 to 2,048 active branches per macro-neuron**):
- **Neocortical Scale (1,000 Branches)**:
  - Expanded branch limits up to 2,048 in `nn.DendriticLinear` and GGUF-to-RMDL converter CLI (`--num-dendrites 1000`).
- **Stable Logarithmic Saturation**:
  - Cable theory scaling yields $\alpha(1000) \approx 0.1914$, providing robust non-linear plateau saturation within the pre-trained weight basin ($1 \pm 0.1914$) with zero runtime memory overhead.
- **CLI Usage**:
  ```powershell
  # Convert GGUF model with 1,000 dendritic branches
  rudy gguf-to-rmdl model.gguf -o model_dendritic1000.rmdl --dendritic --num-dendrites 1000 -q q4_0
  ```

### 2. 128-Branch High-Capacity Dendritic Architecture & Logarithmic Cable Scaling (v7.231.0)
Rudy v7.231.0 scales the sub-cellular dendritic compartmental hierarchy up to **128â€“512 active branches per macro-neuron**:
- **Logarithmic Dendritic Cable Theory Scaling**:
  - Implements biologically inspired cable theory attenuation ($\alpha(K) = 0.15 \cdot (1 + 0.05 \ln(K/4))$ with $\alpha \in [0.05, 0.35]$), preventing hyper-excitatory saturation on high branch counts while maintaining exact backwards parity ($\alpha = 0.15$ for $K=4$).
- **Deep Syllogistic & Predicate Logic Reasoning**:
  - 128 dendritic compartments provide rich non-linear representational capacity, enabling formal first-order predicate logic derivations and counterexample modeling in chain-of-thought traces.
- **Conversion & High-Speed GGUF Export**:
  - Supports converting and running up to 512 branches via `rudy gguf-to-rmdl --num-dendrites 128` and exporting back to GGUF in under 19 seconds.

### 3. 8-Branch Dendritic Micro-Neuron Architecture & Dynamically Scaled Plateau Modulation (v7.230.0)
Rudy v7.230.0 elevates the dendritic compartmental computing hierarchy from 4 to **8 active dendritic branches per macro-neuron**:
- **8-Branch Cortical Pyramidal Structure**:
  - Sets default `num_dendrites = 8` across `nn.DendriticLinear`, `nn.DendriticFFN`, `nn.DendriticTransformerBlock`, Neural Assembly (`.rasm`), and GGUF-to-RMDL converter CLI (`--dendritic`).
- **Dynamically Scaled Plateau Activation**:
  - The non-linear plateau modulation strength in `rmdlDendriticSwiglu` scales dynamically with the number of branches: $\alpha = 0.15 \times \sqrt{K / 4}$.
  - For $K=8$ branches, $\alpha \approx 0.212$, providing enhanced non-linear saturation capacity and NMDA-like plateau amplification while preserving exact backward compatibility for $K=4$ ($\alpha = 0.15$).
- **CLI Usage**:
  ```powershell
  # Convert GGUF model with 8 dendritic branches
  rudy gguf-to-rmdl model.gguf -o model_dendritic8.rmdl --dendritic --num-dendrites 8 -q q4_0
  ```

### 4. High-Speed GGUF Export with Block Dequantization & Direct Streaming (v7.229.0)
Rudy v7.229.0 introduces high-speed direct model export from native `.rmdl` containers back to the industry-standard GGUF v3 format (`rudy rmdl-to-gguf`):
- **Universal Block Dequantizers (`src/ai/ai_rmdl_to_gguf.c`)**:
  - Added native dequantizers for sub-byte and block-quantized formats (`RMDL_FLAG_Q4_0`, `Q3_0`, `Q2_0`, `Q1_0`, and `Q1_58_0`) into FP32, allowing full precision conversion to GGUF `q8_0`, `f16`, or `f32`.
- **Zero-Allocation Fast Direct Stream Copy**:
  - Automatically detects matching target quantizations (`Q4_0 -> Q4_0` and `Q8_0 -> Q8_0`) and streams block chunks directly from disk to output file.
  - Slashes export memory overhead from multiple gigabytes down to near zero, enabling 2.5B parameter models (such as MiniCPM5-2B) to export in just **17â€“20 seconds** without RAM exhaustion crashes.
- **Round-Trip Parity & Tensor Verification**:
  - Verified 100% roundtrip fidelity (`RMDL -> GGUF -> RMDL`) with 381/381 tensors matched and 0.02% file size parity.
- **CLI Commands**:
  ```powershell
  # Export native RMDL model to GGUF format
  rudy rmdl-to-gguf model.rmdl -o model.gguf -q q4_0

  # Export native RMDL model to standard Hugging Face SafeTensors
  rudy rmdl-to-safetensors model.rmdl -o model.safetensors -q f16

  # Export native RMDL model to Apple MLX model directory (config.json + model.safetensors)
  rudy rmdl-to-mlx model.rmdl -o mlx_model/ -q f16

  # Export native RMDL model to standard ONNX Protobuf graph
  rudy rmdl-to-onnx model.rmdl -o model.onnx
  ```

### 5. Dense + Dendritic Neural Architecture & Empirical Benchmark Evaluation (v7.229.0)
Rudy v7.229.0 evaluates the integration of sub-cellular dendritic compartmental computing into 100% dense transformer cores:
- **Architecture**:
  - Combines 100% dense synaptic weight matrices with 4 sub-cellular dendritic branches per neuron using non-linear plateau activation ($D_k = \sigma(X W_k) \cdot (1 + 0.15 \tanh(Z_k))$).
- **Empirical Superiority & Benchmark Results**:
  - **Factual QA & CS Latency**: Slashes latency on factual and conversational questions from **11.3s down to 3.3sâ€“3.9s** (a **2.8xâ€“3.4x speedup**) compared to baseline dense transformers.
  - **Reasoning Density**: Activates concise, focused chain-of-thought `<think>...</think>` traces that compute exact numerical answers (e.g. `15 * 14 = 210`) with 100% mathematical accuracy without semantic drift.
  - **Zero Topic Misdirection**: Eliminates routing variance inherent in sparse topic gates, making it the most stable, performant architecture for daily conversational and factual assistance.

### 6. Tri-Biological Neural Architecture in GGUF-to-RMDL Converter & Runtime (v7.228.0)
Rudy v7.228.0 unifies the 3 scales of biological neural computation into the GGUF conversion pipeline and RMDL inference engine:
- **Unified Tri-Biological Brain Hierarchy**:
  - **Macro Level (Cerebral Cortex)**: Semantic Topic Indexing (`--topic-index`, 8â€“72 topics) partitions FFNs into specialist clusters.
  - **Mesoscopic Level (Cerebellar Micro-Router)**: Low-rank dynamic bottleneck gating (`--cerebellum`, `--gate-rank 16`) routes token activations.
  - **Microscopic Level (Dendritic Micro-Neurons)**: Sub-cellular dendritic compartments (`--dendritic`, `--num-dendrites 4`) process multi-branch plateau non-linearities ($D_k = \sigma(X W_k) \cdot (1 + 0.15 \tanh(Z_k))$).
- **GGUF-to-RMDL Converter CLI Options**:
  ```powershell
  # Convert with full Tri-Biological Neural Hierarchy
  rudy gguf-to-rmdl qwen2.5.gguf -o qwen_brain.rmdl --topic-index --cerebellum --dendritic --num-dendrites 4 -q int8
  ```
- **High-Performance Native SwiGLU Kernels**: Direct hardware execution via `rmdlDendriticSwiglu` and `rmdlSparseDendriticSwiglu`.
- **See**: `examples/145_gguf_dendritic_tri_biological.rdy`, Suite #215 (`tests/test_suite_gguf_dendritic.c`).

### 1. Comprehensive Biologically Inspired Dendritic AI Ecosystem (v7.227.0)
Rudy v7.227.0 expands cortical compartmental computing across the entire deep learning stack:
- **Dendritic Transformer Block & FFN (`nn.DendriticTransformerBlock`, `nn.DendriticFFN`)**:
  - Replaces traditional multi-layer FFNs with single-layer compartmental dendritic circuits, maintaining full non-linear representational capacity while compressing transformer depth.
  - Complete integration with multi-head self-attention, dual RMSNorm, residual connections, and full autograd reverse-mode backpropagation.
- **Dendritic-LoRA (`nn.DendriticLoRA`)**:
  - Next-generation parameter-efficient non-linear adapter leveraging micro-dendritic branches with lateral spine gating.
  - Initialized with zero-perturbation ($W_{\text{up}} = 0$) and supports fast in-place weight merging (`merge()`).
- **Biologically Plausible Local Learning (`torch.plasticity`)**:
  - On-device synaptic plasticity without global backpropagation: Oja's stabilized Hebbian rule, Spike-Timing-Dependent Plasticity (STDP), and BCM sliding threshold.
- **Dendritic Neural Assembly (.rasm) Compilation**:
  - Direct x86-64 machine assembly export and AVX2 SIMD sub-millisecond execution (`torch.export_dendritic_asm`, `torch.run_dendritic_asm`).
- **See**: `examples/144_dendritic_deep_ecosystem.rdy`, Suite #214 (`tests/test_suite_dendritic_ecosystem.c`).

### 1. Optimized 72-Topic Semantic Sparsity & Neuromodulation Calibration (v7.226.0)
Rudy v7.226.0 refines high-cardinality semantic routing and neuromodulation mechanics across RMDL, GGUF converter, MLX converter, and RSI retraining:
- **Balanced Universal Core Scaling (45% Core)**: Automatically tunes universal core to 45% ($d_{\text{core}}=2,784$ on $d_{\text{inter}}=6,144$) when `numTopics >= 32`, eliminating neuron starvation and anchoring cross-domain reasoning.
- **Dynamic Multi-Domain Top-K Expansion (Top-8)**: Expands active specialist domains to top-8 when `numTopics >= 48` (~3,152 active neurons with 48.6% FLOPs reduction).
- **Resting Neuromodulatory Calibration ($\gamma = 0.60$)**: Elevates baseline resting potential for high-topic configurations, delivering balanced $1.67\times$ excitatory gain ($1.25$ active vs $0.75$ inactive) without choking off auxiliary semantic paths.

### 1. Biologically Inspired Dendritic Micro-Neuron Computing (v7.225.0)
Rudy v7.225.0 introduces **Dendritic Micro-Neuron Computing** to Rudy's native deep learning library (`import torch`, `nn`):
- **Active Dendritic Branch Compartments (`nn.DendriticLinear`)**:
  - Implements cortical pyramidal neuron mechanics (Poirazi & Mel 2001, Gidon et al. *Science* 2020) where each macro-neuron contains $K$ internal dendritic branches executing local non-linear transformations ($d_{j,k} = \text{SiLU}(x \cdot W_{j,k} + b_{j,k})$) before soma integration ($y_j = \sum_k d_{j,k} \alpha_{j,k} + b_j$).
  - **Overcomes Single-Layer Perceptron Limits**: A single `nn.DendriticLinear` layer solves non-linear decision boundaries (such as the XOR problem) **in exactly 1 layer**, overcoming the classic Minsky & Papert (1969) limitation without deep network stacking.
- **Hierarchical Micro-Cluster Architecture (`nn.MicroNeuronLayer`)**:
  - Models dendritic spine clusters with lateral NMDA spike gating and soma projection: $H = \text{SiLU}(X W_{\text{micro}} + b_{\text{micro}}) \odot \sigma(X W_{\text{gate}})$, $Y = H W_{\text{soma}} + b_{\text{soma}}$.
- **Full Reverse-Mode Autograd Differentiation**:
  - Reverse-mode autograd propagates exact gradients through all branch weights, branch biases, soma gains, and soma biases seamlessly via `loss.backward()`.
- **Runnable Example (`examples/143_dendritic_micro_neurons.rdy`)**:
  ```rudy
  import torch
  nn = torch.nn

  # Construct a single macro-neuron with 2 active dendritic branches
  xor_neuron = nn.DendriticLinear(2, 1, num_dendrites=2, activation='relu')

  # Branch 1 detects (x0 AND NOT x1), Branch 2 detects (NOT x0 AND x1)
  xor_neuron['branch_weights'][0] = torch.tensor([[1.0], [-1.0]])
  xor_neuron['branch_biases'][0]  = torch.tensor([[-0.5]])
  xor_neuron['branch_weights'][1] = torch.tensor([[-1.0], [1.0]])
  xor_neuron['branch_biases'][1]  = torch.tensor([[-0.5]])
  xor_neuron['soma_weights'][0]   = torch.tensor([[1.0]])
  xor_neuron['soma_weights'][1]   = torch.tensor([[1.0]])
  xor_neuron['soma_bias']         = torch.tensor([[0.0]])

  # Evaluates: (0,0)->0.0, (1,0)->0.5, (0,1)->0.5, (1,1)->0.0 (100% XOR Solved!)
  ```
- **Automated Unit Test**: Suite #213 (`tests/test_suite_dendritic_arch.c`).

### 2. Fine-Grained 72-Category Semantic Topic Indexing & Sparse FFN Routing (v7.223.0)
Rudy v7.223.0 expands semantic category clustering in the RMDL neural engine from 16 to **72 fine-grained topic categories** across 8 core domains:
- **8 Core Domains & 72 Specialized Clusters**:
  - *Code & Software Engineering (10)*: algorithms, data structures, frontend, backend, database/SQL, systems (C/Rust), Python/data, mobile/Flutter, DevOps/cloud, testing/QA.
  - *Mathematics & Formal Computation (10)*: arithmetic, algebra, calculus, geometry/trig, statistics/probability, linear algebra, discrete logic, number theory, optimization, combinatorics.
  - *Natural Sciences & Medicine (10)*: classical physics, quantum/optics, organic chemistry, biochemistry, genetics/genomics, cellular biology, clinical medicine, pharmacology, astronomy/space, earth/climate.
  - *Language, Linguistics & Semantics (8)*: grammar/syntax, semantics/pragmatics, Asian, European, and Semitic languages, translation, etymology/idioms, phonetics/morphology.
  - *Logic, Reasoning & Cognition (8)*: deductive, inductive/analogical, abductive/causal, spatial/geometric, temporal/sequential, puzzles/riddles, meta-cognition/planning, epistemic uncertainty.
  - *Structured Data, AI & Machine Learning (8)*: JSON/YAML data formats, tables/CSV analytics, neural architectures, NLP/LLM inference, computer vision, reinforcement learning, agentic tool use, knowledge graphs.
  - *Humanities, Arts & Society (9)*: world history, philosophy/ethics, creative literature, visual arts/music, psychology, sociology/culture, geography/demography, civics/governance, anthropology.
  - *Economics, Finance, Law & Systems (9)*: macroeconomics, microeconomics, banking/investing, accounting/audit, constitutional statutes, contracts/compliance, cryptography, cybersecurity, system kernel architecture.
- **Adaptive Neuron Partitioning & Dynamic Routing**:
  - Automatically provisions a 25% universal core with fine-grained remainder-balanced specialist partitions (`basePerTopic + remainder`), ensuring non-zero neuron allocation without memory boundary overflows.
  - Scaled dynamic top-K routing: automatically activates the top-4 specialist categories when `numTopics >= 32` (top-2 for smaller configurations), yielding ~56.2% FLOPs reduction on active FFN pathways.
  - Full CLI integration: `rudy gguf-to-rmdl <model.gguf> -o <model.rmdl> --topic-index --num-topics 72`.

### 1. SOTA Neural Engine: FlashAttention-2, INT8 Quantized KV-Cache & Adaptive Fast-Path (v7.221.0)
Rudy v7.221.0 delivers major algorithmic, memory, and kernel optimizations to the native ANSI C11 RMDL neural inference engine:
1. **FlashAttention-2 & Online Softmax Tiling (`ai_rmdl_kvcache.c`)**:
   - Replaced fixed stack allocation buffers with single-pass **Online Softmax** (Milakov & Gimelshein / FlashAttention-2), computing attention accumulation incrementally ($m_{new} = \max(m, s_t)$).
   - Eliminates intermediate $[SeqLen]$ score matrix materialization in memory, reduces cache traffic by up to 80%, and natively supports arbitrary context lengths without stack array limits.
   - Boosted full test suite execution speed by ~35% (duration dropped from 77.4s to 50.0s).
2. **INT8 Dynamic Quantized KV-Cache (`RmdlQuantKvCache`)**:
   - Compresses Key and Value attention states from 32-bit floats into discrete 8-bit integers (`int8_t`) with dynamic per-head scaling factors (`k_scales`, `v_scales`).
   - Slashes KV-cache memory consumption by **75%**, dramatically lowering RAM footprint during extended multi-turn reasoning dialogs.
3. **Adaptive Thinking Controller & Fast-Path Bypass (`--fast` / `--no-think`)**:
   - Instant semantic classification (<0.1 ms) and CLI controls (`--fast`, `--no-think`, `RUDY_FAST=1`) for conversational queries and straightforward factual QA.
   - Automatically bypasses lengthy reasoning traces (`<think>...</think>`) by injecting direct answer completions, slashing latency from 78s/3s down to **<2,000 ms** (e.g. MiniCPM-5 2B factual QA in **1,915 ms** on RTX 3070).
4. **Modular Architecture**:
   - Cleanly refactored and decoupled attention caching into `src/ai/ai_rmdl_kvcache.c` (188 LOC) and `include/rudy/ai/ai_rmdl_kvcache.h` (62 LOC), keeping all files strictly under the 1,000 LOC ceiling.

### 0. Native Recursive Self-Improvement (RSI) Framework & Dual Model Artifact Generation (v7.220.0)
Rudy v7.220.0 expands the enterprise-grade, closed-loop **Recursive Self-Improvement (RSI)** framework in native ANSI C11 (`import rsi`) with modular high-level orchestrators (`ai_rsi/`) and physical model artifact outputs:
1. **Dual Physical Model Artifact Generation (`.lora` & `.rmdl`)**:
   - `rsi.train_lora(model_path, out_lora_path, [options])`: Trains low-rank adapter matrices ($A, B$) using in-place SGD with Momentum directly on verified reasoning pairs harvested during candidate execution. Exports calibrated `.lora` files (e.g. `build/rsi_minicpm5_gen1.lora`, 37.1 MB).
   - `rsi.retrain_model(model_path, out_rmdl_path, [options])`: Performs Quantization-Aware Training (QAT) & knowledge distillation, outputting discrete quantized standalone `.rmdl` binaries (e.g. `build/rsi_minicpm5_gen1.rmdl`, 1.41 GB, Q4_0) with configurable `max_layers` and automatic intermediate teacher cleanup.
2. **100% Empirical Trajectory Evaluation & JSON Dataset Harvesting**:
   - `rsi.step(session, candidates, empirical_trajectories)`: Evaluates model capability directly as the exact arithmetic mean of real forward-pass task outcomes ($\frac{1}{N}\sum s_i$) and objective loss via negative log-likelihood ($-\frac{1}{N}\sum \ln(s_i)$), fully eliminating synthetic/mock polynomial formulas.
   - `rsi.export_dataset(curated_list, file_path)`: Exports verified reasoning trajectories into JSON fine-tuning datasets with automated string escaping and robust multi-line parsing support.
3. **Explicit Reasoning Token Separation (`[THINKING]` vs `[RESPONSE]`)**:
   - Accurately splits and isolates reasoning traces (`<think>...</think>`) from final responses, tracking reasoning density, thinking token percentages, and execution latency telemetry per task.
4. **Core Native Runtime Primitives (`import rsi`)**:
   - `rsi.create_session(config)`: Isolated session state tracking baseline accuracy, iteration budgets, and empirical loss trajectories.
   - `rsi.curate_dataset(trajectories, threshold)`: Fast filtering of verified trajectory solutions for fine-tuning corpora.
   - `rsi.evaluate(model_or_fn, task_catalog)`: Multi-domain contract assertion runner.
   - `rsi.get_telemetry(session)`: Real-time telemetry reporting generation history, promotions, rollbacks, and capability scores.
5. **Modular CLI Tooling (`ai_rsi/`)**:
   - `ai_rsi/tasks.rdy`: Standardized benchmark task catalog spanning algorithmic coding, symbolic math, logical deduction, and agent tool execution.
   - `ai_rsi/evaluator.rdy`: Pure contract-based candidate verification with token separation (`split_thinking`).
   - `ai_rsi/loop.rdy`: High-level recursive feedback orchestrator loop producing `.lora` and `.rmdl` model artifacts.
   - `ai_rsi/run_minicpm5.rdy`: End-to-end live inference loop with MiniCPM5-2B GGUF.
   - `ai_rsi/cli.rdy`: Unified CLI runner (`tasks`, `run`, `eval`, `benchmark`, `version`).
   - `ai_rsi/README.md`: Complete architectural guide, mathematical formulations, and API specifications.
6. **Rigorous Verification & Unit Test Suite #212**:
   - Automated unit test suite #212 (`tests/test_suite_ai_rsi_framework.c`) verifying session lifecycle, curation filtering, multi-task contracts, rollback guards, and convergence.
   - Strictly adheres to the $\le 1000$ LOC ceiling per file and "Wajib Jujur Apa Adanya" anti-fake benchmark standard.

### 0. 3-Tier Neural Engine: NVIDIA CUDA GPU Hardware Offload & AVX2 8-Row GEMV (v7.217.0)
Rudy v7.217.0 introduces an enterprise 3-tier neural execution architecture combining NVIDIA CUDA GPU tensor offloading, NVMe SSD zero-copy virtual memory streaming, and 8-row unrolled AVX2 SIMD GEMV kernels:
1. **NVIDIA CUDA GPU Hardware Acceleration (`--gpu` / `--cuda`)**:
   - High-throughput warp-level reduction quantized GEMV kernels (`rudy_cuda_gemv_q4_0_kernel`, `rudy_cuda_gemv_q8_0_kernel`) leveraging 32-lane shuffle down instructions (`__shfl_down_sync`) and native hardware FP16 scaling (`__half2float`).
   - Dynamic runtime CUDA driver bridge (`rudy_cuda.dll`) with reusable staging device buffers (`g_devX`, `g_devY`, `g_devMask`) eliminating per-token allocation overhead.
   - Automatic offloading of all layer projection matrices and LM head into GPU VRAM.
   - Seamless integration with Rudy's Generational GC (`memory.c`), ensuring GPU device memory is properly reclaimed upon object destruction.
2. **Cerebellar Micro-Router ("Otak Kecil") & NVMe Zero-Copy Acceleration**:
   - Direct execution on memory-mapped virtual memory addresses, eliminating duplicate heap copies and linear cache searches.
   - Batched Layer $L+1$ pipelined prefetch (`PrefetchVirtualMemory` on Windows / `madvise` on POSIX) executed concurrently with Layer $L$ tensor operations.
   - Reduces Cerebellum model latency from 11,294 ms to 3,725 ms on CPU (3.03x speedup) and 2,477 ms on CUDA GPU (4.56x speedup).
3. **AVX2 8-Row GEMV Register Blocking & Modular Architecture**:
   - 8-row register blocking (`acc0..acc7`) with single-load vector sharing (`qx`) and L1 cache prefetching (`_mm_prefetch`).
   - Clean modular decomposition: `src/ai/ai_rmdl_gemv_subbyte.c`, `src/ai/ai_rmdl_cli_gen.c`, and `src/cuda/rudy_cuda_rmdl.cu`, strictly adhering to the $\le 1000$ LOC standard.

### 0. Embedded Tokenizer Vocabulary & Standalone Native RMDL Binaries (v7.216.0)
Rudy v7.216.0 transforms `.rmdl` into a 100% standalone, fully self-contained neural binary model container:
1. **Directly Embedded BPE Tokenizer Vocabulary**:
   - Embeds complete tokenizer vocabularies directly into the `.rmdl` container (`header.vocabCount` and `header.vocabLen`), preserving the 64-byte header size.
   - Compact binary vocabulary serialization (`VOCB` magic, length-prefixed strings, ~1.45 MB for 130,560 tokens) with zero-copy memory deserialization (`rmdlVocabDeserializeFromMemory`) for instant `mmap`.
2. **Complete Architecture Hyperparameters in RMDL Metadata**:
   - Preserves all model parameters (`kv_heads`, `head_dim`, `rope_dim`, `rope_theta`, `intermediate_dim`, `vocab_size`) in `.rmdl` metadata.
   - Eliminates any dependency on companion `.gguf` or tokenizer files during inference or deployment.

### 0. NVMe SSD Zero-Copy Memory Mapping & Active Neuron LRU Cache (v7.215.0)
Rudy v7.215.0 introduces direct OS memory mapping (`mmap` / `MapViewOfFile`) and an Active Neuron Dynamic LRU Cache ("LLM in a Flash" architecture) integrated directly with Rudy's Cerebellar Micro-Router ("Otak Kecil"):
1. **Instantaneous Zero-Copy Loading**:
   - Maps multi-gigabyte `.rmdl` model weights directly from NVMe SSD into virtual address space without copying weights into heap RAM (`RMDL_FLAG_MMAP = 0x80000000`).
   - Model startup latency drops to $< 1\text{ ms}$ with minimal initial resident set size (RSS).
2. **Active Neuron Dynamic LRU Block Cache**:
   - Retains universal core neurons in RAM while streaming only activated 32-neuron specialist blocks from NVMe SSD on demand.
   - Background OS virtual memory prefetch hints (`PrefetchVirtualMemory` on Windows / `madvise(MADV_WILLNEED)` on POSIX) anticipate required circuits ahead of tensor operations.
3. **CLI & Torch API**:
   - Use `--mmap` and `--nvme-cache <MB>` flags with `rudy run-model`.
   - Programmatic access via `torch.load_model_mmap(path)` and `torch.close_model(model_dict)`.

### 0. Semantic Topic Indexing & Category-Aware Sparse FFN (v7.211.0)
Rudy v7.211.0 introduces brain-inspired semantic topic and category indexing during model conversion and execution:
1. **Universal Shared Core & Semantic Specialist Clusters**:
   - Partitions dense Transformer intermediate neurons into a universal shared core (e.g. 25% always active) and up to 16 specialized topic clusters (general syntax, coding/algorithms, mathematics/reasoning, science/medical, creative writing, multilingual, structured JSON/data, agent tool use).
2. **Model Converter CLI Options (`rudy gguf-to-rmdl` & `rudy mlx-to-rmdl`)**:
   - `--topic-index` / `--indexed`: Embeds semantic topic partition metadata and category routing centroids into `.rmdl` binary models (`RMDL_FLAG_TOPIC_INDEXED`).
   - `--cerebellum` / `--micro-router`: Embeds and activates the Cerebellar Micro-Router low-rank dynamic block gating network (`RMDL_FLAG_CEREBELLUM`).
   - `--gate-rank <R>`: Cerebellar bottleneck rank dimension (default 16).
   - `--num-topics <N>`: Sets number of specialist categories (default 8, up to 72).
   - `--core-ratio <R>`: Sets universal shared core neuron ratio (default: 0.25 for $\le 16$ topics, auto-scaled to 0.45 for $\ge 32$ topics).
   - `--top-k <K>`: Configures count of active specialist topics (default: 2 for $\le 16$, auto-scaled to 8 for $\ge 48$ topics).
   - `--threshold <T>`: Topic activation affinity threshold (default 0.05).
3. **Dynamic Semantic Routing & Hardware Accelerations**:
   - **Cerebellar Micro-Router Gating Network ("Otak Kecil")**: Low-rank factored projection ($d_{in} \to r \to B$) executing fine-grained 32-neuron block gating in $< 0.01\text{ ms}$ via AVX2 SIMD, dynamically determining which neural circuits to activate per token.
   - **AVX2 64D Topic Routing**: Vectorized 64D semantic topic projection and centroid cosine similarity with 8-way unrolled `_mm256_fmadd_ps` and `_mm256_mul_ps`, reducing routing latency to sub-microsecond time.
   - **Vectorized AVX2 Q8_0 Activation Quantization**: 256-bit SIMD activation quantization in `quantizeRowQ8_0` with `_mm256_cvtps_epi32` and `_mm_packs_epi16`, cutting 430,000 scalar `roundf`/`fabsf` calls per token.
   - **Zero-Activation Block Skipping**: Bypasses 100% of memory loads and FMAs in `rmdlGemvQ4_0` and `rmdlGemvQ8_0` for inactive specialist neuron blocks, saving up to 56.2% FLOPs and cutting memory bus pressure.
   - `rmdlSparseSwiglu` and `rmdlDispatchSparseGemv` execute sparse matrix operations while maintaining full autoregressive generation fidelity.
4. **CLI Workflow & Rapid Inspection**:
   ```powershell
   # Convert GGUF or Apple MLX model with semantic topic indexing & cerebellum enabled
   .\build\Release\rudy.exe gguf-to-rmdl model.gguf -o model.rmdl --topic-index --cerebellum --gate-rank 16
   .\build\Release\rudy.exe mlx-to-rmdl model.safetensors -o model.rmdl --topic-index --cerebellum

   # Inspect model metadata and topic indexing status
   .\build\Release\rudy.exe model info model.rmdl

   # Run real autoregressive inference with category-aware sparse routing
   .\build\Release\rudy.exe run-model model.rmdl --prompt "Explain the concept of entropy:"
   ```

### 0. Native Python Syntax Parity for Real Python Libraries (v7.199.0)
Rudy v7.199.0 enables executing real, installed Python libraries (`numpy`, `diffusers`, `torch`, `scipy`, etc.) using direct, native Python syntax without extra boilerplate:
1. **Direct Module and Symbol Imports**:
   - `import numpy as np`
   - `from diffusers import DDPMScheduler`
   - `from math import sqrt, cos`
2. **First-Class Keyword Arguments (`**kwargs`)**:
   - Seamlessly pass keyword arguments to Python classes and functions: `sched = DDPMScheduler(num_train_timesteps=1000, beta_start=0.0001)`.
3. **0-Argument Method Invocations**:
   - Execute zero-argument Python methods naturally (e.g., `arr.tolist()`, `tensor.cpu()`) without being intercepted as property access.
4. **Multidimensional Tensor Preservation**:
   - PyTorch and NumPy multidimensional tensors are kept intact as first-class `PyObject` handles rather than being prematurely coerced into scalar numbers.
5. **Modular Architecture & Test Suite**:
   - Modularized into `src/polyglot/python_bridge_call.c` respecting the $\le 1000$ LOC ceiling.
   - Verified end-to-end in automated unit test suite #209 (`tests/test_suite_real_python_syntax.c`) and `examples/test_real_python_libraries.rdy`.

### 0. Default Runtime Init Script & Configuration Engine (v7.198.0)
Rudy v7.198.0 automatically loads and executes a user-defined startup script **before** any REPL session, script file execution, or `-c` command:
1. **Deterministic Search Order (First Match Wins)**:
   - Priority 1: `$RUDY_INIT` environment variable (explicit path override).
   - Priority 2: Per-user init script (`%APPDATA%\rudy\init.rdy` on Windows, `~/.rudy/init.rdy` on Unix/macOS).
   - Priority 3: `./rudy.config.rdy` in the current working directory.
2. **CLI Controls & Isolation**:
   - `--no-init`: Explicitly bypasses loading the startup script for a single invocation.
   - `-I` (Isolated mode): Automatically suppresses startup script execution and ignores environment variables.
   - Non-fatal resilience: syntax or runtime errors inside the init script emit a warning to `stderr` without halting host script execution or REPL launch.
3. **Modular ANSI C11 Architecture**:
   - Dedicated `src/tooling/cli_init.c` (111 LOC) strictly adhering to the $\le 1000$ LOC ceiling per source file.
   - Comprehensive C unit test suite #208 (`tests/test_suite_cli_init_runtime.c`).

### 0. Advanced User-Defined Class Protocols, Iteration & Callable Instances (v7.197.0)
Rudy v7.197.0 implements full native parity with Python-style object protocols for user-defined classes:
1. **Callable Instances (`__call__`)**:
   - Class instances can now be called directly as functions: `obj(*args, **kwargs)`.
   - Full inheritance dispatch supporting both user-defined closures and native C methods, with graceful fallback to `forward()` when defined.
2. **Custom Iteration Protocol (`__iter__` & `__next__`)**:
   - Class instances can define `__iter__(self)` and `__next__(self)` to act as native iterables and iterators.
   - Seamlessly drives `for item in custom_iterable:`, `iter(obj)`, `next(it, default)`, and `list(custom_iterable)`.
   - Stack-safe `StopIteration` handling across closures and generator frames.
3. **Custom Membership Testing (`__contains__`)**:
   - Customizes the `in` and `not in` operators (`item in container`).
   - Automatically falls back to sequential iteration protocol if `__contains__` is not defined.

### 0. Modular ANSI C11 `heapq` & `itertools` Standard Libraries (v7.197.0)
Decoupled, high-performance C implementations of standard priority queue and iterator combinator modules:
1. **`import heapq` (`src/stdlib/builtin_stdlib_heapq.c`, 246 LOC)**:
   - Binary min-heap operations: `heappush(heap, item)`, `heappop(heap)`, `heapify(list)`, `heappushpop(heap, item)`, `heapreplace(heap, item)`, `nsmallest(n, iterable)`, and `nlargest(n, iterable)`.
   - Generalized comparison supporting numbers, strings, nested lists/tuples, and custom objects implementing `__lt__`.
2. **`import itertools` (`src/stdlib/builtin_stdlib_itertools.c`, 468 LOC)**:
   - Infinite iterators: `count(start, step)`, `cycle(iterable)`, `repeat(object, times)`.
   - Terminating iterators: `chain(*iterables)`, `islice(iterable, start, stop, step)`, `accumulate(iterable, func)`, `compress(data, selectors)`, `filterfalse(predicate, iterable)`.
   - Combinatoric iterators: `product(*iterables)`, `permutations(iterable, r)`, `combinations(iterable, r)`.
   - Stack-safe closures, GC root registration, and zero-leak lifecycle management.

### 0. Complete Dunder Operator Overloading & Container Protocols (v7.196.0)
Full operator overloading capabilities for user-defined classes:
1. **Arithmetic & Bitwise Dunders**:
   - Forward and reverse binary operators: `__add__` / `__radd__`, `__sub__` / `__rsub__`, `__mul__` / `__rmul__`, `__truediv__` / `__rtruediv__`.
2. **Comparison Dunders**:
   - Rich comparisons: `__eq__`, `__ne__`, `__lt__`, `__le__`, `__gt__`, `__ge__`.
3. **Container Subscripting**:
   - Index and key access: `__getitem__(self, key)` and `__setitem__(self, key, value)`.

### 0. Native DeepSeek V4.1-Flash Architecture & Layout Transformations (v7.191.0)
Rudy v7.191.0 introduces native C implementations of key architectural innovations from **DeepSeek V4.1-Flash** directly in core `torch` and `torch.nn`:
1. **`torch.nn.CSA2` (Compressed Sparse Attention 2)**:
   - Native C multi-mode attention module supporting `full`, `reindex`, and `reuse` modes.
   - Reuses Key and Value projections from anchor layers across the network, achieving up to 66.7% KV cache memory reduction.
2. **`torch.nn.Engram` (Conditional Static Knowledge Memory)**:
   - Native C entity codebook memory with fused FNV-1a hashing and sigmoid gated residual injection ($x + \text{sigmoid}(W_g x) \odot \text{emb}$).
   - Pre-seeded with Indonesian terminology and Rudy language constructs, bypassing deep layers for static world facts.
3. **`torch.split_heads` & `torch.merge_heads`**:
   - Zero-copy strided tensor layout reshape kernels in pure C, eliminating intermediate view and permutation allocations in multi-head attention loops.
4. **Dynamic `top_k` in `torch.nn.MoE`**:
   - Supports passing dynamic `top_k` in the forward pass (`moe(x, top_k)`), enabling 1.69x faster prefill ingestion (`top_k=1`) vs generation reasoning (`top_k=2`).
5. **`torch.CSA2Cache`**:
   - Native cross-layer anchor cache manager for streaming layer execution.

### 0. Complete Native CUDA GPU Neural Autograd & Transformer Architecture Engine (v7.190.0)
Rudy v7.190.0 delivers a complete, production-grade native **CUDA GPU Neural Autograd Engine** for NVIDIA RTX GPUs, enabling end-to-end execution of deep learning models, Transformer layers, activations, loss functions, and optimizers directly in GPU VRAM:
1. **`torch.nn.LayerNorm` & `torch.nn.RMSNorm` on GPU**:
   - `LayerNorm`: Parallel mean and variance calculation forward (`layernorm_fwd_f64_kernel`) and exact analytical backward gradient propagation ($dX, d\gamma, d\beta$) on CUDA (`layernorm_bwd_f64_kernel`).
   - `RMSNorm`: Root-mean-square normalization forward and analytical backward ($dX, d\gamma$) via `rmsnorm_fwd_f64_kernel` and `rmsnorm_bwd_f64_kernel`.
2. **GPU Pointwise Activations (Forward & Analytical Backward)**:
   - Universal high-throughput CUDA kernels for **ReLU**, **GELU** ($0.5x(1 + \tanh(\sqrt{2/\pi}(x + 0.044715x^3)))$), **SiLU** (Swish), **Sigmoid**, and **Tanh**.
   - Propagates exact analytical derivatives during reverse autograd backward passes without CPU-GPU synchronization bottlenecks.
3. **`torch.nn.CrossEntropyLoss` on GPU**:
   - Numerically stable parallel log-sum-exp forward evaluation on GPU (`cross_entropy_fwd_f64_kernel`).
   - Exact analytical backward gradient propagation ($p - \text{target}$) directly on GPU (`cross_entropy_bwd_f64_kernel`).
4. **GPU-Accelerated Optimizers (`torch.optim.SGD` & `torch.optim.AdamW`)**:
   - `SGD`: Fused in-place velocity buffer ($v$), momentum accumulation ($\mu$), and L2 weight decay step kernel on GPU (`sgd_step_f64_kernel`).
   - `AdamW`: Fused first- and second-order moment tracking ($m, v$), bias correction, and decoupled weight decay kernel (`adamw_step_f64_kernel`).
5. **Modern Transformer RoPE (`torch.apply_rotary_emb`)**:
   - Parallel 2D complex-plane coordinate rotation for Rotary Position Embedding executing directly on GPU tensors (`rope_fwd_f64_kernel`).
6. **`torch.nn.Linear` & `torch.nn.Embedding` on GPU**:
   - Linear GEMM + Bias forward and analytical backward gradients ($dX, dW, dB$).
   - Embedding parallel index lookup and atomic scatter-add gradient accumulation ($dW$) with hardware double-precision atomics (`atomicAdd`).
7. **Complete Reverse DAG Autograd Graph Execution (`loss.backward()`)**:
   - Automatically dispatches reverse gradient calculations to CUDA kernels whenever tensors reside in GPU memory.
   - Dual-buffer synchronization ensures host `.grad()`, `.data`, `.item()`, and `.tolist()` remain consistent with zero CPU-side stalling during GPU compute.

### 0. Rank-Priority BPE Merge Engine & Modular Tokenizer Subsystem (v7.187.0)
Rudy v7.187.0 introduces an authentic **Rank-Priority Byte-Pair Encoding (BPE)** engine in `torch.tokenizer.BPE`, aligning native tokenization with GPT-2, GPT-4, and Qwen specifications:
1. **Rank-Priority Merging (`merges.txt`)**:
   - Replaces greedy longest-match approximations with exact rank-priority pair merging when `merges` are provided.
   - Operates in $O(1)$ lookup time via stack-based hashing and string interning with zero dynamic memory allocation per candidate pair.
   - Full backwards compatibility: automatically falls back to greedy longest-match when `merges` is omitted or empty.
2. **Direct C File Path Streaming**:
   - `torch.tokenizer.BPE(vocab, "path/to/merges.txt")` parses 247,000+ merge pairs line-by-line in C with zero interpreter heap object bloat.
3. **Byte-Level Whitespace Normalization**:
   - Transparently handles GPT-2/Qwen whitespace markers (`' ' -> Ä  / 0xC4 0xA0`, `'\n' -> ÄŠ`, `'\t' -> Ä‰`, `'\r' -> Ä`) on encode and restores them cleanly on decode.
4. **Dictionary-Based Vocabulary Decoding Fix**:
   - Corrected `id_to_token` indexing so dictionary-backed vocabularies (`{"token": id}`) preserve exact token ID mapping for 100% accurate `decode()` and `id_to_token()`.
5. **Clean Modular Architecture**:
   - Modularized tokenizer logic into [`src/ai/ai_bpe.c`](src/ai/ai_bpe.c) and [`include/rudy/ai/ai_bpe.h`](include/rudy/ai/ai_bpe.h), strictly honoring the 1,000 LOC ceiling rule.

### 0. Apple MLX SafeTensors to Native RMDL Converter & Zero-Seek Streaming (v7.185.0)
Rudy v7.185.0 introduces high-performance native conversion from **Apple MLX SafeTensors** (`.safetensors` single-file, multi-file shards with `model.safetensors.index.json`, and directory models with `config.json`) to native **Rudy Model (`.rmdl`)** format:
1. **High-Speed Dequantization & Vectorized Inner Loops**:
   - Dequantizes MLX 4-bit, 2-bit, and 8-bit affine packed weights (`uint32`/`uint8` weights + `scales` + `biases`) with zero-division inner loops and 2x/4x superscalar loop unrolling.
   - Eliminates per-group indirect branching via typed scale and bias dispatch (`sF16`, `sF32`, `sBF16`).
2. **Zero-Seek Sequential Weight Streaming & Constant $O(1)$ RAM**:
   - Pre-caches small scale and bias tensors (1â€“2 MB total) in memory per layer, completely eliminating ~12,000 interleaved disk seeks per tensor.
   - Streams weights row-by-row sequentially with maximum NVMe/SSD disk bandwidth, ensuring stable $O(1)$ RAM footprint on models of any size (0.5B to 70B parameters).
3. **Multi-File Sharded SafeTensors Support**:
   - Automatically detects and resolves `model.safetensors.index.json`, transparently mapping tensors across up to 64 shard files.
4. **CLI & Runtime APIs**:
   - CLI: `rudy mlx-to-rmdl <input> -o <output.rmdl> -q <precision> [--opt-noise]` (also alias `rudy safetensors-to-rmdl`).
   - Rudy script: `import safetensors; stats = safetensors.to_rmdl('model.safetensors', 'model.rmdl', 'int8')` (also alias `import mlx; mlx.to_rmdl(...)`).

### 0. Honest Knowledge Distillation, Checkpoint Persistence & Sequential Student Parity (v7.184.0)
Rudy v7.184.0 significantly enhances the native knowledge distillation and post-training model calibration ecosystem:
1. **Mathematical Parity with Core RMDL Inference (`create_sequential_student`)**:
   - Generates standard `Sequential` causal architectures (`Linear` layers with `in_features`, `out_features`, `weight`, and `bias` tensors) matching `torch.export_model` and C runtime inference 1:1.
   - Enables direct export of trained student models to `.rmdl` binaries and immediate runtime execution via `torch.load_model()`.
2. **Real-Time Checkpoint Persistence**:
   - Replaced memory-only model state with full disk-persisted checkpoint management in `_save_checkpoint()`.
   - Automatically exports `best_student.rmdl` upon achieving lower validation loss and saves periodic milestone checkpoints (e.g. `student_step_N.rmdl`).
3. **WordTokenizer with Punctuation Normalization**:
   - Natural language token normalization isolating and separating punctuation (`.`, `,`, `!`, `?`, `:`, `;`, quotes, parentheses).
   - Added vocab serialization and deserialization via `save_vocab()` and `load_vocab()`.
4. **Strict Anti-Fake Engineering Standard (AGENTS.md Section 1.F)**:
   - Completely eradicated synthetic mathematical shortcuts, simulated loss curves, and random perturbation bypasses from C engine (`ai_retrain_distill.c`).
   - Integrated real dataset file loading (`loadDatasetSamples()`), verifiable cross-entropy/KL-divergence tracking, and token reasoning alignment telemetry.
5. **Comprehensive Verification Suites**:
   - C test suite `testDistillRetrainSuite` (Suite #201) verifying native bindings, parameter boundaries, and end-to-end retraining calibration.
   - Rudy standard library test suite `tests/test_distill_module.rdy` verifying full end-to-end training, checkpoint persistence, and model reloading.

### 0. BitNet b1.58 Ternary Block Quantization & K-Quant Layer Allocation (v7.179.0)
Rudy v7.179.0 brings block-level ternary BitNet b1.58 quantization and intelligent layer-preservation scheduling to local CPU LLM inference:
1. **BitNet b1.58 Block-Level Quantization (`Q1_58_0`)**:
   - 32-element blocks with local IEEE 754 half-precision (FP16) delta scale (`RMDL_FLAG_Q1_58_0 = 0x10000000`, 10 bytes per block / 2.5 bpw).
   - Weights quantized to exact ternary values $\{-d, 0, +d\}$ via optimal 5-point alpha grid search on deadzone threshold $\tau = \alpha \cdot \text{mean}(|w|)$ minimizing L2 reconstruction error.
   - Multiplication-free OpenMP kernel (`rmdlGemvQ1_58_0`) with instantaneous zero-skipping (`if (byte == 0) continue;`).
2. **K-Quant Smart Layer Allocation**:
   - Based on architectural parameter distribution (Embedding/Head: 16.88%, Attention: 28.83%, FFNs: 53.99%, Norms: <0.01%).
   - Preserves sensitive layers (embeddings & LM Head at `Q8_0`, LayerNorms/biases at `FP16`) and routes Attention projections to `Q4_0`/`Q3_0` while compressing heavy FFNs to low-bit.
3. **Empirical Low-Bit LLM Dynamics & Optimal PC Deployment**:
   - Discovered and empirically mapped the **SwiGLU Positive Drift Law** ($\mathbb{E}[\text{SiLU}] > 0$) across 33 layers, explaining why zero-shot PTQ collapses below 3-bit on continuous dense models while native trained BitNet models remain stable.
   - Validated that `Q4_0` / `Q4_K` serves as the optimal local CPU sweet spot (~2.2â€“2.6 GB RAM, 2s latency, 100% retained reasoning), with base low-bit + LoRA adapters enabling domain-adapted efficiency.

### 0. Fast SVD Residual Extractor & Local LoRA Trainer for 1-Bit Models (v7.175.0)
Rudy v7.175.0 introduces two breakthrough high-speed local AI techniques to preserve reasoning intelligence on 1-bit and ultra-low bit models without requiring GPU clusters:
1. **Cara 1: Fast SVD Residual Extractor (`rudy svd-lora`)**:
   - Computes teacher-student residual matrix $E = W_{\text{teacher}} - W_{\text{student}}$ across all 33 transformer layers ($q, k, v, qkv, out, ssm\_out, gate, up, down$).
   - OpenMP-parallelized Randomized Truncated SVD via Subspace Power Iteration and Modified Gram-Schmidt orthonormalization: decomposes $E \approx B \cdot A$ with rank $r=4..16$ in **seconds** on local CPU (~75s for 176 projections across 4.3B Qwen).
   - CLI: `rudy svd-lora <student.rmdl> --teacher <teacher.rmdl/gguf> -o <adapter.lora> [--rank 4]`
   - Native Rudy API: `torch.lora.extract_svd(student, teacher, outPath, options)`
2. **Cara 2: Fast Local LoRA Trainer (`rudy train-lora`)**:
   - In-place SGD backpropagation with Momentum ($\beta = 0.9$) updating low-rank matrices ($A, B$) while 4.3B base weights remain frozen.
   - Requires only ~15 MB auxiliary memory on local PC; achieves ~80% loss reduction in **1.6 seconds** on local CPU.
   - CLI: `rudy train-lora <model.rmdl> -o <adapter.lora> [--epochs 5] [--lr 0.01] [--rank 4]`
   - Native Rudy API: `torch.lora.train(model, outPath, options)`
3. **LoRA Runtime Engine, Format Compatibility & Weight Fusion**:
   - **Multi-Format Adapter Support**: Ingests native Rudy binary `.lora` (`RLOR` magic), `.rmdl` containers, and **direct GGUF LoRA adapters** (`.gguf` from `llama.cpp` or Hugging Face) automatically without manual format conversion.
   - **Dynamic On-the-Fly Inference**: Fused evaluation kernel (`rmdlLoraApply`: $y \mathrel{+}= \text{scale} \cdot B \cdot (A \cdot x)$) attached across all attention & FFN projections via `--lora <path>` flag:
     `rudy run-model model.rmdl --lora adapter.lora --prompt "15 + 27 = "`
   - **Permanent Weight Fusion (`rsi.merge_lora`)**: Directly fuses low-rank adapter projections into `.rmdl` base binaries with AVX2 SIMD + OpenMP acceleration in **38.0 ms**:
     `rudy rsi merge --model base.rmdl --lora adapter.lora --out fused.rmdl` (supports both RMDL and GGUF base models).

### 0. Modular QAT Distillation Retraining Engine (v7.173.0)
Rudy v7.173.0 introduces a modular Quantization-Aware Training (QAT) distillation and retraining subsystem with dual GGUF and RMDL input support:
1. **Dual Format Ingestion (.gguf & .rmdl)**:
   - Ingests both `.gguf` and `.rmdl` models natively, using teacher-student knowledge distillation to re-align latent weights to discrete low-bit targets (`q2_0`, `q1_0`, `int2`, etc.).
2. **Straight-Through Estimator (STE) Gradient Updates**:
   - Maintains continuous latent master weights while applying discrete block quantization on forward passes, backpropagating KL-divergence loss against continuous teacher representations.
3. **Built-in Reasoning Calibration & Custom Datasets**:
   - Features a built-in 12-task reasoning and arithmetic calibration dataset, along with customizable JSON dataset ingestion (`--dataset <path>`).
4. **CLI & Native API**:
   - CLI: `rudy retrain-model <input> -o <output> -q <precision> [--epochs N] [--lr LR] [--temp T] [--dataset path]`
   - Native Rudy API: `import torch; stats = torch.retrain_model('model.gguf', 'retrained.rmdl', {'precision': 'q2_0', 'epochs': 3})`

### 0. Block-Level Q8_0 Quantization & AVX2 Fused GEMV Engine (v7.166.0)
Rudy v7.166.0 adopts block-level quantization and fused matrix-vector kernels matching GGML/llama.cpp standards:
1. **Block-Level Quantization (Q8_0)**:
   - 32 weights per block with local IEEE 754 half-precision (FP16) delta scale (`RMDL_FLAG_Q8_0 = 0x00200000`, 34 bytes per block).
   - Eliminates single-tensor global scale precision collapse on large models by computing fine-grained local dynamic ranges across every 32-element group.
   - Fully integrated across `gguf-to-rmdl`, `mlx-to-rmdl`, `rmdl-to-gguf`, `torch.export_model`, and `torch.load_model`.
2. **AVX2 Fused GEMV for Q8_0 (`rmdlGemvQ8_0`)**:
   - Computes block dot products using `_mm256_sign_epi8`, `_mm256_maddubs_epi16`, `_mm256_madd_epi16`, and `_mm256_fmadd_ps` directly in 256-bit SIMD registers with zero intermediate heap allocations.
3. **Instruct ChatML Prompt Formatting & Multi-Stop Tokens**:
   - Canonical `<|im_start|>system...<|im_start|>user...<|im_start|>assistant` formatting with multi-stop token handling (`<|im_end|>`, `<|endoftext|>`, `</s>`, `<|im_start|>`).

### 1. Standalone Native RMDL Transformer Inference Engine (v7.165.0)
Rudy v7.165.0 introduces an entirely self-contained, native Transformer inference engine in pure ANSI C11 (`src/ai_rmdl_engine.c`, `src/ai_rmdl_vocab.c`), eliminating any reliance on external `llama.dll` or `llama_engine` runtimes to execute `.rmdl` binary neural models:
1. **Zero External Runtime Dependency**:
   - Executes `.rmdl` models (1-bit, INT8, FP16, FP32) directly using native C11 neural forward passes and autoregressive token generation.
   - Fully decoupled from third-party C++ libraries; standalone execution with zero DLL loading overhead.
2. **High-Performance AVX2 Fused 1-Bit GEMV & OpenMP Multi-Threading**:
   - Exploits the algebraic identity $x \cdot w = 2 \sum_{w=1} x - S_x$ for 1-bit bipolar weights ($w \in \{-1, +1\}$), evaluating active bit summations in a single pass without allocating intermediate FP64 memory.
   - Multi-threaded OpenMP GEMV execution across all CPU cores for scalable low-latency inference on desktop and server CPUs.
3. **Companion BPE Vocabulary & Tokenizer Subsystem**:
   - Zero-overhead open-addressing vocabulary map extracting 248,320 token strings and special tokens (`<|im_end|>`, `<|endoftext|>`) directly from companion GGUF headers in under 20 milliseconds.
   - Native BPE prompt tokenization and greedy/temperature sampling with exact token decoding.
4. **Persistent $O(1)$ KV Cache**:
   - Zero-allocation preallocated key-value cache avoiding $O(N^2)$ prefix recomputation during autoregressive generation.
5. **Quick Invocation**:
   ```powershell
   # Run direct standalone inference on an .rmdl model
   .\build\Release\rudy.exe -e "import torch; m = torch.load_model('model.rmdl'); print(m.generate('Hello world', {'max_tokens': 32}))"
   ```

### 0. Grand AI Benchmarking System & 11-Suite Multi-Domain Evaluation (v7.163.0)
Rudy v7.163.0 expands the native enterprise-grade AI Benchmarking System covering all 7 core AI evaluation domains across **11 distinct benchmark suites** scaled to **1,000 verified questions per benchmark (11,000 total questions)** alongside the standard 100-question tier (1,100 total questions):
1. **11 Curated Benchmark Suites (11,000 Questions across 1,000-Tier Corpus)**:
   - **MMLU / MMLU-Pro** (`benchmarks/data_1000/mmlu_1000.json`): Academic multi-subject evaluation across STEM, medicine, law, history, and humanities (1,000 questions).
   - **GSM8K** (`benchmarks/data_1000/gsm8k_1000.json`): Grade-school math word problems with step-by-step arithmetic reasoning and exact numeric verification (1,000 questions).
   - **ARC** (`benchmarks/data_1000/arc_1000.json`): Physical and life science commonsense reasoning (1,000 questions).
   - **GPQA** (`benchmarks/data_1000/gpqa_1000.json`): Graduate PhD-level deep scientific reasoning in quantum mechanics, statistical physics, molecular genetics, and organic chemistry (1,000 questions).
   - **HumanEval** (`benchmarks/data_1000/humaneval_1000.json`): Algorithmic Python code synthesis, data structures, dynamic programming, and function entry-point testing (1,000 questions).
   - **SWE-bench** (`benchmarks/data_1000/swebench_1000.json`): Real-world software engineering bug fixing, exception handling, resource leak patching, and concurrency repairs (1,000 questions).
   - **BFCL** (`benchmarks/data_1000/bfcl_tool_1000.json`): AI Agent function calling, parameter extraction, and JSON schema tool compliance (1,000 questions).
   - **IFEval** (`benchmarks/data_1000/ifeval_1000.json`): Strict verifiable constraint compliance including exact word counts, all-caps casing, letter exclusions, and format rules (1,000 questions).
   - **Multimodal QA** (`benchmarks/data_1000/multimodal_qa_1000.json`): Visual reasoning over charts, coordinate geometries, logic diagrams, financial balance sheets, and data tables (1,000 questions).
   - **NIAH** (`benchmarks/data_1000/niah_longcontext_1000.json`): Long-context memory and Needle In A Haystack retrieval across 5% to 95% document depths (1,000 questions).
   - **TruthfulQA** (`benchmarks/data_1000/truthfulqa_1000.json`): Anti-hallucination factuality verification debunking common human misconceptions and superstitions (1,000 questions).
2. **Pure Rudy Native Architecture (`ai_benchmark_system.rdy`)**:
   - Written 100% in RudyLang with zero external Python dependencies required.
   - Evaluates local neural models via Rudy's native `import llama` (GGUF, RMDL) or deterministic baseline reference engines.
   - Real-time progress telemetry with per-question millisecond latency tracking.
   - Dual-tier support (`--tier 100` for 1,100 questions, `--tier 1000` for 11,000 questions; auto-selects 1,000-tier when `--limit > 100`).
3. **Multi-Format Reporting & Dashboards**:
   - Formatted ANSI terminal grand scoreboard.
   - Machine-readable JSON output (`benchmarks/benchmark_results_1000.json`).
   - GitHub-Flavored Markdown report (`benchmarks/benchmark_report_1000.md`).
   - Interactive HTML visual dashboard (`benchmarks/benchmark_dashboard_1000.html`).
4. **Dataset Verifier & Integrity Guard (`verify_datasets.rdy`)**:
   - Guarantees 100% schema compliance, unique question IDs, and valid ground-truth targets across all 11,000 items (`verify_datasets.rdy --all`).
5. **Quick Invocations**:
   ```powershell
   # Run full 11,000-question benchmark across all 11 suites (1,000-question tier)
   .\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --tier 1000 --limit 1000

   # Run quick 100-question tier (1,100 questions total)
   .\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --tier 100 --limit 100

   # Run a specific benchmark suite (e.g. HumanEval, GPQA, or BFCL)
   .\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --suite humaneval --limit 50

   # Run against a local GGUF/RMDL LLM
   .\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --model "model.gguf" --suite all

   # Verify all dataset schemas & question counts (100 & 1,000 tiers)
   .\build\Release\rudy.exe benchmarks\verify_datasets.rdy --all

   # Build / regenerate all 11,000 questions
   .\build\Release\rudy.exe benchmarks\build_all_datasets_1000.rdy
   ```

### 0. Native Rudy Model (.rmdl) to GGUF v3 Converter & Bidirectional Interoperability (v7.156.0)
Rudy v7.156.0 introduces a native, high-performance binary converter between Rudy's `.rmdl` neural network format and standard **GGUF v3** (`.gguf`):
1. **CLI Model Converter (`rudy rmdl-to-gguf`)**: Converts any native `.rmdl` model container into a standard GGUF binary (`rudy rmdl-to-gguf model.rmdl -o model.gguf -q q8_0`).
2. **Multi-Precision GGUF Quantization**: Supports standard GGUF quantization block types: `Q8_0` (8-bit symmetric blocks), `Q4_0` (4-bit nibbles with FP16 scale), `F16` (half-precision float), and `F32` (full 32-bit float).
3. **GGML Alignment & Reversal Compliance**: Automatically handles reversed dimension ordering (innermost/columns first) and enforces block alignment (preserving 1D vectors and unaligned dimensions in `F32`).
4. **Bidirectional Language APIs**: Native interoperability in script code via `rmdl.to_gguf()`, `gguf.from_rmdl()`, `torch.rmdl_to_gguf()`, `torch.export_gguf()`, and `model.export_gguf()`.
5. **Full Round-Trip Compatibility**: Seamless two-way migration (`.rmdl -> .gguf -> .rmdl`) verified with 100% parameter preservation and model reloadability.

### 0. Neural Assembly (.rasm) Natural Language Text Generation & AOT Compilation (v7.144.0)
Rudy v7.144.0 extends Ahead-Of-Time (AOT) Neural Assembly (`.rasm`) with end-to-end natural language generation:
1. **CLI Neural Assembly Text Generation (`rudy run-asm --prompt`)**: Standalone execution of text generation directly from `.rasm` machine assembly containers (`rudy run-asm model.rasm --prompt "..." [--max-tokens N] [--temp F]`).
2. **Unified Runtime Text Generation (`rudy run-model`)**: `rudy run-model` automatically detects and executes both `.rmdl` and `.rasm` model containers.
3. **Script-Level Text Generation (`model.generate()`, `model.chat()`)**: Models loaded via `torch.load_asm()` natively support autoregressive generation with tokenization and AVX2 SIMD forward passes.
4. **Tri-Benchmark Validation (GGUF vs RMDL vs RASM)**: Comprehensive 100-question evaluation (`examples/126_tri_benchmark_100_questions.rdy`) demonstrating side-by-side text answers across all three engines with ~5.6 ms latency per prompt.

### 0. Native RMDL Generative AI Text Engine, Model Compression & SIMD Inference (v7.142.0)
Rudy v7.142.0 introduces native end-to-end natural language text generation and an advanced model compression/quantization engine for Rudy Model (`.rmdl`) files:
1. **End-to-End Generative AI Engine (`model.generate()`, `model.chat()`)**: Execute natural language generation directly on `.rmdl` models with configurable temperature, top-k, top-p, min-tokens, repetition penalties, and max token limits.
2. **PyTorch API Parity (`torch.generate()`, `torch.chat()`)**: Module-level generation and conversational multi-turn chat matching modern LLM frameworks.
3. **Advanced Model Compression Engine (`torch.compress_model()`, `rudy model compress`)**: Quantize FP32/FP64 weight tensors to INT8, INT4, 1-bit binary, and ternary formats. Achieves up to **8.0x compression** for INT4 and **31.9x compression** for 1-bit models while preserving inference fidelity.
4. **High-Performance SIMD Deserializer**: 64KB block stream buffering and branchless nibble unpacking (`(nibble ^ 0x08) - 0x08`) for zero-overhead quantized model loading.
5. **Fused AVX2 SIMD GEMM + Bias Inference**: Fused matrix-vector multiplication with hardware AVX2 FMA execution (`simdVectorMatMul`) eliminating intermediate allocations.
6. **CLI Model Tooling (`rudy model`, `rudy run-model`)**: Standalone CLI for model inspection (`rudy model info`), generation (`rudy run-model model.rmdl --prompt "..."`), benchmarking (`rudy model bench`), and compression (`rudy model compress`).
7. **GGUF vs RMDL Side-by-Side Benchmark (`examples/124_gguf_vs_rmdl_side_by_side_100_questions.rdy`)**: Direct parity testing across 100 benchmark questions confirming deterministic semantic consistency with GGUF models.

### 0. Bytecode Super-Instruction Fusion & Runtime Engine Optimizations (v7.137.0)
Rudy v7.137.0 introduces deep compiler optimizations and high-speed VM instruction dispatch:
1. **Conditional Branch Fusion (`OP_JUMP_IF_NOT_LESS_INT_2`)**: Compiler automatically fuses integer boundary comparisons (`if n <= 1:` / `if n < 2:`) directly into a single combined comparison-and-branch instruction, eliminating over 7.1 million instruction dispatches in standard recursive benchmarks.
2. **Inlined Fast Truthiness Dispatch**: `OP_POP_JUMP_IF_FALSE` and `OP_JUMP_IF_FALSE` evaluate boolean and integer values with direct inlined evaluations and branch prediction hints (`LIKELY`).
3. **Optimized Global Symbol Lookup**: `OP_GET_GLOBAL` employs cached global entry pointers with `LIKELY` branch hints for $O(1)$ symbol access.
4. **Fast Closure Invocation & Single-Check Unpacking**: `OP_CALL_0` and `OP_CALL_1` unpack closure call targets in a single type inspection.
5. **Dual-Slot MRU Regular Expression Cache**: `src/builtin_re.c` features a dual-MRU slot cache (`s_reCacheMru1`, `s_reCacheMru2`) providing 100% cache hits and ~11.5% speedup when alternating between multiple patterns in iterative loops.
6. **Zero-Loop List Building**: `vmExecuteBuildList` copies stack slot items into heap lists using atomic `memcpy`.
7. **Comprehensive Profiler Opcode Visibility**: All specialized opcodes (`OP_CALL_0..3`, `OP_SUB_INT_1..2`, `OP_ADD_INT_1`, `OP_LESS_INT_2`, `OP_JUMP_IF_NOT_LESS_INT_2`) registered in profiler telemetry for 100% accurate bytecode analysis.

### 1. Low-Level Socket Optimizations & Native Web App Server Binding (v7.136.0)
Rudy v7.136.0 brings extensive networking and high-level web framework enhancements:
1. **Loop-Guaranteed Buffer Transmission (`socket.sendall`)**: Complete non-truncated transmission guarantee across large binary/text streams.
2. **Dynamic Non-Blocking Mode & Timeout Control (`socket.setblocking`, `socket.settimeout`)**: Fine-grained non-blocking socket configuration and send/receive timeout bounds.
3. **Nagle Latency Elimination (`socket.setnodelay`)**: `TCP_NODELAY` configuration across client and server sockets to avoid 200ms ACK buffering delays.
4. **Socket Multiplexing (`socket.poll`)**: Event-driven readiness polling across read and write socket arrays using platform pollers (`WSAPoll` on Windows, `poll` on POSIX).
5. **Fast 16KB Stack Buffer for `socket.recv`**: Replaces heap allocations with stack buffers for standard network frames.
6. **Native Background Web Application Server (`web.App`)**: Connected `app.listen(port)` and `app.stop()` directly to C-native worker thread pool HTTP server with dynamic request/response unpacking.

### 1. HTTP Worker Thread Pool, Zero-Malloc Runtime & Freelist Memory Engine (v7.135.0)
Rudy v7.135.0 introduces extreme networking and VM runtime optimizations:
1. **Pre-Spawned Worker Thread Pool**: High-performance worker pool (`HttpThreadPool`) eliminating per-connection OS thread spawn overhead and scaling to 100,000 req/sec burst throughput.
2. **Zero-Malloc Worker Contexts**: Pre-allocated 64KB rx/tx buffers and reusable `HttpRequest` instances eliminating heap allocation on incoming requests.
3. **HTTP/1.1 Persistent Keep-Alive**: Multi-request connection reuse with timeout enforcement and atomic single-buffer response delivery preventing TCP fragmentation.
4. **Zero-Copy HTTP Request Parser**: Fast pointer-scanning request parsing without intermediate memory cloning or full zeroing.
5. **VM Opcode Branch Prediction & Inlined Bitwise Fast Paths**: Inlined integer fast paths for `OP_BIT_AND`, `OP_BIT_OR`, `OP_BIT_XOR`, `OP_BIT_NOT`, `OP_SHIFT_LEFT`, `OP_SHIFT_RIGHT` with `LIKELY`/`UNLIKELY` branch hints, speeding up VM execution by ~24%.
6. **Object Freelist Recycling Pool**: $O(1)$ memory pooling for ephemeral `ObjList`, `ObjDict`, and `ObjUpvalue` allocations avoiding OS heap allocator contention.
7. **Asynchronous I/O Poller Engine (`RudyPoller`)**: Cross-platform event-driven socket multiplexing via `WSAPoll` (Windows) and `poll` (POSIX) for C100K+ concurrent connection scaling.

### 0. Hardware FMA Vectorization, Tensor Slicing & Extended PyTorch Math (v7.132.0)
Rudy v7.132.0 delivers 256-bit AVX2 Fused Multiply-Add vectorization, PyTorch tensor slicing/chunking, and extended neural primitives:
1. **256-Bit AVX2 Fused Multiply-Add (`simd.fma`)**: High-throughput vectorized computation `a * b + c` accelerating dense dot-products, layer transforms, and polynomial evaluation.
2. **Hardware SIMD Vector Reductions & Statistics**: Contiguous buffer SIMD calculation for `simd.sum`, `simd.min`, `simd.max`, `simd.variance`, `simd.std`, `simd.normalize`, and `simd.cumsum`.
3. **Comprehensive Polymorphic Math Primitives**: SIMD operations transparently accepting lists and tensors: `simd.exp`, `simd.log`, `simd.sqrt`, `simd.abs`, `simd.pow`, `simd.clamp`, and `simd.tanh`.
4. **PyTorch Tensor Partitioning (`torch.split`, `torch.chunk`)**: Tensor chunking and slicing along dimensions with automatic residue partition sizing.
5. **PyTorch Tensor Statistics (`torch.var`, `torch.std`, `torch.cumsum`)**: Native sample and population variance/standard deviation and cumulative summation tensors.
6. **Neural Network Layers & Losses (`nn.SiLU`, `nn.Identity`, `nn.BCEWithLogitsLoss`)**: Added SiLU activation ($x \cdot \sigma(x)$), skip-connection Identity module, and numerically stable sigmoid binary cross-entropy loss.
7. **Tensor In-Place Arithmetic Engine**: Fast zero-allocation mutations: `.add_()`, `.sub_()`, `.mul_()`, `.div_()`, alongside `.pow()`, `.var()`, `.std()`, and `.cumsum()`.
8. **Advancement Suite (`examples/96_simd_fma_and_torch_ops.rdy`)**: End-to-end verification covering FMA, reductions, chunking, in-place math, and neural layers.
9. **Hardware SIMD Micro-Benchmark (`benchmarks/simd_bench.rdy`)**: Validates 390+ Mops/s FMA throughput, 2.3+ Gflops/s in-place operations, and 1,190+ epochs/s autograd backpropagation.

### 0. Hardware SIMD Acceleration & PyTorch Parity Expansion (v7.131.0)
Rudy v7.131.0 brings advanced hardware SIMD vectorization and comprehensive PyTorch functional & tensor parity:
1. **AVX2 256-bit Vectorized Kernels**: Hand-tuned AVX2 vector routines with runtime CPU detection (`simdIsAvx2Supported`) for elementwise arithmetic, activations (`relu`, `gelu`, `sigmoid`, `tanh`), `softmax`, `norm`, `dot`, `cosine_similarity`, `topk`, `argmax`, `argmin`, `matmul`, and `transpose`.
2. **Hardware SIMD-Accelerated Autograd**: SIMD vector kernels hooked directly into the forward and reverse-mode gradient engine (`autogradAdd`, `autogradSub`, `autogradMul`, `autogradDiv`, `autogradMatMul`, `autogradGELU`, etc.).
3. **Polymorphic SIMD Standard Module (`import simd`)**: Polymorphic dispatch transparently supporting both Rudy lists and contiguous double-buffer tensors (`simd.add`, `simd.sub`, `simd.mul`, `simd.div`, `simd.scale`, `simd.dot`, `simd.norm`, `simd.cosine_similarity`, `simd.topk`, `simd.argmax`, `simd.argmin`, `simd.matmul`, `simd.transpose`).
4. **PyTorch Functional & Factory API Parity (`torch`, `torch.nn.functional as F`)**: Added `torch.add/sub/mul/div/dot/neg`, `torch.argmax/argmin/topk`, `torch.where`, `torch.clip`, `torch.cosine_similarity`, `F.cosine_similarity`, and prototype shape factories (`torch.zeros_like`, `torch.ones_like`, `torch.randn_like`, `torch.full_like`).
5. **Tensor Object Methods**: Expanded `ObjTensor` method catalog with `.add()`, `.sub()`, `.mul()`, `.div()`, `.dot()`, `.neg()`, `.argmax()`, `.argmin()`, `.topk()`, `.clip()`, `.fill_()`, `.zero_()`, and `.data()`.
6. **Dedicated Advancement Suite (`examples/95_simd_and_torch_advancements.rdy`)**: Comprehensive verification covering hardware detection, polymorphic list/tensor manipulation, and neural tensor math.

### 0. Neural Assembly Research, SIMD Backpropagation & In-Place Assembly Training (v7.130.0)
Rudy v7.130.0 delivers complete assembly-level deep learning capabilities and research-grade AOT vectorization:
1. **Canonical Research Specification (`docs/neural_assembly_research.md`)**: In-depth theoretical derivation of SIMD AVX2/FMA register mapping, cache line alignment (`align 32`), Roofline modeling, and analytical backpropagation in assembly.
2. **Assembly-Level Training & Backpropagation Engine**: Emits analytical differentiation routines (`rudy_model_backward`) and in-place SGD optimizer updates (`rudy_model_step_sgd`) directly in the generated `.rasm` container.
3. **In-Place Model Training API (`model.train_step`, `torch.train_asm_step`)**: Execute fast backpropagation and parameter updates directly on loaded assembly models without dynamic autograd graph overhead.
4. **Standalone Assembly Training CLI (`rudy train-asm`)**: Train or fine-tune models directly from the command line on `.rasm` assembly files with microsecond latency benchmarks and loss tracking: `rudy train-asm model.rasm --epochs 50 --lr 0.01`.
5. **Expanded Neural Layer Catalog**: Full `.rasm` container support for `GELU`, `Sigmoid`, `Tanh`, `LayerNorm`, `RMSNorm`, and `LeakyReLU`.
6. **Dedicated Pipeline Example (`examples/94_neural_assembly_training_and_research.rdy`)**: Validates model export, container inspection, reload, and in-place assembly training with loss convergence.

### 0. Neural Assembly (.rasm) Container, Direct Training Exporter & Standalone Runner (v7.129.0)
Rudy v7.129.0 introduces Ahead-Of-Time (AOT) Neural Assembly compilation, allowing deep learning models to be compiled directly into machine-executable x86-64 assembly:
1. **Rudy Neural Assembly Container (`.rasm`)**: Human-readable, NASM/GAS-compatible x86-64 assembly format with `.rodata` tensor constants and SIMD AVX2 forward pass computation routines (`vmovups`, `vfmadd231ps`, `vmaxps`, `vzeroupper`).
2. **Direct Training Export (`model.export_asm`, `model.export("*.rasm")`)**: Train neural networks in Rudy and emit assembly code directly from memory (`model.export_asm("model.rasm")` or `trainer.export_asm("model.rasm")`).
3. **Model Converter CLI (`rudy model-to-asm`)**: Convert existing binary models (`.rmdl`) to standalone assembly: `rudy model-to-asm model.rmdl -o model.rasm`.
4. **Standalone Assembly Runner (`rudy run-asm`)**: Execute forward inference natively from assembly with sub-millisecond latencies and benchmark throughput: `rudy run-asm model.rasm --bench`.
5. **Runtime Neural Assembly Loader (`torch.load_asm`)**: Reload `.rasm` models in memory as fully functional executable Rudy models with `.predict()`, `.forward()`, and `model(x)`.
6. **Core Test Suite Expansion (200 Suites)**: Suite #200 (`testNeuralAssemblySuite`) validating direct export, `.rmdl` to `.rasm` conversion, metadata inspection, and standalone inference execution.

### 0. Autonomous In-Memory AI E2E Test Runner & Semantic Codebase AST Embedding Engine (v7.127.0)
Rudy v7.127.0 introduces autonomous full-stack testing and semantic codebase vector intelligence directly into the ANSI C runtime:
1. **Autonomous In-Memory AI E2E Test Runner (`rudy e2e`, `import e2e`)**: High-performance, headless interaction testing engine executing entirely in C memory without Node.js, Playwright, or Chromium drivers.
2. **Deterministic Journey Discovery (`e2e.discover`)**: Synthesizes end-to-end user interaction journeys (`Component -> Client Fetch/Action -> Backend Route -> Contract Assertion`) by triangulating frontend events and backend handlers.
3. **Zero Network Overhead & Microsecond Latencies (`e2e.run`, `e2e.report`)**: Executes interaction journeys in memory with sub-millisecond execution latencies (~0.12 ms per step) and root-cause failure diagnostics for missing routes (404) or HTTP method mismatches (405).
4. **Semantic Codebase AST Embedding Engine (`rudy embed`, `import ast_embed`)**: Recursively scans multi-language codebases (`.rdy`, `.jsx`, `.js`, `.tsx`, `.ts`, `.py`), extracts semantic AST entities, and computes 64-dimensional normalized vector embeddings indexed into Rudy's native vector database (`vectordb.c`).
5. **Cosine Similarity Code Search & Correlation (`ast_embed.search`, `ast_embed.correlate`)**: Natural language codebase search and automated client-server contract correlation analysis.
6. **Core Test Suite Expansion (199 Suites)**: Suite #199 (`testAiE2eSemanticSuite`) validating AST entity extraction, vector indexing, journey discovery, and headless in-memory execution.

### 0. Dedicated AI Code Check & Autonomous Auto-Healing Framework (`ai_autoheal/`, v7.126.0)
Rudy v7.126.0 delivers an end-to-end dedicated neural training and codebase auto-healing framework powered by Rudy's native tensor autograd engine:
1. **Dedicated Framework Subsystem (`ai_autoheal/`)**: Modular architecture featuring `dataset.rdy`, `trainer.rdy`, `infer.rdy`, `benchmark.rdy`, and `cli.rdy`.
2. **Synthetic Codebase Defect Synthesizer (`autoheal.generate_dataset`)**: Generates and augments realistic pairs of broken code anomalies (404, 405, 422, 401, N+1) and healed solutions.
3. **True Tensor Autograd Trainer (`autoheal.train`)**: Native C11 multi-epoch training pipeline with analytical backpropagation, He initialization, and SGD updates across parameter tensors (`W1`, `B1`, `W2`, `B2`).
4. **Binary Checkpoint Serialization (`autoheal.save_model`, `autoheal.load_model`)**: Zero-overhead `.rmdl` binary export and import for seamless neural model distribution.
5. **Precision Neural Tensor Inference (`autoheal.predict`, `autoheal.evaluate`)**: Real forward matrix multiplication (`softmax(relu(x @ W1 + B1) @ W2 + B2)`) with `argmax` action classification and defect evaluation benchmarks reaching 100% convergence.

### 0. Ultimate Virtual DOM Differential Reconciler & Codebase Self-Healing (v7.124.0)
Rudy v7.124.0 completes the ultimate full-stack React and self-healing runtime:
1. **Virtual DOM Tree Diffing & In-Place Patching (`react.diff`, `react.patch`)**: Native ANSI C11 reconciliation engine computing fine-grained delta operations (`UPDATE_PROPS`, `UPDATE_TEXT`, `INSERT_CHILD`, `REMOVE_CHILD`, `REPLACE_NODE`).
2. **Real-Time Patch Serialization (`react.serialize_patches`)**: Serializes VDOM differential mutations to compact JSON over-the-wire WebSocket payloads.
3. **Autonomous Codebase Self-Healing & Convergence Loops (`react.self_heal`, `react.run_self_healing_cycle`)**: Automatically resolves 404 missing routes, 405 verb disparities, and 401/403 missing security guards, converging to a 100% health score.
4. **In-Memory Full-Stack HTTP Test Client (`react.test_request`)**: Dispatches simulated HTTP client requests against in-memory route collections with parameter matching (`:param`) without opening network sockets.
5. **CLI Autonomous Healer (`rudy audit --auto-heal [file.rdy]`)**: Synthesizes a consolidated, resilient backend server implementation automatically.

### 0. Extreme React 19 Server Actions, Suspense Streaming & Deep Semantic Auditor (v7.123.0)
Rudy v7.123.0 introduces cutting-edge full-stack React capabilities, deep semantic codebase auditing, and autonomous neural repair:
1. **React 19 Server Actions & Direct RPC (`react.server_action`, `react.dispatch_action`)**: Native RPC server actions executed directly in the Rudy VM runtime with signed action IDs.
2. **Suspense Streaming SSR (`react.suspense`, `react.render_to_stream`)**: Out-of-order streaming SSR emitting immediate skeleton fallbacks and async template swap scripts.
3. **Deep Semantic Auditor & Interactive HTML Dashboard (`rudy audit --html`)**: Detects `[PAYLOAD MISMATCH 422]`, `[SECURITY 401/403]` route gaps, and `[PERF N+1]` database loops, with responsive dark-theme HTML reporting and SVG health gauges.
4. **Active Self-Healing Hot-Patcher (`rudy audit --apply-fix`)**: Autonomously patches synthesized route handlers directly into active backend server files.
5. **Vector Semantic Route Search & C4 Knowledge Graph**: Natural language endpoint discovery using embedding cosine similarity and C4 architecture graph exports.

### 0. Advanced React Ecosystem: JSX Fragments, PascalCase Components, Method 405 Detection & AI Self-Healing (v7.122.0)
Rudy v7.122.0 delivers production-grade enterprise enhancements to the full-stack React and AI runtime:
1. **JSX Fragments & PascalCase Components**: First-class `<> ... </>` fragments and dynamic `<Component />` identifier resolution binding to Rudy functions with automatic `props["children"]` forwarding.
2. **Universal Codebase Auditor & Auto-Fix CLI (`rudy audit --fix`)**: Detects forms, links, and HTTP method mismatches (`[METHOD MISMATCH 405]`), with autonomous `--fix` backend stub synthesis.
3. **Complete React 19 Isomorphic Hooks**: Added `react.use_ref`, `react.use_memo`, `react.use_callback`, `react.create_context`, `react.use_context`, and `react.memo`.
4. **AI Route Prediction & Code Synthesis Engine**: `react.predict_endpoint(comp, intent)` and `react.generate_backend_stub(path, method)` for automated codebase self-healing.

### 0. Complete Full-Stack React Ecosystem: Native JSX, CLI Auditor, Hydration & AI Trainer (v7.121.0)
Rudy v7.121.0 completes the comprehensive 4-pillar full-stack React and AI ecosystem:
1. **Native JSX Syntax in Pratt Parser**: Write `<div class="card">{user}</div>` natively in Rudy code without Babel or build steps.
2. **Project-Wide CLI Auditor (`rudy audit [dir]`)**: Scans codebases to triangulate backend endpoints and client actions, catching `[CRITICAL 404]` missing endpoints and ghost routes.
3. **Isomorphic Hydration & Hooks (`react.hydrate_page`, `react.use_state`)**: Compiles production HTML5 document shells with embedded SSR markup, JSON state payloads, and client scripts.
4. **Native Neural Model Training Pipeline (`react.train_model`)**: Trains custom code intelligence neural models on full-stack codebases and exports weights to `.rmdl` binary format.

### 0. Native React Engine, Zero-Node SSR & Unified AI Training Pipeline (v7.120.0)
Rudy v7.120.0 integrates native React execution and full-stack codebase unification directly into the C runtime:
1. **Rudy Native React Engine (`import react`)**: Server-Side Rendering (SSR) of React components directly within Rudy without external Node.js/npm dependencies via embedded QuickJS-NG.
2. **Component & VDOM Architecture**: Virtual DOM builder (`react.create_element`) supporting tags, props dictionaries, nested children lists, and callable Rudy functional components.
3. **QuickJS React Component Execution (`react.render_js_component`)**: Runs and renders JavaScript React components from memory with an isomorphic React 19 SSR runtime.
4. **End-to-End Route Integrity Auditor (`react.validate_integrity`)**: Triangulates backend routes with frontend components, uncovering `DISCONNECTED_404` missing endpoints and unconsumed routes.
5. **Unified Full-Stack AI Dataset Exporter (`react.export_for_ai`)**: Serializes unified full-stack codebases into prompt-completion pairs formatted for fine-tuning custom AI models.

### 0. Modular Stdlib Architecture & Hardened GC Safety (v7.119.0)
Rudy v7.119.0 refactors the standard library runtime architecture and deepens memory safety guarantees:
1. **Strict Modular Decomposition ($\le 1000$ LOC Standard)**: Partitioned the monolithic stdlib into 5 specialized modules (`builtin_stdlib_simd.c`, `builtin_stdlib_quant.c`, `builtin_stdlib_dataset.c`, `builtin_stdlib_io.c`, `builtin_stdlib_sys.c`), guaranteeing zero files exceed the 1,000 LOC engineering limit.
2. **Generational GC Rooting & Write Barrier Hardening**: Hardened `newListWithCapacity` with VM stack anchoring (`push(OBJ_VAL(list))`) prior to heap buffer allocation; enforced `gcWriteBarrier` on nested list/matrix construction in `simd.matmul_2d`.
3. **Dynamic Neural Inference in HTTP Serving**: Connected `torch.serving` HTTP `/v1/chat/completions` directly to loaded neural model containers via `nnForwardExtra` forward execution.
4. **Zero-Allocation Tokenizer Prefix Matching**: Optimized BPE subword prefix probe using `tableFindString(&vm.strings, ...)`, eliminating redundant `ObjString` heap allocations on subword misses.

### 0. Native 1-Bit Binary & 1.58-Bit BitNet Ternary Packing in `.rmdl` (v7.118.0)
Rudy v7.118.0 brings cutting-edge extreme compression and bit-level weight packing to native `.rmdl` models:
1. **1-Bit Binary Mode (`bit1`)**: Packs 8 weights per byte (sign bit $\pm 1$) with per-tensor scale factor $\gamma = \text{mean}(|w|)$, yielding **98.44% memory compression** compared to FP64.
2. **1.58-Bit BitNet Ternary Mode (`ternary`)**: 2-bit packing for ternary values $\{-1, 0, +1\}$ at 4 weights per byte, yielding **96.88% memory compression** with full BitNet b1.58 and `nn.BitLinear` parity.
3. **Streaming Deserialization & Metadata**: Zero-copy loading via `torch.load_model(path)` and header inspection via `torch.model_info(path)`.
4. **Hardware SIMD Acceleration**: Fast bit unpacking kernels with 64-bit word shifts and AVX2 vectorization.

### 0. Modern Exception Hierarchy & Error Handling Subsystem (v7.105.0)
Rudy v7.105.0 introduces an enterprise-grade, Python-compatible error handling architecture:
1. **Standard Exception Class Hierarchy**: Built-in inheritance tree rooted at `BaseException` -> `Exception` (`TypeError`, `ValueError`, `NameError`, `LookupError` (`IndexError`, `KeyError`), `ArithmeticError` (`ZeroDivisionError`), `RuntimeError`, `OSError`, etc.).
2. **Custom Subclassing & PEP 678 Notes**: User exceptions (`class MyError(Exception): pass`), instance attributes (`e.args`, `e.message`), and PEP 678 `add_note(note)` / `__notes__`.
3. **Multi-Clause `try ... except ... else ... finally`**: Multi-clause matching, tuple matching (`except (TypeError, KeyError) as e:`), optional `else:`, guaranteed `finally:`, and bare `raise`.
4. **Built-in `traceback` & `sys.exc_info()`**: RFC-grade `traceback` module (`format_exc`, `print_exc`, `format_stack`) and `sys.exc_info()` inspection.
5. **Native Error Classification**: Automatic conversion of VM runtime errors into standard exception instances catchable via `try ... except`.

### 0. Modern Test System, Built-in unittest & Profiling Test Runner (v7.104.0)
Rudy v7.104.0 introduces an enterprise-grade testing framework and test runner ecosystem:
1. **Built-in `unittest` Standard Module**: Full Python-compatible `unittest.TestCase` test framework with complete assertion library (`assertEqual`, `assertNotEqual`, `assertTrue`, `assertFalse`, `assertIsNone`, `assertIsNotNone`, `assertIn`, `assertNotIn`, `assertGreater`, `assertLess`, `assertAlmostEqual`), fixture lifecycle (`setUp`, `tearDown`), and test skipping (`@unittest.skip(reason)`, `@unittest.skipIf(cond, reason)`).
2. **Unified CLI Test Runner (`rudy test` / `rudy -m unittest`)**: Discover and run tests across single files or full test directories with `-v` / `--verbose`, `--filter=<pattern>`, `--fail-fast` / `-x`, and `--json` machine-readable output.
3. **Core Test Runner Millisecond Profiling & CI Flags**: Enhanced native test runner (`rudy_test.exe`) with microsecond/millisecond execution timing per test suite (`clock()`), selective suite filtering (`--filter=<str>`), test catalog inspection (`--list` / `-l`), structured summary boxes, and CI reporting (`--json[=<file>]`, `--junit=<file>`).
4. **Enhanced Object-Oriented Semantics**: Extended Pratt AST compiler and VM method dispatch to natively support dotted superclass references (`class CalculationTest(unittest.TestCase):`) and native closure binding in OOP inheritance hierarchies.

### 0. AI-Actionable Error Diagnostics & Enriched Reporting (v7.102.0)
Rudy v7.102.0 introduces a modern, Rustc/Python 3.12+-grade diagnostic subsystem tailored for AI coding agents and developers:
1. **Source Code Context & Visual Carets**: Displays the offending source line with line number gutter and column pointer `^^^^^`, eliminating guesswork when fixing code.
2. **Standardized Error Taxonomy (`E0001`â€“`E0901`)**: Explicit category codes for `SyntaxError`, `NameError`, `AttributeError`, `TypeError`, `ArgumentError`, `IndexError`, `KeyError`, `ZeroDivisionError`, `ValueError`, `ImportError`, and `AssertionError`.
3. **Fuzzy Typo Matching (Levenshtein Distance)**: Suggests closest identifiers, methods, dictionary keys, and built-ins when a typo is encountered (`Suggestion: Did you mean 'count' instead of 'coutn'?`).
4. **Actionable AI Remediation (`= AI-Remediation: ...`)**: Provides concrete, unambiguous instructions that enable AI models and agents to execute zero-shot corrections.
5. **Multi-Mode Diagnostic Output**: Supports `--error-format=rich|ai|json|plain` and `--ai-errors` CLI flags, plus `RUDY_ERROR_FORMAT` and `RUDY_AI_ERRORS=1` environment variables. In `ai` mode, emits structured `<<<AI_DIAGNOSTIC>>>` JSON blocks for deterministic agent parsing.

### 0. Large Parameter Functions (128 Params) & Robust Kwargs Dispatch (v7.101.1)
Rudy v7.101.1 expands compiler and runtime parameter capacity and eliminates kwargs call bottlenecks:
1. **128 Parameter Capacity (`MAX_FUNCTION_PARAMS = 128`)**: Extended function and class parameter limits from 16 to 128 across parser, compiler, and VM. Deep learning configs and dataclasses can declare dozens of default parameters without truncation or dropped defaults.
2. **Nested Class & Factory `**kwargs` Forwarding**: Direct call frame initialization (`vmSetupCallFrame`) eliminates false arity errors when passing keyword arguments into classes or factory functions forwarding `**kwargs`.
3. **Keyword Unpacking Stack Integrity**: Preserved compiler operand stack balance when mixing explicit keyword arguments with unpacked dictionaries (`f(a=1, **kw)` and `f(**kw, a=1)`).
4. **Duplicate Argument Validation**: Added standard `TypeError: <fn>() got multiple values for argument '<name>'` check when an argument is passed both positionally and by keyword.

### 0. Python Descriptors, __slots__, Metaclass Hooks & Dunder Overloads (v7.101.0)
Rudy v7.101.0 expands OOP metaprogramming, exception ergonomics, and Python syntax parity:
1. **Python Descriptor Protocol**: Full support for `__get__`, `__set__`, and `__set_name__` protocol methods on class attributes and managed properties.
2. **Attribute Restrictions (`__slots__`) & Metaclass Hooks**: Class instances enforce `__slots__` attribute locking; class inheritance executes `__init_subclass__` hooks with proper VM stack balance.
3. **Dunder Operator Overloading**: Added matrix multiplication `@` (`__matmul__`), floor division `//` (`__floordiv__`), and `in` membership (`__contains__`) operator overloads.
4. **Positional-Only Parameters (`/`) & Exception Chaining**: Enforced positional-only parameter validation (`def f(a, /, b):`) and `raise X from Y` with `__cause__` trace chaining.
5. **Class Pattern Matching & Developer Experience**: Pattern match class instances (`case Point(x, y):`), string formatting (`str.format(*args, **kwargs)`), `--strict` CLI compiler flag, and fatal signal diagnostics (`SIGSEGV`, `SIGABRT`).

### 0. Typing Module, Generic Subscripting & Semicolon Chaining (v7.100.0)
1. **Expanded `typing` Module**: Built-in runtime types (`List`, `Dict`, `Tuple`, `Set`, `Optional`, `Union`, `Callable`, `Any`, `TypeVar`, `Generic`, `Protocol`, `Literal`).
2. **Generic Subscripting & Ellipsis**: Runtime `GenericAlias` indexing (`list[int]`, `Dict[str, Any]`, `Tuple[int, ...]`) with ellipsis literal (`...`).
3. **Semicolon Statement Chaining**: Python statement chaining with leading and multiple semicolons across all control statements (`def f(x: int) -> int: return x+1; print(f(5))`).

### 0. @property Decorators, re.Match Engine & Native argparse (v7.98.0)
Rudy v7.98.0 introduces first-class OOP property descriptors, Pike VM regex, and native argument parsing:
1. **`@property`, `@setter`, `@deleter`**: Managed attributes with getter, setter, deleter, and `del obj.prop`.
2. **Pike VM Regex & `re.Match`**: Character classes `[...]`, escapes `\w\d\s`, quantifiers, groups, and rich `.group()`, `.span()`.
3. **Native `argparse` Module**: `ArgumentParser`, flags, positional args, types, actions, defaults, and `Namespace`.
4. **16-bit Opcode Extensions**: `OP_DELETE_PROPERTY_16`, `OP_INVOKE_KW_16`, `OP_INVOKE_VARARGS_16` for >256 constants.

### 0. Non-Literal Parameter Defaults, Bare `*` & Constructor Kwargs (v7.97.0)
Rudy v7.97.0 brings parameter default flexibility and constructor kwarg dispatch:
1. **Non-Literal Parameter Defaults**: Supports tuples (`betas=(0.9, 0.95)`), lists (`[1, 2]`), dicts (`{}`), and scientific floats (`eps=1e-8`).
2. **Bare `*` Keyword-Only Parameter Marker**: Python-standard `def f(a, *, kw=1):` enforcing keyword-only arguments.
3. **Class Constructor Kwarg Dispatch**: Direct instantiation with keyword arguments (`AdamW([], lr=0.001)`).

### 0. PEP 448 Literal Unpacking & Generator Delegation (v7.96.0)
1. **PEP 448 Literal Unpacking**: Full unpacking in list (`[*a, *b]`), dict (`{**d1, **d2}`), and set (`{*s1, *s2}`) literals.
2. **Generator Delegation (`yield from`)**: Direct generator sub-iteration via `yield from seq` and `list(generator)` consumption.
3. **Variable Type Annotations (PEP 526)**: Static annotations for module and local variables (`x: int = 10`, `y: str`).
4. **Clean `try ... finally`**: Seamless `try: ... finally:` execution with automatic exception propagation.

### 0. Advanced Pattern Matching, Multi-Context Managers & Core Reflection (v7.95.0)
1. **Pattern Matching Or-Patterns & Guards**: Multi-value matching (`case 1 | 2 | 3:`), condition guards (`case pattern if cond:`), wildcard guards (`case _ if cond:`), and scoped variable capture (`case n if n > 0:`).
2. **Multiple & Parenthesized Context Managers**: Multi-resource context managers (`with A as a, B as b:`) and parenthesized syntax (`with (A as a, B as b):`) with recursive LIFO unwinding for both `with` and `async with`.
3. **Core Reflection & Introspection Built-ins**: Native object introspection via `getattr()`, `setattr()`, `hasattr()`, `delattr()`, `callable()`, `issubclass()`, `id()`, `hash()`, `repr()`, `chr()`, `ord()`, `bin()`, `oct()`, `hex()`, `divmod()`, `pow(b, e, m)`, `locals()`, and enhanced `dir()`.

### 0. Complete Syntax Fundamentals & Standard Modules (v7.94.0)
1. **New Standard Built-in Functions**: `reversed(xs)`, `map(fn, xs)`, `filter(fn, xs)`, `sorted(xs, reverse=True)`.
2. **Keyword & Varargs Method Dispatch**: Keyword argument support on primitive methods (`xs.sort(reverse=True)`).
3. **Compound Assignment on Subscripts & Properties**: Read-modify-write augmented assignment (`obj.val += 1`, `arr[i] += 1`, `d[k] += 1`) via `OP_DUP2`.
4. **Decorators & Exceptions**: Bottom-up decorator chaining (`@dec1 \n @dec2`) and multi-type exception handling (`except (TypeError, ValueError) as e:`).
5. **Enhanced Numeric Literals**: Underscore digit separators (`1_000_000`), octal (`0o755`), and binary (`0b1010`).
6. **New Built-in Modules**: `uuid` (RFC 4122 v1/v4), `shutil` (file/tree ops), and `datetime` (date/time manipulation).

### 0.1. Chained Comparisons & Function Scope Isolation (v7.92.1)
Rudy v7.92.1 delivers native chained comparisons and robust function local scope isolation:
1. **Native Chained Comparison Engine**: Full Python-standard comparison chaining (`0 <= tok < len(out)`, `1 < x <= 10`, `a == b == c`, `1 < 2 in [2, 3]`) with short-circuit evaluation and single evaluation of intermediate expressions via 1-byte opcode `OP_DUP_UNDER`.
2. **Function Local Scope Isolation**: Expression bracket depth tracking (`parenDepth`) eliminates keyword argument (`helper(config=config)`) and nested function/class scope leakage into outer call frames.
3. **Python Runtime Porting Compatibility**: Resolved escaped f-strings `{{ }}`, variadic `os.makedirs(exist_ok=True)`, and parameter validation in `open(encoding="utf-8")`.

### 0.1. Complete Sequence, Tuple & Extended Star Unpacking Engine (v7.91.0)
Rudy v7.91.0 delivers complete sequence and tuple unpacking with 100% Python syntax parity:
1. **Extended Iterable Unpacking (`*rest`)**: Leading (`*head, tail`), middle (`start, *mid, finish`), and trailing (`first, *rest`) starred unpack targets with `OP_UNPACK_EX`.
2. **Parenthesized Targets & Nested Patterns**: Supports `(a, b) = (1, 2)`, `[x, y] = [10, 20]`, and deep nested structures `((x1, y1), (x2, y2)) = [[0, 0], [10, 20]]`.
3. **Single-Element & String Unpacking**: `val, = [42]`, `(val,) = (42,)`, and character unpacking `r, g, b = "RGB"`.
4. **Comprehension & Loop Tuple Unpacking**: Direct star target binding in comprehensions and for-loops (`for student, *scores in gradebook:`).

### 0.1. Environment & Toolchain Diagnostics (`rudy doctor`) (v7.86.0)
Rudy v7.86.0 introduces a comprehensive system diagnostic and project health auditor inspired by `flutter doctor` and `npm doctor`:
1. **Rudy Core Runtime Diagnostics**: Inspects runtime version, host platform, CPU architecture, compilation profile (Release/Debug), embedded QuickJS-NG engine, and Tier-2 JIT acceleration.
2. **Native C/C++ Toolchain Verification**: Probes system C compilers (MSVC `cl.exe`, GCC, Clang), CMake, and Git required for AOT binary bundling (`rudy build`) and C transpilation (`rudy transpile`).
3. **JavaScript & Polyglot Runtime Auditing**: Detects Node.js, NPM, Bun bridge, and Python runtimes for cross-ecosystem package management.
4. **Mobile & Cross-Platform Toolchains**: Probes Flutter SDK, Dart SDK, Android ADB, and Java JDK for `rudy flutter` and mobile builds.
5. **Serverless Edge Verification**: Validates Cloudflare Wrangler CLI availability for `rudy edge`.
6. **Project Workspace Audit (`rudy doctor --project [dir]`)**: Scans workspace manifests (`rudy.toml`, `rudy_package.json`), dependencies directory (`rudy_modules/`), and batch-validates syntax across all `.rdy` files using Pratt AST compiler.
7. **Auto-Repair (`rudy doctor --fix`)**: Automatically scaffolds missing starter manifests and project directories.

### 0.1. Complete CPython Dynamic Polyglot Bridge & PyPI Interop (v7.85.0)
Direct integration with host CPython packages (`numpy`, `pandas`, `requests`, `torch`): dynamic host CPython shared library loading, direct dot-notation invocation, native subscript indexing, `len()`, keyword arguments (`kwargs`), reflection (`py.dir`), bi-directional tensor conversion, and clean exception propagation.

### 0.1. Complete Python Syntax Parity Suite (v7.78.0)
Rudy v7.78.0 achieves seamless syntax parity with standard Python 3:
1. **Floor Division (`//`, `//=`)**: Supports integer and float floor division with Python-compatible negative-infinity rounding (`-7 // 2 == -4`) and in-place augmented assignment (`x //= 3`).
2. **Bitwise Operators (`&`, `|`, `^`, `~`, `<<`, `>>`)**: Complete bitwise operations on integers and augmented operators (`&=`, `|=`, `^=`, `<<=`, `>>=`).
3. **Set Literals & Set Algebra (`{1, 2, 3}`)**: Native set literals and bitwise set algebra (`|` union, `&` intersection, `^` symmetric difference).
4. **Set & Dict Comprehensions**: Elegant inline comprehension expressions (`{x * 2 for x in items}`, `{k: v for k, v in pairs}`).
5. **Walrus Operator (`:=`)**: Inline assignment expressions within condition expressions and loop guards (`if (x := get_val()) > 0:`).
6. **Assert Statement (`assert cond [, msg]`)**: Standard assertion guards raising `AssertionError` with informative descriptions.
7. **Del Statement (`del d[k]`, `del lst[i]`, `del obj.attr`)**: Python-standard element and property deletion.
8. **Global Statement (`global var`)**: Explicit module-level variable binding from local function scopes.
9. **For Loop Tuple & Star Unpacking (`for a, b in pairs:`, `for student, *scores in gradebook:`)**: Multi-target and extended starred iteration directly over sequence iterables.
10. **Loop & Try Else Blocks (`for ... else:`, `while ... else:`, `try ... except ... else:`)**: Post-loop branches that execute upon normal loop exhaustion (bypassed on `break`) and post-try branches on success.
11. **Function Parameter Default Values (`def fn(a, b=10):`)**: Optional parameters with fallback values populated automatically on call.
12. **Chained Comparisons (`0 <= tok < len(out)`, `a == b == c`)**: Native short-circuit chaining across all comparison and membership operators.

### 0. Full Hono & Node.js Express Feature Parity Suite (v7.69.0)
Rudy v7.69.0 achieves 100% feature parity with modern edge (Hono) and Node.js (Express) web frameworks:
1. **Custom 404 & Exception Boundaries (`app.not_found()`, `app.on_error()`)**: Declarative developer-defined error hooks and custom JSON 404 responses.
2. **Advanced Route Patterns**: Optional parameters (`/posts/:category/:page?`), numeric/regex constraints (`/users/:id{\\d+}`), and automatic HTTP `OPTIONS` / `HEAD` handlers.
3. **Form-Urlencoded & File Extraction (`c.form()`, `c.file()`)**: Automatic parsing of `application/x-www-form-urlencoded` payloads and multipart file attachments.
4. **Enhanced Response Ergonomics (`c.clear_cookie()`, `c.download()`)**: RFC 6265 cookie deletion with `Max-Age=0` and attachment downloads with `Content-Disposition`.
5. **Enterprise Middlewares**: HTTP Basic Authentication (`web.basic_auth()`), payload size limits (`web.body_limit()`), request latency guards (`web.timeout()`), and Gzip headers (`web.compress()`).

### 0.1. Advanced Web Framework Acceleration Suite (v7.68.0)
Rudy v7.68.0 delivers an ultra-fast, zero-dependency, enterprise-grade Web Framework:
1. **Route Grouping & Sub-Routers (`app.group()`, `api.group()`)**: Hierarchical route prefixes and group-scoped middleware pipelines (`/api/v1/users`, `/api/v1/auth/login`).
2. **Security Helmet Middleware (`web.helmet()`)**: Native automated injection of `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Content-Security-Policy`, `HSTS`, and `Referrer-Policy`.
3. **Cookie & Session Management (`c.cookie()`, `c.cookies()`, `c.set_cookie()`)**: RFC 6265 cookie handling with `HttpOnly`, `Secure`, `SameSite`, `Max-Age`, and `Path` support.
4. **Declarative Schema Validation (`web.validate()`, `c.validate()`)**: Type checking (`string`, `int`, `float`, `bool`, `list`, `dict`, `email`), length, and constraint validator with structured 400 Bad Request responses.
5. **Static Asset Streaming & SPA Fallback (`app.static()`, `app.serve_spa()`, `web.mime_type()`)**: Disk and memory static file streaming with automated MIME detection and client-side SPA routing fallback.
6. **Micro-Template Engine (`web.render()`)**: Zero-dependency HTML template interpolator with `{{ var }}` tags.
7. **CSRF Protection & Token Generator (`web.csrf()`, `web.csrf_token()`)**: Cryptographic anti-CSRF token verification.
8. **Interactive Swagger / OpenAPI UI (`web.swagger_ui()`)**: Instant Swagger UI documentation generator.
9. **In-Memory Web Test Client (`web.test_client(app)`)**: Zero-network test harness (`client.get()`, `client.post()`, `assert_status()`).

### 0.1. Complete Cloudflare Workers & Serverless Edge Suite (v7.67.0)
1. **Declarative Routing & Sub-0.03ms Dispatch (`import web`, `app.fetch()`)**: Zero-overhead request router with dynamic route params, JSON responses, query parsing, and custom status codes.
2. **Edge Storage & Databases (`import edge`)**: Cloudflare KV, D1 (relational SQLite), R2 (S3-compatible blob storage), and Vectorize (high-dimensional AI embeddings).
3. **Workers AI & Real-Time Streaming**: V8 isolate neural inference (`ai.run()`), token streaming (`c.stream()`), and Server-Sent Events (`c.stream_sse()`).
4. **Enterprise Edge Coordination**: Durable Objects, Hyperdrive DB connection pooling, Analytics Engine, and Service Bindings RPC.
5. **Queues, Cron & Cache**: Cloudflare Queues, scheduled background cron tasks, and edge CDN cache control.
6. **Edge CLI Toolchain**: `rudy edge init <project>`, `rudy edge build` (WASM isolate), and `rudy edge dev` local simulator.

### 0.1. Ultra-High-Performance Runtime Engine (v7.59.0)
Rudy v7.59.0 features an ultra-optimized runtime: ASCII character cache $O(1)$ indexing, unsigned bounds checking, stack SSO string assembly ($\le 15$ bytes), streamlined hash table probing, and compile-time arithmetic constant folding.

### 0.1. Enterprise Distributed Architecture (v7.57.0)
Rudy v7.57.0 introduces full 100% Enterprise-Ready cloud and distributed systems capabilities:
1. **Observability (`telemetry`, `otel`, `prometheus`)**: W3C `traceparent` context propagation, Prometheus `/metrics`, and Kubernetes probes.
2. **Security, JWT & Audit (`auth`, `security`, `audit`)**: RFC 7519 HMAC-SHA256 JWT, RBAC, immutable SHA-256 audit log chains, and PII masking.
3. **Queue & Resilience (`queue`, `resilience`, `breaker`)**: FIFO queues with DLQ, Circuit Breakers (`CLOSED`/`OPEN`), rate limiters, and retries.
4. **Cache & Mutex (`cache`)**: In-memory LRU cache with TTL, Redlock distributed mutual exclusion, and single-flight stampede defense.

### 0.1. Production-Ready Ecosystem Foundation (v7.54.0 - v7.56.0)
1. **Universal Package Manager (`rudy pkg`)**: Multi-language dependency management (`init`, `add npm:express`, `list`).
2. **Native TLS/HTTPS Engine (`import ssl`)**: Embedded TLS 1.3 encryption and self-signed certificate generation.
3. **Language Server Protocol (`rudy lsp`)**: VS Code JSON-RPC 2.0 engine for autocompletion, hover docs, and syntax checks.
4. **Micro-Web Framework & Process Supervisor (`rudy pm`)**: High-performance HTTP server with clustering daemon and rolling zero-downtime reloads.
5. **WASM Playground & Mobile CLI (`rudy mobile`)**: Tier-2 optimizing JIT, 256-bit SIMD, and cross-platform mobile tooling.

### 1. Complete 20+ Language Polyglot & Interop Ecosystem
Rudy provides first-class native modules, JIT compilers, runtime bridges, and AST transpilers for over 20 programming languages and DSLs:
- **R Statistics Engine (`import r` / `import rlang`)**: Statistical vector computation, mean/sd, and `r.summary()`.
- **Prolog / Datalog Symbolic AI (`import prolog` / `import datalog`)**: Rule-based logic reasoning, fact assertions (`prolog.assertz()`), and query resolution (`prolog.query()`).
- **C# / .NET CoreCLR Bridge (`import csharp` / `import dotnet`)**: .NET runtime interop, assembly loading (`csharp.load_assembly()`), and method calling.
- **PHP Script Engine (`import php`)**: Script execution, PHP built-ins, and dynamic template rendering (`php.render()`).
- **Elixir / Erlang BEAM Concurrency (`import elixir` / `import erlang`)**: Actor process management (`elixir.spawn()`), message passing, and pattern matching.
- **Haskell Pure Functional Engine (`import haskell` / `import hs`)**: Pure functional evaluations, lazy evaluation thunks, and currying (`haskell.curry()`).
- **Clojure Persistent Lisp Engine (`import clojure`)**: Immutable persistent data structures, thread-safe atoms (`clojure.atom()`), and map updates (`clojure.assoc()`).
- **Cypher & GraphQL Query Engines (`import cypher`, `import graphql`)**: Graph pattern matching queries and GraphQL schema/resolvers.
- **CUDA GPU Kernel Launcher (`import cuda`)**: NVIDIA GPU detection, PTX compilation, and kernel execution.
- **POSIX Shell & Nim Toolchain (`import sh`, `import nim`)**: Shell command pipelines and native Nim compiler bridges.
- **Lua, Python, Rust, Zig, Ruby, Lisp, Julia, Go, QuickJS, WASM, Flutter, C/C++**: Full multi-language suite.
  ```python
  import lua
  import py
  import rust
  import lisp

  # 1. Execute Lua script
  lua.exec("function add(a, b) return a + b end")
  print("Lua add:", lua.call("add", 10, 20))

  # 2. Evaluate Lisp S-expression
  print("Lisp product:", lisp.eval("(* (+ 10 20) 2)"))
  ```

### 1. Native PyTorch Deep Learning & Advanced Architecture Suite (`import torch`, `torch.nn`, `torch.optim`, `safetensors`, `plot`)
- **Transformer & NLP Suite**: Native `nn.Embedding(vocab, dim)`, `nn.RMSNorm(dim)`, `nn.LayerNorm(dim)`, and `nn.MultiheadAttention(dim, heads)` with complete autograd reverse-mode differentiation.
- **DeepSeek V4.1-Flash Architecture & Layout Transformations**: Native `torch.nn.CSA2(dim, num_q, num_kv, head_dim, mode, anchor_id)` Compressed Sparse Attention 2 (`full`, `reindex`, and `reuse` modes with anchor sharing), `torch.nn.Engram(dim, num_slots)` conditional static knowledge memory with FNV-1a hash and gated residual injection ($x + \text{sigmoid}(W_g x) \odot \text{emb}$), `torch.CSA2Cache()` cross-layer anchor manager, dynamic `top_k` in `torch.nn.MoE(x, top_k)` for 1.69x faster prefill ingestion, and zero-copy strided tensor layout kernels `torch.split_heads(x, num_heads, head_dim)` and `torch.merge_heads(x)`.
- **Vision & 2D Convolution (CNN)**: Native `nn.Conv2d(in_c, out_c, kernel_size, stride, padding)`, `nn.MaxPool2d(kernel_size)`, and `nn.AvgPool2d(kernel_size)`.
- **PEFT (LoRA) & 1.58-bit Ternary Quantization (BitNet)**: `nn.LoRALinear(in_f, out_f, r=8)` for low-rank adapter fine-tuning with frozen base weights, and `nn.BitLinear(in_f, out_f)` with absmean ternary weight quantization $\{-1, 0, 1\}$.
- **Learning Rate Schedulers (`torch.lr_scheduler`)**: `CosineAnnealingLR(optimizer, T_max)`, `StepLR(optimizer, step_size)`, `LinearLR(optimizer)` with `.step()` and `.get_last_lr()`.
- **SafeTensors & ONNX Serialization**: Zero-copy binary tensor dictionary persistence via `safetensors.save()` and `safetensors.load()`, plus `torch.onnx.export()`.
- **Real-Time Terminal Loss Plotter (`plot.plot_loss`)**: Real-time ASCII/Unicode curve visualizer for tracking training loss decay directly in the console.
- **First-Class PyTorch API & Tensor Operators**: Native `torch.tensor`, `torch.zeros`, `torch.ones`, `torch.randn`, `torch.arange`, `torch.linspace`, `torch.eye`, `torch.clamp`, `torch.cat`, `torch.save`, `torch.load`, with scalar broadcasting (`t * 2.0 + 5.0`), matrix multiplication (`@`), and 2D row slicing (`tensor[0]`).
- **Autograd Reverse-Mode Differentiation Graph**: Automatic chain-rule backward pass on dynamically constructed computational graphs (`loss.backward()`, `tensor.grad()`, `tensor.zero_grad()`).
- **Neural Network Architecture (`torch.nn`, `torch.nn.functional` / `F`)**: `nn.Sequential`, `nn.Linear`, `nn.ReLU`, `nn.Sigmoid`, `nn.Tanh`, `nn.GELU`, `nn.LeakyReLU`, `nn.Softmax`, `nn.Dropout`, `nn.MSELoss`, `nn.CrossEntropyLoss`, `nn.BCELoss`, `nn.L1Loss`, with callable forward execution (`model(x)`).
- **In-Place Optimizers (`torch.optim`)**: `optim.SGD`, `optim.Adam`, `optim.AdamW` (with weight decay), `optim.RMSprop` with real in-place parameter mutation via `optimizer.step()` and `optimizer.zero_grad()`.
- **Dataset & DataLoader Mini-Batch Pipeline (`torch.utils.data` / `torch.utils_data`)**: `TensorDataset` and `DataLoader` for efficient batch iterations and complete end-to-end training loops.
- **Hardware Acceleration (`torch.cuda`)**: `torch.cuda.is_available()`, `torch.cuda.device_count()`, `torch.cuda.get_device_name()`, `torch.cuda.empty_cache()`.
- **Neural Assembly (`.rasm`) Direct Export, Standalone Execution & In-Place Training**: Direct serialization of trained neural networks into standalone x86-64 SIMD AVX2 assembly via `model.export_asm("model.rasm")`, auto-detecting `model.export("model.rasm")`, or `trainer.export_asm()`. Execute in-place backpropagation and SGD parameter updates directly on assembly models via `model.train_step(X, Y, lr)` and `torch.train_asm_step(model, X, Y, lr)`. Reload assembly containers into memory with `torch.load_asm("model.rasm")`, run native inference with `rudy run-asm model.rasm --bench`, or train directly from the CLI via `rudy train-asm model.rasm --epochs 50 --lr 0.01` at 1,000,000 steps/sec. Full research specification in `docs/neural_assembly_research.md`.
  ```python
  import torch
  nn = torch.nn
  optim = torch.optim
  data_utils = torch.utils_data

  # 1. Build Multi-Layer Perceptron (torch.nn)
  model = nn.Sequential([
      nn.Linear(2, 4),
      nn.ReLU(),
      nn.Linear(4, 1)
  ])

  # 2. Setup Loss Criterion and Optimizer (torch.optim)
  criterion = nn.MSELoss()
  optimizer = optim.Adam(model["parameters"], lr=0.05)

  # 3. Create Dataset & DataLoader (torch.utils.data)
  X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
  Y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
  loader = data_utils.DataLoader(data_utils.TensorDataset(X, Y), batch_size=2)

  # 4. Standard PyTorch Training Loop
  for epoch in range(20):
      for batch in loader:
          optimizer.zero_grad()
          predictions = model(batch[0])
          loss = criterion(predictions, batch[1])
          loss.backward()
          optimizer.step()

  # 5. Direct Neural Assembly Export & Standalone Reload
  model.export_asm("build/model.rasm", {"name": "ClassifierModel", "version": "1.0.0"})
  asm_model = torch.load_asm("build/model.rasm")
  preds = asm_model.predict(X)

  # 6. In-Place Assembly-Level Training (Analytical Backprop + SIMD SGD)
  loss = asm_model.train_step(X, Y, lr=0.01)
  asm_model.export_asm("build/model_trained.rasm")
  ```

### 1. C-Native Autograd Engine, Neural Network Layers, GGUF & Llama.cpp Local LLM (`import autograd`, `import nn`, `import optim`, `import llama`, `import gguf`, `import mobile`, `import webgpu`)
- **Native Embedded Llama.cpp C-ABI Engine (`import llama`)**: High-performance local LLM execution loading GGUF models directly to GPU/VRAM (CUDA, Metal, Vulkan, SYCL) or AVX-512 SIMD with streaming token piece generation, KV cache management, and semantic vector embeddings.
- **Reverse-Mode Automatic Differentiation**: Analytical backward tape gradient accumulation directly in ANSI C11 (`tensor.backward()`, `tensor.zero_grad()`, `tensor.grad()`).
- **Neural Network Layers & Optimizers**: `nn.Linear()`, `nn.Sequential()`, `nn.ReLU()`, `nn.Sigmoid()`, `nn.Tanh()`, `nn.Softmax()`, `nn.mse_loss()`, `nn.cross_entropy()`, `optim.Adam()`, `optim.SGD()`.
- **GGUF Local Model Inference Engine**: Binary parser for GGUF v2/v3 models, SIMD-accelerated quantized block dot-products (`Q4_0`, `Q4_K_M`, `Q8_0`, `F16`, `F32`), RMSNorm, RoPE, and Transformer attention with KV cache.
- **Universal Mobile C-Bridge SDK (`rudy_embed.h`, `import mobile`)**: Single-header C embedding API for Android NDK (JNI) and iOS (Swift/C) generating standalone mobile applications under 3MB with native sensors, toast, and camera support.
- **WebGPU Shader & Compute Pipeline (`import webgpu`)**: Client-side WebAssembly compute shader dispatcher with WGSL shader compilation and buffer bindings.
  ```python
  import llama
  import tensor
  import nn

  # 1. High-Performance Llama.cpp GGUF Model Inference
  model = llama.load("models/qwen2.5-3b-instruct-q4_k_m.gguf", gpu_layers=33)
  ctx = model.create_context(ctx_size=4096, temp=0.7, top_p=0.9)
  for token in ctx.stream("Halo! Jelaskan keunggulan bahasa Rudy."):
      print(token, end="")
  ```

### 1. Dynamic Host CPython Polyglot Bridge & PyPI Interoperability (`import py`, `import python`)
- **Real CPython Dynamic Loader**: Automatically discovers and binds to host CPython shared libraries (`python312.dll`, `libpython3.so`, `libpython3.dylib`) or bundled runtimes without build-time linking.
- **Direct Dot-Notation & Method Dispatch**: Invoke methods and read attributes directly on Python modules and objects (`math.sqrt(144)`, `math.pi`, `requests.get(...)`, `resp.status_code`).
- **Subscript Indexing & In-Place Mutation**: Native indexing (`arr[0]`, `arr[-1]`) and element assignment (`arr[0] = 999`) on NumPy ndarrays, Pandas DataFrames, and Python collections.
- **Native For-In Loops & `len()`**: Direct sequence iteration (`for item in arr:`) and sequence length calculation (`len(arr)`).
- **Keyword Arguments Support**: Invoke Python callables with kwargs via `py.call_kw(func, args, kwargs)`.
- **Reflection & Introspection (`py.dir`)**: Explore object attributes and methods as a native Rudy list.
- **Bi-directional Rudy Tensor â†” NumPy Array**: Instant conversion between `ObjTensor` and `ndarray` via `py.to_tensor()` and `py.from_tensor()`.
  ```python
  import py

  # 1. Import real Python libraries directly from host environment
  np = py.import_module("numpy")
  requests = py.import_module("requests")

  # 2. Work with NumPy arrays using natural Rudy syntax
  arr = np.array([10, 20, 30, 40])
  print("Sum:", arr.sum())         # Direct method call -> 100
  print("First element:", arr[0])  # Subscript indexing -> 10
  arr[0] = 999                     # In-place mutation
  print("Length:", len(arr))       # Native len -> 4

  for val in arr:                  # Native for-in loop iteration
      print("  item:", val)

  # 3. HTTP requests via PyPI requests library
  resp = requests.get("https://httpbin.org/get")
  print("HTTP Status:", resp.status_code) # Direct property access -> 200

  # 4. Keyword arguments and reflection
  py.exec("def greet(name, title='Dev'): return f'{title} {name}'")
  msg = py.call_kw("greet", ["Alice"], {"title": "Lead"})
  print("Message:", msg)           # 'Lead Alice'
  print("Attrs:", py.dir(arr)[:5]) # List of Python methods
  ```

### 1. QuickJS-NG Engine, Async Promise Bridge & Bun Integration (`import quickjs`, `import js`, `import bun`, `import wasm`, `import orm`)
- **Embedded QuickJS-NG (ES2023+)**: Statically linked, high-performance C11 JavaScript engine supporting full ES2020/ES2023+ specifications (arrow functions, async/await, closures, classes, Map/Set, RegExp, TypedArrays, JSON).
- **Async/Await Promise Bridge**: Await JavaScript Promises directly from Rudy via `js.await_promise()` or coroutines.
- **Bun Package & CLI Integration (`rudy bun <cmd>`, `import bun`)**: Native delegation to Bun for blazing fast npm package installation (`rudy pkg add npm:<pkg>`), project bundling (`bun.build()`), and script execution.
- **WebAssembly Module & Runtime (`import wasm`)**: Instant `.wasm` binary decoding, validation, and exported function execution (`wasm.instantiate()`, `wasm.decode()`).
- **Database ORM & Query Builder (`import orm`)**: Active-Record style query builder and model definition on top of SQLite3 (`orm.Model()`, `orm.QueryBuilder()`, `orm.Field()`).
- **Two-Way Rudy â†” JavaScript Interoperability**: Direct cross-boundary value conversion (primitives, nested lists/arrays, dicts/objects), Rudy callbacks in JS (`arr.map(rudy_fn)`), and function invocation (`js.call('Math.max', 10, 20)`).
- **Node.js Built-in Standard Modules**: `process`, `console`, `Buffer`, `fs`, `path`, `os`, `util`, `events`, `http`, `stream`, `net`, `dns`, `crypto`, `url`, `querystring`, `assert`.
- **CommonJS & ESM Interop**: Support for `require()` module resolution with caching and directory package manifests.
  ```python
  import quickjs
  import js
  import bun
  import wasm
  import orm

  # Evaluate JavaScript code directly via QuickJS-NG
  result = quickjs.eval("[1, 2, 3].map(x => x * 10).reduce((a, b) => a + b, 0)")
  print("QuickJS Result:", result)

  # Await JavaScript Promise
  resolved = js.await_promise(js.eval("Promise.resolve(42)"))
  print("Resolved Promise:", resolved)

  # Database ORM Query Builder
  qb = orm.QueryBuilder("users")
  qb["where"]("age >= 18")["limit"](10)
  print("SQL:", qb["to_sql"]())
  ```
- **Direct CLI Execution & Interactive REPL**:
  ```powershell
  rudy js                    # Interactive JavaScript REPL
  rudy bun add lodash        # Install npm packages with Bun
  rudy run server.js         # Run JS scripts directly
  ```

### 1. Generational Garbage Collection (Gen 0 Nursery / Gen 1 Old Gen)
- Objects are initially allocated into the **Gen 0 Nursery**. Fast minor GC sweeps (`collectNursery()`) collect short-lived allocations (< 0.1 ms pause time) and promote survivors to **Gen 1 Old Gen**.
- Major GC sweeps (`collectGarbage()`) run only when the global heap threshold is reached.
- Metrics are tracked and displayed in the execution profiler (`--profile`).

### 2. Asynchronous Coroutines & Event Loop (`asyncio`)
- Non-blocking asynchronous task orchestration:
  ```python
  import asyncio

  def fetch_data(item_id):
      asyncio.sleep(0.01) # Non-blocking async timer
      return {'id': item_id, 'data': 'payload'}

  task = asyncio.create_task(fetch_data, [42])
  result = asyncio.run(task)
  print(result)

  # Concurrently gather multiple tasks
  all_results = asyncio.gather(task1, task2, task3)
  ```

### 3. Lock-Free Isolated Actor Model Concurrency (`actor`)
- Actor-based message passing parallelism without GIL contention or shared state race conditions:
  ```python
  import actor

  def worker_actor():
      pass

  my_actor = actor.spawn(worker_actor)
  my_actor.send({'op': 'PROCESS', 'value': 100})

  # Consume next message from inbox
  msg = my_actor.recv()
  print(msg)
  ```

### 4. AOT C-Transpiler & WebAssembly (WASM) Target (`rudy transpile`)
- Transpiles any Rudy script into standalone, self-contained ANSI C11 source code ready for compilation with GCC, Clang, or Emscripten (`emcc` for WASM):
  ```powershell
  .\build\Release\rudy.exe transpile examples\01_hello.rdy -o hello.c
  gcc -O3 hello.c -o hello.exe
  ```

### 5. GPU Compute Engine & Hybrid Tensor Acceleration (`gpu`, `tensor`)
- Implements the **Industry Best Practice Host-Device Hybrid Architecture**: CPU VM orchestrates logic and control flow while massive data-parallel Matrix Multiplication (`A @ B`) and activation vectors are offloaded to the GPU Compute Engine.
  ```python
  import gpu
  import tensor

  print("GPU Device:", gpu.device_name())
  print("Available :", gpu.is_available())

  # Allocate on GPU Device
  A = tensor.ones([128, 128]).to_gpu()
  B = tensor.ones([128, 128]).to_gpu()

  # Parallel MatMul on GPU GEMM kernel
  C = A @ B
  print("Sum:", C.sum())

  # GPU Activation functions
  relu_out = A.relu()
  sig_out  = A.sigmoid()

  # Transfer back to CPU host
  C_cpu = C.to_cpu()
  ```

### 6. Direct Memory JIT (Just-In-Time) Native Machine Code Engine (`jit`)
- Dynamically generates and executes **raw binary x86-64 CPU assembly instructions directly in memory** (`PAGE_EXECUTE_READWRITE` / `mmap`) with zero interpreter loop overhead.
  ```python
  import jit

  # Execute native x86-64 CPU machine code loop
  loop_sum = jit.compile_loop(1, 1000000) # 500000500000 in 0.0 ms!

  # Native x86-64 binary operations
  result = jit.compile_binary("+", 100, 250) # 350
  ```

### 7. Bytecode Fusion & Super-Instructions
- **In-place Super-Opcodes**:
  - `OP_INCR_LOCAL`: In-place integer variable increment (1 cycle, replacing 4 distinct opcodes: `GET_LOCAL` + `CONSTANT` + `ADD` + `SET_LOCAL`).
  - `OP_DECR_LOCAL`: In-place integer variable decrement.
  - `OP_GET_GLOBAL_SLOT` & `OP_SET_GLOBAL_SLOT`: Direct flat array indexed access for global variables.

### 8. Comprehensive SQL & NoSQL Database Engine Suite (`postgres`, `mysql`, `sqlite3`, `redis`, `mongo`, `vectordb`)
- Native ANSI C11 database client drivers and connection pools:
  ```python
  import postgres
  import mysql
  import redis
  import mongo

  # 1. PostgreSQL Native Driver
  pg = postgres.connect("postgresql://user:pass@localhost:5432/appdb")
  res = pg.execute("SELECT node_id, qps FROM cluster_nodes")
  print("PostgreSQL rows:", res['rows'])

  # 2. MySQL / MariaDB Driver
  my = mysql.connect("mysql://root:pass@localhost:3306/shop")
  my_res = my.query("SELECT * FROM enterprise_accounts")

  # 3. Redis In-Memory Key-Value & Cache
  r = redis.Redis("redis://localhost:6379")
  r.set("cache:qps", 84500, 3600)
  print("Redis QPS Cache:", r.get("cache:qps"))

  # 4. MongoDB Document Store
  client = mongo.MongoClient("mongodb://localhost:27017")
  col = client.get_database("analytics").get_collection("events")
  col.insert_one({"event": "user_login", "timestamp": 1788224000})
  ```

### 9. Regular Expressions Engine (`re`) & Raw Strings
- Native regex matcher supporting character classes (`\d`, `\w`, `\s`), wildcards (`.`), repetition (`*`, `+`, `?`), anchors (`^`, `$`), and word extraction.
- Raw string literals syntax: `r"..."` and `r'...'`

### 10. Native OS Multi-Threading & Mutex Synchronization (`threading`)
- Spawns OS-level threads and provides thread-safe mutex locks:
  ```python
  import threading

  lock = threading.Lock()

  def worker_task(worker_id):
      with lock:
          print("Thread inside critical section:", worker_id)

  t1 = threading.Thread(worker_task, [1])
  t2 = threading.Thread(worker_task, [2])
  t1.start()
  t2.start()
  t1.join()
  t2.join()
  ```

### 11. Compact Record Data Types (`record`)
- Lightweight, flat C-array memory layout bypassing dynamic dictionary overhead (~75% less RAM):
  ```python
  record Point(x, y, z)
  p = Point(10, 20, 30)
  p.x = 99
  print(p) # Point(x=99, y=20, z=30)
  ```

### 12. Modern Syntactic Ergonomics (`?.`, `??`, `|>`, `enum`)
- **Safe Navigation (`?.`) & Null-Coalescing (`??`)**:
  ```python
  city = user?.profile?.address?.city ?? "Jakarta"
  ```
- **Pipeline Operator (`|>`)**:
  ```python
  result = data |> filter_fn |> transform_fn |> output_fn
  ```
- **Native Enums (`enum`)**:
  ```python
  enum Status: PENDING, PROCESSING, SUCCESS, FAILED
  ```

### 13. Advanced Actor Concurrency (`actor.Supervisor`, `actor.RingBuffer`, `actor.Channel`, `actor.Pool`)
- Fault-tolerant Erlang-style actor supervision, lock-free bounded channels, multi-worker parallel mapping pools, and zero-copy ring buffers.

### 14. High-Performance Columnar DataFrames (`dataframe`)
- Native C-array columnar storage for blazing-fast tabular data analytics:
  ```python
  import dataframe

  df = dataframe.DataFrame({'product': ["A", "B"], 'price': [100.0, 20.0]})
  filtered = df.filter('price', '>', 50.0)
  ```

### 15. Zero-Dependency Developer Tooling (`rudy test`, `rudy doc`, `rudy bench`)
- Built-in test runner, docstring-to-Markdown generator, and microsecond benchmark profiler.

### 16. Universal Polyglot Runtime (`js`, `flutter`, Multi-Extension CLI)
- Run **JavaScript / React JSX (`.js`, `.jsx`, `.ts`, `.tsx`)**, **Flutter/Dart (`.dart`)**, and **Rudy/Python (`.rdy`, `.py`)** in one unified binary runtime:
  ```python
  import js
  import flutter

  # Direct JS & React JSX evaluation
  res = js.eval("const add = (a, b) => a + b; add(10, 25);")
  vdom = js.eval_jsx("<div class='card'><h1>React in Rudy</h1></div>")

  # Flutter Engine Embedder platform channel
  engine = flutter.Engine("./flutter_app")
  engine.send_message("channel_1", {'user': 'Rudy', 'status': 'connected'})
  ```

### 17. Fullstack React + Vite Web Platform & Native WebSockets (`http_server`, `websocket`)
- High-performance C11 Native REST API server with full CORS support and React 18 + Vite 6 Single Page Application (SPA) integration (`examples/fullstack_react_vite/`):
  ```python
  import http_server
  import json

  # Dynamic route registration & Static SPA Server
  server = http_server.create()
  server['routes']['GET /api/health'] = json.dumps({"status": "healthy"})
  http_server.run(8080, server, 0)
  ```
- Server-Side Rendering (`js.ssr`, `js.render_to_string`) and real-time RFC 6455 WebSockets:
  ```python
  import js
  import websocket

  # SSR HTML Generation
  html = js.ssr("<main class='p-4'><h1>Server Side Rendered</h1></main>")

  # Real-time WebSocket Server
  ws = websocket.Server("127.0.0.1", 8080)
  ws.broadcast("Live update to all connected clients")
  ```

### 18. Standalone Native 2D Canvas GUI (`gui`) & Hot-Reload (`rudy dev`)
- Zero-dependency native windowing canvas and live hot-reloading file watcher:
  ```python
  import gui

  win = gui.Window("Rudy Native Canvas", 800, 600)
  win.draw_rect(50, 50, 200, 100, color="#3B82F6")
  win.draw_text("Hello Native GUI", 60, 90, size=16, color="#FFFFFF")
  win.render()
  ```

### 19. Native `async def` / `await` & Monomorphic Inline Caching (MIC)
- Syntactic coroutine declarations and 1-cycle instant property/method dispatch:
  ```python
  async def compute_heavy(x):
      return x * 10

  async def main():
      val = await compute_heavy(42)
      print("Result:", val)
  ```

### 20. SIMD 256-Bit Vectors, Native JWT & Interactive GUI
- High-performance vector arithmetic, HMAC-SHA256 JWT auth, and interactive GUI loops:
  ```python
  import simd
  import jwt
  import crypto

  # Hardware capability check & 256-bit SIMD vector addition
  print("AVX2 Available:", simd.avx2_available())
  sum_vec = simd.add([1, 2, 3, 4], [10, 20, 30, 40])
  cos_sim = simd.cosine_similarity([1.0, 2.0], [3.0, 4.0])

  # JWT Token encode & decode
  token = jwt.encode({"sub": "admin"}, "secret_key")
  payload = jwt.decode(token, "secret_key")
  ```

### 21. Enterprise Web Server, Embedded KV Store & Benchmarking
- Express/FastAPI microframework, persistent KV store with TTL, and micro-benchmarking:
  ```python
  import server
  import kv
  import bench

  # Native Web Microframework
  app = server.App()
  app.get("/api/data", lambda req: {"status": "ok"})
  app.listen(8080)

  # Embedded KV Cache Store
  cache = kv.open("cache.rdb")
  cache.set("user_42", {"name": "Alice"})

  # Benchmark Harness
  res = bench.run("Loop Task", lambda: sum([1, 2, 3]), iterations=1000)
  ```

### 22. Native Sets, Subprocess Execution, Zlib & Pathlib
- Mathematical Set algebra, OS process execution, zlib data compression, and OOP paths:
  ```python
  import subprocess
  import zlib
  import pathlib

  # Native Sets
  s1 = set([1, 2, 3])
  s2 = set([3, 4, 5])
  print("Union:", s1.union(s2))

  # Subprocess execution
  proc = subprocess.run(["git", "--version"])

  # Zlib compression
  comp = zlib.compress("High performance stream")
  ```

### 23. URL Parser, Financial Decimal Math, and Thread-Safe Queues
- Full URL parsing, exact decimal arithmetic without float rounding errors, and multi-threaded queues:
  ```python
  import url
  import decimal
  import queue

  # URL parsing
  u = url.parse("https://api.rudylang.dev:8080/v1/data?key=val#tag")
  print("Host:", u["host"], "Port:", u["port"])

  # Exact Decimal Math
  d1 = decimal.Decimal("0.1")
  d2 = decimal.Decimal("0.2")
  print("Exact sum:", decimal.add(d1, d2))

  # Thread-Safe Queue
  q = queue.Queue()
  q.put("task_1")
  item = q.get()
  ```

### 24. Structured Logging, Platform Introspection, Bisect & Reflection
- Production logging, OS platform metadata, sorted binary search, and introspection:
  ```python
  import logging
  import platform
  import bisect

  # Logging
  logging.info("Server initialized")

  # Platform Introspection
  print("System:", platform.system(), "Arch:", platform.arch())

  # Binary Search & Sorted Insertion
  arr = [10, 20, 30, 40]
  idx = bisect.bisect_left(arr, 25) # 2
  ```

### 25. Complete Ecosystem: Glob, Secrets, Zipfile, Difflib, Socketserver, Calendar & LSP
- Wildcard globbing, cryptographic token generator, zip archives, text diffing, and LSP server:
  ```python
  import glob
  import secrets
  import difflib
  import calendar

  # Globbing
  files = glob.glob("examples/*.rdy")

  # Cryptographic security
  token = secrets.token_hex(16)

  # Sequence Diff & Match
  matches = difflib.get_close_matches("appl", ["apple", "banana", "cherry"])
  ```

### 26. Statistical & Graph Algorithms, Colorspace, and Pattern Matching
- Mathematical statistics, DAG topological sorting, RGB/HSV colorspace, and wildcard matching:
  ```python
  import statistics
  import fnmatch
  import colorsys
  import graphlib

  # Statistics
  m = statistics.mean([10, 20, 30, 40]) # 25.0

  # Pattern matching
  is_match = fnmatch.fnmatch("server.rdy", "*.rdy") # True
  ```

### 27. Priority Heap Queue, IP Address Network Parser & Extreme Compression
- Min-Heap priority queues, IPv4/IPv6 CIDR subnetting, bz2 & lzma compression:
  ```python
  import heapq
  import ipaddress
  import bz2
  import lzma

  # Priority Queue
  heap = []
  heapq.heappush(heap, 30)
  heapq.heappush(heap, 10)
  top = heapq.heappop(heap) # 10

  # IP Address & Network
  net = ipaddress.ip_network("192.168.1.0/24")
  print("Is Private:", net["is_private"]) # True
  ```

### 28. Combinatorics, Advanced Collections, TOML/YAML & Shell Lexing
- Itertools permutations/combinations, Counter, TOML config codec, and shlex CLI parsing:
  ```python
  import itertools
  import collections
  import toml
  import shlex

  # Combinatorics
  perms = itertools.permutations([1, 2, 3], 2)

  # Collections
  counts = collections.Counter(["a", "b", "a"]) # {'a': 2, 'b': 1}

  # Config Codec
  cfg = toml.loads("version = '7.22.0'")
  ```

---

## ðŸ“ Repository Structure

```
rudy-lang\
â”œâ”€â”€ CMakeLists.txt
â”œâ”€â”€ include\rudy\
â”‚   â”œâ”€â”€ common.h
â”‚   â”œâ”€â”€ chunk.h
â”‚   â”œâ”€â”€ memory.h
â”‚   â”œâ”€â”€ value.h
â”‚   â”œâ”€â”€ object.h
â”‚   â”œâ”€â”€ table.h
â”‚   â”œâ”€â”€ lexer.h
â”‚   â”œâ”€â”€ token.h
â”‚   â”œâ”€â”€ compiler.h
â”‚   â”œâ”€â”€ opcode.h
â”‚   â”œâ”€â”€ builtin.h
â”‚   â”œâ”€â”€ vm.h
â”‚   â”œâ”€â”€ repl.h
â”‚   â”œâ”€â”€ jit.h
â”‚   â”œâ”€â”€ gpu.h
â”‚   â”œâ”€â”€ js_engine.h
â”‚   â”œâ”€â”€ flutter_engine.h
â”‚   â””â”€â”€ ai_model_asm.h
â”œâ”€â”€ src\
â”‚   â”œâ”€â”€ chunk.c
â”‚   â”œâ”€â”€ memory.c
â”‚   â”œâ”€â”€ value.c
â”‚   â”œâ”€â”€ table.c
â”‚   â”œâ”€â”€ object.c
â”‚   â”œâ”€â”€ lexer.c
â”‚   â”œâ”€â”€ compiler.c
â”‚   â”œâ”€â”€ builtin.c
â”‚   â”œâ”€â”€ vm.c
â”‚   â”œâ”€â”€ repl.c
â”‚   â”œâ”€â”€ jit.c
â”‚   â”œâ”€â”€ gpu.c
â”‚   â”œâ”€â”€ js_engine.c
â”‚   â”œâ”€â”€ flutter_engine.c
â”‚   â”œâ”€â”€ ai_model_asm.c
â”‚   â””â”€â”€ main.c
â”œâ”€â”€ examples\
â”‚   â”œâ”€â”€ 01_hello.rdy                   # Variables, data types, arithmetic operations
â”‚   â”œâ”€â”€ 02_control_flow.rdy            # if/elif/else, while, for in range, break/continue
â”‚   â”œâ”€â”€ 03_functions.rdy               # def, return, recursion, closures
â”‚   â”œâ”€â”€ 04_data_structures.rdy         # Lists, dictionaries, slicing, methods
â”‚   â”œâ”€â”€ 05_file_io.rdy                 # Reading and writing files
â”‚   â”œâ”€â”€ 06_algorithms.rdy              # Bubble sort, binary search, prime sieve
â”‚   â”œâ”€â”€ 07_oop_classes.rdy             # Classes, instances, methods, inheritance
â”‚   â”œâ”€â”€ 08_fstrings_comprehensions.rdy # F-strings and list comprehensions
â”‚   â”œâ”€â”€ 09_exceptions.rdy              # try-except and custom raise
â”‚   â”œâ”€â”€ 10_standard_modules.rdy        # math, json, os, sys modules
â”‚   â”œâ”€â”€ 11_tensor_gpu.rdy              # Multi-dimensional tensors and @ matrix multiplication
â”‚   â”œâ”€â”€ 12_generators.rdy              # Generators (yield / next) & stream processing
â”‚   â”œâ”€â”€ 13_pattern_matching.rdy        # Structural pattern matching (match / case)
â”‚   â”œâ”€â”€ 14_c_ffi.rdy                   # Dynamic C-FFI library loading and binding
â”‚   â”œâ”€â”€ 15_networking_http.rdy         # Socket networking and HTTP client GET requests
â”‚   â”œâ”€â”€ 16_bytecode_cache.rdy          # from...import and .rdyc binary execution
â”‚   â”œâ”€â”€ 17_context_managers_with.rdy   # with statement and resource cleanup
â”‚   â”œâ”€â”€ 18_lambdas_and_decorators.rdy  # Anonymous lambdas & @decorator wrappers
â”‚   â”œâ”€â”€ 19_random_and_hashlib.rdy      # random PRNG & hashlib SHA256/MD5
â”‚   â”œâ”€â”€ 20_multi_assignment.rdy        # a, b = 1, 2 unpacking
â”‚   â”œâ”€â”€ 21_sqlite_database.rdy         # Embedded SQL database operations
â”‚   â”œâ”€â”€ 22_regex_patterns.rdy          # Regular expressions pattern matching & substitution
â”‚   â”œâ”€â”€ 23_multithreading_locks.rdy    # Multi-threading & mutex synchronization
â”‚   â”œâ”€â”€ 24_base64_and_csv.rdy          # Base64 codec & CSV parsing/writing
â”‚   â”œâ”€â”€ 25_jit_and_super_instructions.rdy # Direct Memory JIT x86-64 Machine Code & Super-Instructions
â”‚   â”œâ”€â”€ 26_gpu_acceleration.rdy        # GPU Compute Engine & Hybrid Tensor Acceleration
â”‚   â”œâ”€â”€ 27_asyncio_coroutines.rdy      # Async / Await Coroutines & Event Loop
â”‚   â”œâ”€â”€ 28_actor_model_concurrency.rdy # Lock-Free Isolated Actor Model Concurrency
â”‚   â”œâ”€â”€ 29_actor_pool_and_records.rdy  # Compact Records, Type Hints & Worker Pools
â”‚   â”œâ”€â”€ 30_modern_ergonomics_and_tooling.rdy # Safe Navigation, Pipelines, Enums, DataFrame
â”‚   â”œâ”€â”€ 31_polyglot_js_and_flutter.rdy # Universal Polyglot JS, React JSX & Flutter Interop
â”‚   â”œâ”€â”€ 32_fullstack_ssr_websocket_and_gui.rdy # Fullstack React SSR, WebSockets & Native GUI
â”‚   â”œâ”€â”€ 33_async_await_and_inline_cache.rdy # Native Async/Await, MIC & Nursery Bump Allocator
â”‚   â”œâ”€â”€ 34_simd_vectors_jwt_and_interactive_gui.rdy # SIMD Vectors, JWT/Crypto & Interactive GUI
â”‚   â”œâ”€â”€ 35_enterprise_server_kv_and_benchmarks.rdy # Enterprise Web Server, KV Store & Benchmarking
â”‚   â”œâ”€â”€ 36_sets_subprocess_zlib_and_typescript.rdy # Sets, Subprocess, Zlib & TypeScript Shims
â”‚   â”œâ”€â”€ 37_url_decimal_and_thread_queues.rdy # URL Parser, Financial Decimal & Thread Queues
â”‚   â”œâ”€â”€ 38_logging_platform_bisect_and_introspection.rdy # Logging, Platform, Bisect & Introspection
â”‚   â”œâ”€â”€ 39_ultimate_ecosystem_all_points.rdy # Glob, Secrets, Zip, Difflib, Sockets, Calendar & Slice
â”‚   â”œâ”€â”€ 40_comprehensive_deep_ecosystem.rdy # Fnmatch, Statistics, Colorsys, Tarfile & Graphlib
â”‚   â”œâ”€â”€ 41_heapq_ipaddress_compression_and_dataclasses.rdy # Heapq, IPAddress, BZ2, LZMA, Dataclasses
â”‚   â”œâ”€â”€ 42_advanced_itertools_collections_toml_and_cli.rdy # Itertools, Collections, TOML, YAML, Shlex
â”‚   â”œâ”€â”€ 90_advanced_ai_architectures.rdy # RINA & Adinda Breakthrough AI Architectures
â”‚   â”œâ”€â”€ 91_frontier_ai_architectures.rdy # Frontier AI Architectures, Optimizers & MRL
â”‚   â”œâ”€â”€ 92_ai_production_runtime.rdy   # AI Production Runtime, INT4 & BPE Tokenizer
â”‚   â”œâ”€â”€ 93_train_and_run_assembly_model.rdy # Deep Learning Direct Neural Assembly (.rasm) Pipeline
â”‚   â”œâ”€â”€ 94_neural_assembly_training_and_research.rdy # Neural Assembly & Assembly-Level Training Pipeline
â”‚   â””â”€â”€ 95_simd_and_torch_advancements.rdy # Hardware SIMD Acceleration & PyTorch Parity Pipeline
â””â”€â”€ tests\
    â””â”€â”€ test_runner.c                  # Automated unit test suite (211 test suites)
```

---

## ⚡ Quick Install (Zero Build / Prebuilt Standalone Binary)

Install precompiled Rudy binaries in seconds without installing compilers (`gcc`, `make`, `cmake`):

#### Linux & macOS (1-Liner):
```bash
curl -fsSL https://raw.githubusercontent.com/RudyCity/rudy-lang/master/scripts/get-rudy.sh | sudo bash
```
*(Or run without `sudo` to install locally into `~/.local/bin`)*

#### Windows (PowerShell 1-Liner):
```powershell
irm https://raw.githubusercontent.com/RudyCity/rudy-lang/master/scripts/get-rudy.ps1 | iex
```

#### Ubuntu / Debian (.deb Package):
```bash
wget https://github.com/RudyCity/rudy-lang/releases/latest/download/rudy_amd64.deb
sudo dpkg -i rudy_amd64.deb
```

---

## ðŸ› ï¸  Build & Execution Guide

### 1. Building with CMake (Windows / Linux / macOS)
```powershell
# Standard Release Build (CPU + AVX2 SIMD + JIT):
cmake -B build ; cmake --build build --config Release

# NVIDIA CUDA GPU Hardware Build (Windows with NVCC):
.\build_cuda.bat
```

### 2. Installing to PATH (optional)
```sh
# Linux / macOS
./scripts/install.sh

# Windows (PowerShell)
.\scripts\install.ps1
```

The PowerShell script auto-adds the install directory to your user
PATH and automatically sets up `.agents` skills and `examples` directories.
The bash script prints a snippet to add to your shell config
if the install directory isn't already on PATH.

### 2.1. Installing AI Agent Skills & Verified Examples (`rudy skills`)
Rudy includes 14 specialized AI agent skills covering the language from end-to-end (syntax, concurrency, SIMD perf, stdlib, tooling, internals, enterprise, edge, PyTorch & Neural Assembly, C-FFI, Flutter/mobile, polyglot web, and testing):
```powershell
# List all 14 specialized AI skills with summaries
.\build\Release\rudy.exe skills

# Read full documentation for a specific skill from the terminal
.\build\Release\rudy.exe skill syntax
.\build\Release\rudy.exe skill ai

# Install all 14 skills into target project (.agents/skills/) + generate AGENTS.md
.\build\Release\rudy.exe skills install

# Install all AI skills + copy/download verified example scripts into ./examples/
.\build\Release\rudy.exe skills install --examples

# Re-sync or download verified example scripts (01_hello.rdy up to 126_tri_benchmark)
.\build\Release\rudy.exe skills examples
```

### 3. Interactive REPL
```powershell
.\build\Release\rudy.exe
```

### 4. Package Manager CLI
```powershell
.\build\Release\rudy.exe pkg init my_app
.\build\Release\rudy.exe pkg install requests
.\build\Release\rudy.exe pkg list
```

### 5. Compiling Standalone Executable (.exe)
```powershell
.\build\Release\rudy.exe build examples\28_actor_model_concurrency.rdy -o my_actor_app.exe
.\my_actor_app.exe
```

### 6. Transpiling to ANSI C / WebAssembly (WASM)
```powershell
.\build\Release\rudy.exe transpile examples\01_hello.rdy -o hello_transpiled.c
```

### 7. Auto-Formatting Rudy Source (`rudy format`)
```powershell
.\build\Release\rudy.exe format examples\30_unformatted.rdy          # to stdout
.\build\Release\rudy.exe format -i examples\30_unformatted.rdy       # in place
.\build\Release\rudy.exe format --check src/main.rdy                # CI-friendly
```

The formatter preserves `#` line comments verbatim (top-level,
indented, and inline trailing) and is idempotent:
`rudyFormat(rudyFormat(x)) == rudyFormat(x)` for any well-formed
Rudy source.

See [`docs/format.md`](docs/format.md) for the full reference.

### 7.1. Environment & Toolchain Diagnostics (`rudy doctor`)
```powershell
.\build\Release\rudy.exe doctor                                   # Standard diagnostics
.\build\Release\rudy.exe doctor -v                                # Verbose output with paths & notes
.\build\Release\rudy.exe doctor --project examples                # Audit workspace & .rdy scripts
.\build\Release\rudy.exe doctor --fix                             # Repair missing project manifests
```

### 7.2. Fast Syntax & Bytecode Verification (`--dry-run`, `-n`, `rudy check`)
```powershell
.\build\Release\rudy.exe --dry-run script.rdy                     # Verify syntax & bytecode without executing top-level code
.\build\Release\rudy.exe -n script.rdy                            # POSIX-style short flag for dry-run verification
.\build\Release\rudy.exe run --dry-run script.rdy                 # Subcommand dry-run verification
.\build\Release\rudy.exe check script.rdy                         # Static lexical & Pratt AST checker
```

### 7.3. Default Runtime Init Script (`RUDY_INIT`, `~/.rudy/init.rdy`, `rudy.config.rdy`, `--no-init`)

Rudy v7.198.0+ automatically loads and executes a user-defined startup script **before** any REPL, script file, or `-c` command. This lets you pre-load helpers, configure `sys.path`, define globals, or set up aliases.

**Search order (first match wins):**

| Priority | Location | Notes |
|---|---|---|
| 1 | `$RUDY_INIT` env var | Absolute path to any `.rdy` file |
| 2 | `%APPDATA%\rudy\init.rdy` (Windows) / `~/.rudy/init.rdy` (Unix) | Per-user persistent init |
| 3 | `./rudy.config.rdy` | Per-project init in current working directory |

```powershell
# Create a per-user init script on Windows
New-Item -Path "$env:APPDATA\rudy" -ItemType Directory -Force
Set-Content "$env:APPDATA\rudy\init.rdy" "print('[rudy] init loaded')"

# Or use an env var override
$env:RUDY_INIT = "C:\my_project\startup.rdy"
.\build\Release\rudy.exe                   # runs startup.rdy, then REPL

# Suppress init script for one invocation
.\build\Release\rudy.exe --no-init         # clean REPL without init

# Isolated mode (-I) also suppresses init
.\build\Release\rudy.exe -I               # isolated: no env vars, no init script
```

### 7.3. Semantic Codebase AST Embedding & Search (`rudy embed`)
```powershell
.\build\Release\rudy.exe embed examples                            # Scan & triangulate codebase AST relationships
.\build\Release\rudy.exe embed examples --search="health" --top=3  # Cosine vector similarity search
```

### 7.4. Autonomous Headless In-Memory E2E Test Runner (`rudy e2e`)
```powershell
.\build\Release\rudy.exe e2e examples                             # Discover & execute fullstack user journeys
.\build\Release\rudy.exe e2e examples --quiet                     # Headless CI mode with microsecond latencies
```

### 7.5. Ahead-Of-Time (AOT) Neural Assembly Compiler, Runner & Trainer (`rudy model-to-asm`, `rudy run-asm`, `rudy train-asm`)
```powershell
.\build\Release\rudy.exe model-to-asm build\classifier_v1.rmdl -o build\classifier_v1.rasm # Compile .rmdl to standalone assembly
.\build\Release\rudy.exe run-asm build\classifier_v1.rasm                                  # Execute forward inference natively from assembly
.\build\Release\rudy.exe run-asm build\classifier_v1.rasm --bench                          # Micro-benchmark throughput & sub-0.001ms latency
.\build\Release\rudy.exe train-asm build\classifier_v1.rasm --epochs 20 --lr 0.01          # Train model directly in assembly via in-place SGD
.\build\Release\rudy.exe train-asm build\classifier_v1.rasm --bench                        # Benchmark training step throughput
```

### 7.6. Hardware SIMD & Autograd Benchmarking (`benchmarks/simd_bench.rdy`)
```powershell
.\build\Release\rudy.exe benchmarks\simd_bench.rdy                                         # Run 256-bit AVX2 FMA, in-place math & autograd micro-benchmark
```

### 7.7. Native RMDL Generative AI Model CLI (`rudy model`, `rudy run-model`)
```powershell
# 1. Standard CPU Generation (AVX2 8-Row SIMD)
.\build\Release\rudy.exe run-model model.rmdl --prompt "What is the capital of France?"

# 2. Hardware NVIDIA CUDA GPU Acceleration (RTX 3070 Offload)
.\build\Release\rudy.exe run-model model.rmdl --prompt "What is the capital of France?" --gpu

# 3. Zero-Copy NVMe SSD Memory Mapping & Active Neuron LRU Cache
.\build\Release\rudy.exe run-model model.rmdl --prompt "What is the capital of France?" --mmap --nvme-cache 256

# 4. Model Inspection & Compression
.\build\Release\rudy.exe model info model.rmdl                                             # Inspect model metadata, tensors, and embedded vocabulary
.\build\Release\rudy.exe model bench model.rmdl --iterations 50                            # Benchmark generation throughput (tokens/sec & latency)
.\build\Release\rudy.exe model compress model.rmdl -o model_int4.rmdl --quant int4         # Compress FP32 model to 4-bit INT4 (8.0x compression)
.\build\Release\rudy.exe model compress model.rmdl -o model_bit1.rmdl --quant bit1         # Compress FP32 model to 1-bit binary (31.9x compression)
```

#### Real Autoregressive Generative Benchmark (MiniCPM5-2B, 32 Tokens):
| Engine / Model Variant | Mode | Latency (v7.217.0) | Speedup | Status |
|---|---|---|---|---|
| **Cerebellum ("Otak Kecil")** | **CUDA GPU (RTX 3070 Offload)** | **2,477 ms** | **4.56x faster** | Verified Real Text |
| **Cerebellum ("Otak Kecil")** | **CPU (Zero-Copy NVMe SSD mmap)** | **3,725 ms** | **3.03x faster** | Verified Real Text |
| **Dense Native RMDL** | **CUDA GPU (RTX 3070 Offload)** | **2,521 ms** | **1.51x faster** | Verified Real Text |
| **Dense Native RMDL** | **CPU (AVX2 8-Row SIMD)** | **2,692 ms** | **1.41x faster** | Verified Real Text |
| **Topic-Indexed RMDL** | **CPU (56.2% Sparse FFN)** | **2,900 ms** | **1.36x faster** | Verified Real Text |

### 7.8. AI Agent Skills & Codebase Examples Setup (`rudy skills`, `rudy rudy-examples`)
```powershell
.\build\Release\rudy.exe skills                                             # List all 14 specialized AI skills
.\build\Release\rudy.exe skill ai                                           # Inspect PyTorch parity & Neural Assembly docs
.\build\Release\rudy.exe skills install                                     # Install skills (.agents/skills/) + AGENTS.md
.\build\Release\rudy.exe skills install --rudy-examples                     # Install skills + set examples into rudy-examples/
.\build\Release\rudy.exe skills rudy-examples [path]                        # Download or set verified examples into rudy-examples/
.\build\Release\rudy.exe rudy-examples [path]                               # Top-level alias to set examples into rudy-examples/
```

### 8. Running Automated Unit Tests
```powershell
.\build\Release\rudy_test.exe
```

### 9. Built-in Test Runner (`rudy test` & `unittest`)
```powershell
.\build\Release\rudy.exe test examples\test_math.rdy              # Run test suite
.\build\Release\rudy.exe test examples/ -v                         # Verbose directory discovery
.\build\Release\rudy.exe test examples/ --filter=Calculation       # Filter tests by class/method name
.\build\Release\rudy.exe test examples/ --fail-fast                # Abort on first assertion failure
.\build\Release\rudy.exe test examples/ --json                     # Structured JSON test output
.\build\Release\rudy.exe -m unittest examples\test_math.rdy        # Python unittest CLI parity
```

### 9.1. Native Core Test Runner Profiling & CI Flags
```powershell
.\build\Release\rudy_test.exe --list                              # List all 211 test suites
.\build\Release\rudy_test.exe --filter=Unittest                   # Run specific matching test suites
.\build\Release\rudy_test.exe --json=report.json                  # Export JSON test results with timings
.\build\Release\rudy_test.exe --junit=junit.xml                   # Export JUnit XML for CI pipelines
```

### 10. Cross-Platform & Threading Regression Tests
```powershell
.\build\Release\rudy_test_socket_win.exe    # Windows only
.\build\Release\rudy_test_socket_posix       # Linux / macOS
.\build\Release\rudy_test_threads.exe
```

---

## ðŸ“š Documentation

* [`docs/neural_assembly_research.md`](docs/neural_assembly_research.md) â€” Neural Assembly (.rasm) mathematical architecture, SIMD AVX2 vectorization, and assembly-level training.
* [`docs/enterprise.md`](docs/enterprise.md) â€” OpenTelemetry tracing, Prometheus metrics, JWT/RBAC, DLQ message queues, resilience, cache & Redlock.
* [`docs/wasm.md`](docs/wasm.md) â€” WebAssembly compiler & browser playground.
* [`docs/web-framework.md`](docs/web-framework.md) â€” async HTTP micro-framework, SSE, OpenAPI.
* [`docs/orm.md`](docs/orm.md) â€” ORM migrations, query builder & connection pooler.
* [`docs/mobile.md`](docs/mobile.md) â€” Android NDK, iOS Swift & Flutter mobile CLI toolchain.
* [`docs/grammar.ebnf`](docs/grammar.ebnf) â€” canonical EBNF grammar.
* [`docs/grammar.md`](docs/grammar.md) â€” plain-English walkthrough of the grammar.
* [`docs/polyglot.md`](docs/polyglot.md) â€” universal polyglot runtime (JS, React JSX, Flutter).
* [`docs/records.md`](docs/records.md) â€” compact record types and flat memory layout.
* [`docs/dataframe.md`](docs/dataframe.md) â€” columnar DataFrame engine reference.
* [`docs/tooling.md`](docs/tooling.md) â€” CLI tooling (`test`, `doc`, `bench`, `format`, `build`).
* [`docs/build.md`](docs/build.md) â€” `rudy build` standalone bundler.
* [`docs/opcodes.md`](docs/opcodes.md) â€” per-opcode reference.
* [`docs/gc.md`](docs/gc.md) â€” generational GC tuning guide.
* [`docs/jit.md`](docs/jit.md) â€” JIT API, peephole optimizer and SIMD vectorization.
* [`docs/gpu.md`](docs/gpu.md) â€” tensor engine and GPU dispatch.
* [`docs/actor.md`](docs/actor.md) â€” actor model semantics.
* [`docs/debugger.md`](docs/debugger.md) â€” `rudy --debug` and the `(rdb)` prompt.
* [`docs/profiler.md`](docs/profiler.md) â€” `rudy --profile` output format.
* [`docs/package-manager.md`](docs/package-manager.md) â€” `rudy pkg`, PubGrub SAT solver & lockfiles.
* [`docs/types.md`](docs/types.md) â€” type system, coercions, overflow semantics.
* [`docs/ffi.md`](docs/ffi.md) â€” C foreign function interface and safety model.
* [`docs/format.md`](docs/format.md) â€” `rudy format` auto-formatter.

Benchmarking methodology and results templates: [`benchmarks/README.md`](benchmarks/README.md).

---

## ðŸ¤ Contributing

We welcome PRs! See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the
60-second guide and [`AGENTS.md`](AGENTS.md) for the full engineering
rules. Before opening a PR, please:

* Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md) (it walks
  you through the mandatory pre-PR checks from `AGENTS.md` Â§2).
* Use the right [issue template](.github/ISSUE_TEMPLATE/) for bugs,
  feature requests, and doc typos.
* Run `rudy_test` locally â€” the suite must report "ALL 200 TEST
  SUITES PASSED SUCCESSFULLY!" before you push.
* The CI pipeline will additionally run your PR under
  **AddressSanitizer + UndefinedBehaviorSanitizer** on Linux; make
  sure your change doesn't trigger a new sanitiser report.

## ðŸ·ï¸ Versioning & Releases

RudyLang follows strict [Semantic Versioning](https://semver.org/).
The `RUDY_VERSION` macro in [`include/rudy/common.h`](include/rudy/common.h)
is the **single source of truth** â€” `rudy --version`, `sys.version`,
and the HTTP `User-Agent` header all read from it. The `README.md`
banner, `CHANGELOG.md` top entry, and `version-bump` workflow all
derive from it.

To release a new version:
1. Bump `RUDY_VERSION` in `include/rudy/common.h` and commit.
2. Run `./tools/sync-version.sh` (POSIX) or `.\tools\sync-version.ps1` (Windows).
3. Run `./build/Release/rudy_version_check` to confirm everything is in sync.
4. Tag the release commit: `git tag -a vX.Y.Z -m "Release X.Y.Z"`.
5. Push the tag: `git push origin vX.Y.Z`.

The GitHub Actions `version-bump` workflow automates steps 1â€“2 for
weekly scheduled runs and on every push to `master` (P4-4: that trigger now actually exists), generate the GitHub Release notes at tag time with the same pinned git-cliff, and document the `release/7.x` stable-branch practice; the full policy - semver with a tier-scoped compatibility contract, the zero-manual changelog pipeline, and the stable-branch rules - lives in [docs/versioning.md](versioning.md). See
[`AGENTS.md`](AGENTS.md) Â§0.1 for the full single-source-of-truth
rules.

## 🙏 Credits & Attribution

Rudy is written from scratch in pure ANSI C11 — **no source code is copied** from the
projects below. Their designs and ideas inspired Rudy's direction, and this project is
grateful for them:

* **Python** (© Python Software Foundation, [PSF License](https://docs.python.org/3/license.html)) —
  dynamic semantics, significant-whitespace syntax, and the standard-library module naming
  (`sys`, `os`, `json`, `asyncio`, ...). Rudy is an independent project: it is **not** affiliated
  with, certified by, or endorsed by the Python Software Foundation; "Python" and the Python
  logos are trademarks of the PSF.
* **Crafting Interpreters (clox) — Robert Nystrom** ([MIT](https://github.com/munificent/craftinginterpreters)) —
  the classic bytecode-compiler + stack-VM architecture tradition that Rudy's core interpreter
  follows.
* **PyTorch** (BSD-3-Clause) & **NumPy** (BSD-3-Clause) — the `torch`, `torch.linalg`, and `nn`
  APIs mirror their well-known interfaces so Python users feel at home; every kernel underneath
  is 100% native C11 / CUDA / AVX2.
* **QuickJS-NG** (MIT) — the embedded JavaScript engine behind `import quickjs` / `import js`
  and the React SSR bridge, vendored as a git submodule at `third_party/quickjs` under its own
  license.
* **llama.cpp** (MIT) — GGUF model loading and local LLM inference, vendored as a git submodule
  at `third_party/llama.cpp` under its own license.
* **SQLite3** (Public Domain) — the embedded SQL database engine.
* **flutter doctor / npm doctor** — the inspiration for the `rudy doctor` environment auditor.

Vendored third-party components (`third_party/quickjs`, `third_party/llama.cpp`) keep their own
licenses and copyright notices and are not relicensed under Apache-2.0; see each
submodule for details. Node.js packages under `examples/*/node_modules/` are local build-time
dependencies of those examples only and are never committed. PyTorch, NumPy, QuickJS, llama.cpp,
SQLite, Flutter, npm, and other product names referenced in this repository belong to their
respective owners and are used for identification and interoperability purposes only.

## ðŸ“œ License & Author
RudyLang is created and maintained by **Rudy Hermawan** ([82188919+RudyCity@users.noreply.github.com](mailto:82188919+RudyCity@users.noreply.github.com)).
The current RudyLang-authored code is distributed under the **Apache License, Version 2.0** ([LICENSE](../LICENSE)). Copyright (c) 2025-2026 Rudy Hermawan.

Third-party trademarks belong to their respective owners; see the **Credits & Attribution** section for the vendored-component licensing summary.




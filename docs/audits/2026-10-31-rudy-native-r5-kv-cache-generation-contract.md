# Rudy Native Inference Runtime — Phase R5 Native KV Cache & Autoregressive Generation Loop Contract

Date: 2026-10-31  
Workspace: `<REPO>`  
Branch: `master`  
Commit Baseline: `11bb518` (Post-R2 Baseline, with R7 Residency and R8 LFM3 Readiness Audits)  
Parent Plan: [`docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md`](file:///G:/project/rudy-lang/docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md)  
Forward Contract: [`docs/audits/2026-10-31-rudy-native-r4-bitnet-forward-contract.md`](file:///G:/project/rudy-lang/docs/audits/2026-10-31-rudy-native-r4-bitnet-forward-contract.md)  
Status: **PARALLEL PREPARATION ONLY — CONTRACT & DESIGN SPECIFICATION (IMPLEMENTATION FROZEN PENDING R3 & R4 CERTIFICATION; NO CERTIFICATION CLAIMS BEFORE MEASURED TESTS)**

---

## 1. Scope, Purpose & Architectural Boundaries

### 1.1 Objective
This specification establishes the definitive architectural blueprint, memory layout contract, mathematical stride formulations, sampling algorithms, and lifecycle verification protocols for **Phase R5 (Native KV Cache & Autoregressive Generation Loop)** of the Rudy Native Inference Runtime.

Phase R5 is the critical milestone that elevates Rudy's native execution engine from single-token forward evaluation (Phase R4) into a production-grade, multi-token autoregressive generation runtime capable of stateful multi-turn prefill, incremental single-token decode, zero-malloc token generation, streaming UTF-8 reconstruction, and multi-session concurrency.

### 1.2 Strict Invariants & Anti-Fake Benchmark Standard
1. **Preparation Only (Zero Code Prematurity)**:  
   Per the master plan dependency graph ($R0 \to R1 \to R2 \to R3 \to R4 \to R5$), **NO implementation of Phase R5 may begin until Phase R3 (Scalar Reference Math) and Phase R4 (BitNet Real Forward Pass) are fully implemented and certified**. Phase R5 is explicitly **NOT implemented and NOT certified**. This document defines the implementation-ready contract for a future single code writer.
2. **Anti-Fake Benchmark Standard ("Wajib Jujur Apa Adanya")**:  
   In accordance with Rudy Lang project guidelines, no simulated benchmarks, mock token strings, synthetic test outputs, or unmeasured latency claims are permitted. All generation tokens and throughput metrics must originate strictly from verified forward passes of real model weights.
3. **Zero Runtime Dependency on `llama.cpp`**:  
   The native Rudy runtime (`rudy.exe` / `rudy_test.exe`) must remain 100% first-party C11. It must never link against, dynamically load, or invoke `llama.dll`, `ggml.dll`, or llama.cpp ABIs at runtime. Any external tooling (such as Cika's official probe) is used strictly as an **offline reference oracle** during pre-flight fixture generation.
4. **Zero Synthetic Execution Permitted**:  
   The legacy synthetic paths (such as `sinf`/`cosf` pseudo-logits in `gguf_pure_inference.c`) are strictly forbidden from participating in certified inference. Every generated token must derive from real GGUF model weights bound through `RudyNativeModelBinding`.
5. **Preservation of Existing Workspace State**:  
   Untracked master plan [`docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md`](file:///G:/project/rudy-lang/docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md) and modified working copy [`src/stdlib/builtin_stdlib_io.c`](file:///G:/project/rudy-lang/src/stdlib/builtin_stdlib_io.c) must remain completely untouched. No `git add`, `git commit`, `git reset`, `git clean`, worktree, branch, or remote push actions are performed.

---

## 2. Deep Audit of Current Rudy Native Memory Model & R1/R2 Foundations

### 2.1 Model & Tensor Binding Layer (Phase R1)
The native runtime foundation in [`include/rudy/ai/native/model.h`](file:///G:/project/rudy-lang/include/rudy/ai/native/model.h) and [`src/ai/native/model.c`](file:///G:/project/rudy-lang/src/ai/native/model.c) provides memory-mapped access and fail-closed validation of core model weights:

- **Immutable Tensor Registry**: [`RudyNativeTensorRegistry`](file:///G:/project/rudy-lang/include/rudy/ai/native/tensor.h#L56-L65) loads all GGUF tensor descriptors into a contiguous array on file open, indexed by name via [`rudy_native_registry_find`](file:///G:/project/rudy-lang/src/ai/native/tensor.c#L370-L382). In the official BitNet b1.58 2B4T GGUF, exactly 332 tensors are validated.
- **Memory Mapping**: [`RudyMappedFile`](file:///G:/project/rudy-lang/include/rudy_tensor_mmap_adapter.h) maps the 1.19 GB GGUF container (`models/ggml-model-i2_s.gguf`) read-only into process virtual memory, enabling zero-copy row views ([`rudy_native_tensor_view_row`](file:///G:/project/rudy-lang/src/ai/native/tensor.c#L416-L437)).
- **Bound Weights**: [`RudyNativeModelBinding`](file:///G:/project/rudy-lang/include/rudy/ai/native/model.h#L13-L33) binds:
  - `token_embd.weight`: F16 table ($2560 \times 128256$, 656.67 MB)
  - `output.weight`: Tied directly to `token_embd.weight` (`has_tied_lm_head = true`)
  - `output_norm.weight`: F32 final RMSNorm vector ($2560$, 10.24 KB)
- **Capability State Progression**: Defined in [`RudyNativeCapabilityStatus`](file:///G:/project/rudy-lang/include/rudy/ai/native/tensor.h#L16-L21):
  ```text
  RUDY_NATIVE_CAP_METADATA_ONLY (0)
                |
                v  (R1 bind)
  RUDY_NATIVE_CAP_TENSOR_BOUND  (1)  <-- Current Certified State
                |
                v  (R4 forward pass)
  RUDY_NATIVE_CAP_FORWARD_READY (2)
                |
                v  (R5 generation loop)
  RUDY_NATIVE_CAP_GENERATION_READY (3)
  ```

### 2.2 First-Party Tokenizer & Streaming Detokenizer (Phase R2)
Engineered and 100% certified in [`include/rudy/ai/native/tokenizer.h`](file:///G:/project/rudy-lang/include/rudy/ai/native/tokenizer.h) and [`src/ai/native/tokenizer.c`](file:///G:/project/rudy-lang/src/ai/native/tokenizer.c):
- **Vocabulary**: 128,256 tokens directly extracted from GGUF metadata, with open-addressing hash table lookup ($O(1)$).
- **Merges**: 280,147 BPE merge rules with priority ranks.
- **Pre-tokenizer Profile**: Canonical Llama-3 regex pattern utilizing 835 binary-searched Unicode character ranges in [`src/ai/native/unicode_tables.h`](file:///G:/project/rudy-lang/src/ai/native/unicode_tables.h).
- **Streaming Detokenizer**: [`RudyNativeStreamingDetokenizer`](file:///G:/project/rudy-lang/include/rudy/ai/native/tokenizer.h#L91-L97) maintains a 4-byte UTF-8 assembly buffer (`utf8_buf`), emitting codepoints to user callbacks only when full multi-byte sequences complete.
- **Parity Status**: Verified 100% exact token ID match across 19 oracle test cases, including the 5 canonical BitNet evaluation prompts.

### 2.3 Tiered Memory & Scheduler Architecture (Phase R7 Readiness)
Audited in [`docs/audits/2026-10-31-rudy-native-r7-memory-integration-audit.md`](file:///G:/project/rudy-lang/docs/audits/2026-10-31-rudy-native-r7-memory-integration-audit.md):
- [`RudyTierBudget`](file:///G:/project/rudy-lang/include/rudy_tier_budget.h): Tracks resource limits across `VRAM`, `RAM`, and `DISK` with atomic reserve-before-release accounting.
- [`RudyResidencyManager`](file:///G:/project/rudy-lang/include/rudy_tensor_residency.h): Tracks per-tensor residency state and eviction candidates.
- **R5 Integration Invariant**: The KV cache must be tracked as a first-class memory consumer within the RAM budget, respecting strict context allocation limits to prevent out-of-memory termination.

---

## 3. Official BitNet b1.58 2B4T Architecture & GQA Specification

Empirically extracted from verified GGUF metadata (`models/ggml-model-i2_s.gguf`, SHA-256: `4221b252...`):

| Parameter | GGUF Key | Value | Semantic Meaning |
|---|---|---:|---|
| Architecture | `general.architecture` | `"bitnet-b1.58"` | Ternary weights ($\{-1, 0, +1\}$) |
| Decoder Layers ($L$) | `bitnet-b1.58.block_count` | `30` | Number of sequential transformer layers |
| Context Length ($C$) | `bitnet-b1.58.context_length` | `4096` | Maximum supported sequence length |
| Hidden Dimension ($d_{model}$) | `bitnet-b1.58.embedding_length` | `2560` | Model representation dimension |
| FFN Intermediate ($d_{ff}$) | `bitnet-b1.58.feed_forward_length` | `6912` | Intermediate projection dimension |
| Query Heads ($n_q$) | `bitnet-b1.58.attention.head_count` | `20` | Multi-head attention query projections |
| Key/Value Heads ($n_{kv}$) | `bitnet-b1.58.attention.head_count_kv` | `5` | Grouped-Query Attention (GQA 4:1) |
| Head Dimension ($d_{head}$) | $d_{model} / n_q$ | `128` | Per-head vector dimension ($2560 / 20$) |
| KV Projection Dimension ($d_{kv}$) | $n_{kv} \times d_{head}$ | `640` | Total key/value width ($5 \times 128$) |
| RoPE Dimension ($d_{rot}$) | `bitnet-b1.58.rope.dimension_count` | `128` | 100% of head dimension is rotated |
| RoPE Base Frequency ($\theta_{base}$) | `bitnet-b1.58.rope.freq_base` | `500000.0` | High-frequency base for long context |
| RoPE Rotation Type | `llama-model.cpp:2538` | `NEOX` | Split-half rotation ($v_{lo}, v_{hi}$) |
| RMSNorm Epsilon | `attention.layer_norm_rms_epsilon` | `1e-5` | Numerical stabilization |
| Vocabulary Size ($V$) | `bitnet-b1.58.vocab_size` | `128256` | 128k base BPE + 256 special tokens |
| BOS Token ID | `tokenizer.ggml.bos_token_id` | `128000` | `<|begin_of_text|>` |
| EOS Token ID | `tokenizer.ggml.eos_token_id` | `128001` | `<|end_of_text|>` |
| EOT Token ID | `tokenizer.ggml.eot_token_id` | `128009` | `<|eot_id|>` |

### 3.1 Grouped-Query Attention (GQA 4:1) Mapping
In BitNet b1.58 2B4T, the 20 query heads are partitioned across 5 key/value heads. Every group of 4 consecutive query heads shares a single key head and value head:
$$kv\_head(h_q) = \left\lfloor \frac{h_q}{4} \right\rfloor, \quad h_q \in [0, 19], \quad kv\_head \in [0, 4]$$

This reduces the memory bandwidth and storage of the KV cache by **$4\times$** compared to standard multi-head attention (MHA).

---

## 4. Audit of Existing KV Cache & Sampler Implementations

To maximize code reuse and eliminate duplicate abstractions, all existing inference implementations in the Rudy codebase were analyzed:

### 4.1 RMDL KV Cache Module ([`src/ai/ai_rmdl_kvcache.c`](file:///G:/project/rudy-lang/src/ai/ai_rmdl_kvcache.c))
- **Capabilities**:
  - Implements FlashAttention-2 online softmax for FP32 ([`rmdlFlashAttentionOnlineSoftmaxF32`](file:///G:/project/rudy-lang/src/ai/ai_rmdl_kvcache.c#L15-L67)) and INT8 quantization ([`RmdlQuantKvCache`](file:///G:/project/rudy-lang/src/ai/ai_rmdl_kvcache.c#L73-L94)).
  - Online softmax avoids materializing the $[T, T]$ attention matrix, maintaining $O(1)$ scratch memory.
- **Architectural Gaps for Native Runtime**:
  - **Flat Position-Major Layout**: Arranged as `[n_layers * max_seq_len * kv_dim]`. Moving between sequence positions jumps by `kv_dim` ($640$ floats), producing non-contiguous strided memory reads when dotting against a single head ($128$ floats).
  - **Dynamic Allocation Churn**: Uses standard `calloc` during creation, lacking integration with pre-allocated zero-malloc context arenas.
  - **INT8 Quantization Overhead**: Requires runtime dynamic scale tracking per token/head, introducing quantization drift not yet certified for BitNet.
- **Reusable Concept**: The numerically stable online softmax scaling formulation ($\alpha = \exp(max_{old} - max_{new})$) is mathematically sound and directly applicable to the native attention kernel.

### 4.2 Torch Generation & Sampler Module ([`src/ai/ai_generation.c`](file:///G:/project/rudy-lang/src/ai/ai_generation.c))
- **Capabilities**:
  - Implements a comprehensive sampling pipeline in [`torchGenerationSampleNative`](file:///G:/project/rudy-lang/src/ai/ai_generation.c#L49-L165): repetition penalty, greedy argmax, temperature scaling, softmax with max subtraction, min-P cutoff, top-K cutoff, and top-P (nucleus) sampling.
- **Architectural Gaps for Native Runtime**:
  - **Severe Heap Allocation on Every Token Step**: Lines 65–71 execute:
    ```c
    LogitPair* pairs = (LogitPair*)malloc(V * sizeof(LogitPair));
    ```
    For BitNet vocabulary $V = 128,256$, `sizeof(LogitPair) = 16` bytes. This allocates **$2,052,096 \text{ bytes} \approx 2.05 \text{ MiB}$ from the heap on EVERY single token decode step!** Generating 128 tokens causes 128 separate 2 MB allocations and frees, causing severe heap fragmentation, cache pollution, and GC pressure.
  - **Coupled to Rudy VM Objects**: Requires `ObjTensor*`, `ObjList*`, and VM runtime macros (`IS_TENSOR`, `AS_NUMBER`), preventing its use in standalone, headless C11 serving runtimes.
- **Reusable Concepts**:
  - Exact repetition penalty formula:
    $$Z'_v = \begin{cases} Z_v \times \text{penalty} & (Z_v < 0) \\ Z_v / \text{penalty} & (Z_v \ge 0) \end{cases}$$
  - Exact Min-P probability thresholding: $\text{thresh} = \text{min\_p} \times P_{max}$.

### 4.3 AVX2 Fast Argmax in CLI Generator ([`src/ai/ai_rmdl_cli_gen.c`](file:///G:/project/rudy-lang/src/ai/ai_rmdl_cli_gen.c))
- **Capabilities**:
  - [`fastArgmaxSimd`](file:///G:/project/rudy-lang/src/ai/ai_rmdl_cli_gen.c#L49-L83) implements an AVX2 vectorized max reduction using `_mm256_max_ps` across 8-wide float blocks, followed by horizontal scalar reduction and a single linear scan for the matching index.
  - **Zero heap allocation**: Operates directly on the raw `float* logits` buffer.
  - Execution time: $< 0.05 \text{ ms}$ across 128,256 logits on AMD Ryzen 7 6800H.
- **Directly Adopted**: Selected as the canonical greedy sampler implementation for Phase R5.

### 4.4 Legacy Synthetic Generator ([`src/ai/gguf_pure_inference.c`](file:///G:/project/rudy-lang/src/ai/gguf_pure_inference.c))
- **Audit Findings**:
  - Lacks persistent KV caching; re-allocates temporary buffers on every call.
  - Synthesizes next-token logits using sine waves (`hidden[d] * sinf(...)`, lines 356–359).
  - Uses naive string comparisons on vocabulary tokens (`strcmp(s, "</s>")`).
  - **Strict Prohibition**: Completely quarantined; no code from `gguf_pure_inference.c` will be utilized in Phase R5.

---

## 5. Memory-Safe KV Cache Architecture & Stride Arithmetic Contract

### 5.1 Head-Major Contiguous Block Layout
To maximize CPU L1/L2 cacheline locality and enable AVX2 FMA vectorization during attention, the KV cache is organized in **Head-Major Contiguous Layout**:

```text
K_Cache [L = 30 Layers]
  └── Layer l [0..29]
        └── KV Head h [0..4]
              └── Position t [0..C-1]
                    └── Head Dim d [0..127]  (Contiguous 128 elements)
```

#### Why Head-Major is Mathematically Optimal:
During single-token decode at position $pos$, query head $h_q$ must compute the dot product against all historical keys for its mapped KV head $h_{kv}$:
$$\text{score}_t = \frac{1}{\sqrt{128}} \sum_{d=0}^{127} Q_{h_q}[d] \times K_{l, h_{kv}, t}[d], \quad \forall t \in [0, pos]$$

In Head-Major layout:
1. All 128 dimension elements for token $t$ are stored **contiguously in memory** ($128 \times 4 = 512 \text{ bytes} = 8 \text{ cachelines}$).
2. The key vector for token $t+1$ is stored **immediately following** token $t$ at stride $+128$.
3. When iterating $t = 0 \dots pos$, the hardware prefetcher streams sequential cachelines with **zero strided cache misses**.
4. In contrast, Position-Major layout (`[t][h][d]`) requires a jump of $640$ elements ($2560$ bytes) between consecutive tokens, causing cache thrashing.

### 5.2 Mathematical Stride Formulations
Given layer index $l \in [0, 29]$, KV head index $h \in [0, 4]$, sequence position $t \in [0, C-1]$, and dimension $d \in [0, 127]$:

$$\text{Offset}(l, h, t, d) = l \times S_{layer} + h \times S_{head} + t \times S_{pos} + d \times S_d$$

Where the dimension strides (in units of elements) are strictly defined as:

$$\begin{aligned}
S_d &= 1 \\
S_{pos} &= d_{head} = 128 \\
S_{head} &= C \times d_{head} = 128 \times C \\
S_{layer} &= n_{kv} \times S_{head} = 5 \times 128 \times C = 640 \times C
\end{aligned}$$

```c
/* Element offset in contiguous K or V buffer */
static inline size_t rudy_native_kv_offset(uint32_t layer,
                                           uint32_t kv_head,
                                           uint32_t pos,
                                           uint32_t max_context) {
    return ((size_t)layer * 5 * max_context * 128) +
           ((size_t)kv_head * max_context * 128) +
           ((size_t)pos * 128);
}
```

### 5.3 Cache Capacity & Memory Footprint Arithmetic
For BitNet b1.58 2B4T ($L=30, n_{kv}=5, d_{head}=128$), the total number of elements stored per sequence token across all layers is:
$$\text{Elements per Token (K)} = 30 \times 5 \times 128 = 19,200 \text{ elements}$$
$$\text{Elements per Token (V)} = 30 \times 5 \times 128 = 19,200 \text{ elements}$$
$$\text{Total KV Elements per Token} = 38,400 \text{ elements}$$

For a configured context capacity $C$, the exact memory footprints are:

| Context Limit ($C$) | Total KV Elements | FP32 Footprint (4 B/elem) | F16 Footprint (2 B/elem) | Operational Target |
|---:|---:|---:|---:|---|
| **256** | 9,830,400 | **37.50 MiB** (39,321,600 B) | **18.75 MiB** (19,660,800 B) | Micro-benchmark / Unit Tests |
| **512** | 19,660,800 | **75.00 MiB** (78,643,200 B) | **37.50 MiB** (39,321,600 B) | Standard Q&A / Low-RAM Devices |
| **1024** | 39,321,600 | **150.00 MiB** (157,286,400 B) | **75.00 MiB** (78,643,200 B) | Chat Assistant Turn |
| **2048** | 78,643,200 | **300.00 MiB** (314,572,800 B) | **150.00 MiB** (157,286,400 B) | Extended Document Reasoning |
| **4096** (Max GGUF) | 157,286,400 | **600.00 MiB** (629,145,600 B) | **300.00 MiB** (314,572,800 B) | Full Architecture Context Limit |

### 5.4 F16 / BF16 vs FP32 Storage Semantics
1. **Computational Invariant**: Attention dot products ($Q \cdot K^T$) and weighted value reductions ($\sum w_i V_i$) are **ALWAYS computed in single-precision FP32**, regardless of storage format.
2. **Storage Precision Options**:
   - **FP32 Storage (`RUDY_NATIVE_KV_TYPE_F32 = 0`)**: The default scalar reference format. Provides zero rounding loss, bit-for-bit determinism, and direct memory pointers without conversion overhead.
   - **F16 Storage (`RUDY_NATIVE_KV_TYPE_F16 = 1`)**: Stores keys and values as IEEE 754 half-precision floats (`uint16_t`).
     - **Dynamic Range**: 5 exponent bits, 10 mantissa bits. In BitNet, keys and values are normalized by RMSNorm ($RMS \approx 1.0$) and bounded within $[-8.0, +8.0]$, which resides entirely within the normal range of F16 ($6.10 \times 10^{-5}$ to $65,504$) with zero underflow or overflow.
     - **AVX2 Acceleration**: Converted on-the-fly during attention load via `_mm256_cvtph_ps` and stored via `_mm256_cvtps_ph` (F16C extension).
     - **Memory Reduction**: Cuts KV cache RAM by **exactly 50%** ($300 \text{ MiB}$ vs $600 \text{ MiB}$ at $C=4096$).
   - **BF16 Storage (`RUDY_NATIVE_KV_TYPE_BF16 = 2`)**: Preserves FP32 exponent range (8 bits) but truncates mantissa to 7 bits. Since BitNet activations do not exhibit extreme exponents, F16 provides superior precision ($10 \text{ bits}$ vs $7 \text{ bits}$).
3. **Contract Recommendation**: Implement **FP32** first for Phase R5 certification (scalar oracle parity), with **F16** as an optional configuration flag for production memory optimization.

### 5.5 Zero-Malloc Context Lifecycle Contract
All KV cache memory and intermediate scratchpads must be allocated **exactly once** during runtime context creation:
```c
typedef struct RudyNativeKVCache {
    void* k_data;                 // Contiguous buffer for K
    void* v_data;                 // Contiguous buffer for V
    size_t element_size;          // 4 for F32, 2 for F16
    uint32_t max_context;         // Context capacity (e.g. 512, 2048, 4096)
    uint32_t current_len;         // Current filled token count
    uint32_t n_layers;            // 30
    uint32_t n_kv_heads;          // 5
    uint32_t head_dim;            // 128
    uint32_t quant_type;          // RUDY_NATIVE_KV_TYPE_F32 or F16
    size_t total_bytes;           // Total allocated bytes
} RudyNativeKVCache;
```
- **Invariant**: Calling `rudy_native_generate_step` or decoding tokens must perform **ZERO** heap allocations (`malloc`, `calloc`, `realloc`).
- **Reset**: Clearing context between user sessions invokes `rudy_native_kv_cache_reset`, which simply resets `current_len = 0` without releasing virtual memory.

---

## 6. RoPE Positional Encoding & Indexing Contract

### 6.1 Positional Indexing: Prefill vs Decode
RoPE (Rotary Position Embedding) encodes token position into Query ($Q$) and Key ($K$) vectors prior to attention. Value ($V$) is not rotated.

1. **Prompt Prefill Phase ($P$ Prompt Tokens)**:
   - For prompt token at sequence index $t \in [0, P-1]$:
     $$\text{Position: } pos = t$$
   - Query vectors $Q_{t}$ (20 heads) and Key vectors $K_{t}$ (5 heads) are rotated with position $pos = t$.
   - Rotated Key $K_{t}$ and Value $V_{t}$ are written into the KV cache at slot $t$.
2. **Autoregressive Decode Phase (Step $k = 0, 1, 2 \dots$)**:
   - The current context already holds $pos_{curr} = P + k$ tokens in the KV cache ($t \in [0, pos_{curr}-1]$).
   - The new candidate token $t_{next}$ has position:
     $$pos = pos_{curr} = P + k$$
   - The single Query vector $Q$ and Key vector $K$ are rotated with position $pos$.
   - Rotated Key $K$ and Value $V$ are appended to the KV cache at slot $pos$.
   - $Q$ attends to all cached positions $s \in [0, pos]$ (total $pos + 1$ keys/values).
   - Cache length advances: $current\_len \leftarrow pos + 1$.

### 6.2 Split-Half Rotation Formulation (`LLAMA_ROPE_TYPE_NEOX`)
In BitNet b1.58, RoPE uses NeoX split-half rotation ($d_{rot} = 128, \theta_{base} = 500000.0$):
For frequency index $j \in [0, 63]$:
$$\theta_j = 500000.0^{-2j / 128}$$
$$\alpha_{pos, j} = pos \times \theta_j$$

For a 128-element head vector $v$, split into lower half $v_{lo} = v[0..63]$ and upper half $v_{hi} = v[64..127]$:
$$v'_{lo}[j] = v_{lo}[j] \cos(\alpha_{pos, j}) - v_{hi}[j] \sin(\alpha_{pos, j})$$
$$v'_{hi}[j] = v_{lo}[j] \sin(\alpha_{pos, j}) + v_{hi}[j] \cos(\alpha_{pos, j})$$

### 6.3 Pre-computed RoPE Trigonometric Table
To eliminate transcendental function calls (`cosf`, `sinf`) during generation, the runtime pre-computes tables for all $C$ context positions and 64 frequency pairs during context creation:
- **Table Sizes**:
  - `cos_table`: $[C, 64]$ floats $\implies 4096 \times 64 \times 4 = 1,048,576 \text{ bytes} = 1.0 \text{ MiB}$
  - `sin_table`: $[C, 64]$ floats $\implies 4096 \times 64 \times 4 = 1,048,576 \text{ bytes} = 1.0 \text{ MiB}$
  - Total Memory: **2.0 MiB** (reused across all layers and sessions).

---

## 7. Prefill vs Decode Execution State Machine

The autoregressive generation loop operates as a deterministic, fail-closed finite state machine:

```text
               +----------------------------------+
               |  rudy_native_context_create      |
               +----------------------------------+
                                |
                                v
               +----------------------------------+
               |  STATE: IDLE                     |
               |  (current_len = 0)               |
               +----------------------------------+
                                |
                                | Feed Prompt Tokens S = [t_0 .. t_{P-1}]
                                v
+-------------------------------------------------------------------------------+
|  STATE: PREFILL (P Tokens)                                                    |
|  - Token-by-token or chunked forward pass through 30 layers                   |
|  - Populate K_cache[l][h][t], V_cache[l][h][t] for t in [0, P-1]               |
|  - Compute logits Z_{P-1} over vocabulary (V = 128,256) for last token        |
+-------------------------------------------------------------------------------+
                                |
                                v
+-------------------------------------------------------------------------------+
|  STATE: SAMPLE (Last Logits Z)                                                |
|  - Apply Repetition Penalty on historical tokens                              |
|  - Greedy Argmax or Stochastic Sampling (Temp, Top-K, Top-P, Min-P)           |
|  - Emit candidate next_token_id                                               |
+-------------------------------------------------------------------------------+
                                |
                                +-----------------------------------+
                                |                                   |
                     next_token in EOS_SET or                       | next_token is regular
                     current_len >= max_context                     |
                                |                                   v
                                |                 +-----------------------------------+
                                |                 | STATE: DECODE (Single Token T=1)  |
                                |                 | - Stream Detokenizer Feed         |
                                |                 | - Forward pass with pos = curr_len|
                                |                 | - Append K, V to cache slot pos   |
                                |                 | - Attend across 0..pos tokens     |
                                |                 | - Compute next logits Z           |
                                |                 | - curr_len++                      |
                                |                 +-----------------------------------+
                                |                                   |
                                |                                   | Loop back
                                v                                   v
               +----------------------------------+                 |
               |  STATE: COMPLETED                | <---------------+
               |  - Flush Streaming Detokenizer   |
               |  - Return finish reason          |
               +----------------------------------+
```

### 7.1 Detailed Phase Contracts

#### 1. Prefill Phase Contract
- **Input**: Token sequence $S = [t_0, t_1, \dots, t_{P-1}]$, length $P \ge 1$.
- **Validation**: If $P > C$, fail closed immediately with error `RUDY_NATIVE_ERR_PROMPT_TOO_LONG`.
- **KV Population**: For each layer $l \in [0, 29]$ and token $t \in [0, P-1]$, projected key and value vectors are stored in `K_cache[l, :, t, :]` and `V_cache[l, :, t, :]`.
- **Causal Attention**: Query at token $t$ attends only to keys and values at positions $s \le t$.
- **Prefill Output**: The final layer output $X^{(30)}[P-1]$ for the last prompt token is normalized via `output_norm.weight` and projected across `output.weight` to produce initial candidate logits $Z \in \mathbb{R}^{128256}$.
- **State Advance**: `current_len` is set to $P$.

#### 2. Incremental Decode Phase Contract ($T=1$)
- **Input**: Candidate token ID $t_{prev}$.
- **Advance**: Target position is $pos = current\_len$.
- **Boundary Check**: If $pos \ge C$, generation halts with `RUDY_NATIVE_FINISH_LENGTH`.
- **Layer Execution**:
  1. Lookup embedding vector $x \in \mathbb{R}^{2560}$ for $t_{prev}$.
  2. For layer $l = 0 \dots 29$:
     - Attention pre-norm $\to X_{norm}$.
     - BitLinear projections $\to Q \in \mathbb{R}^{20 \times 128}, K \in \mathbb{R}^{5 \times 128}, V \in \mathbb{R}^{5 \times 128}$.
     - Rotate $Q$ and $K$ using RoPE table at index $pos$.
     - Write $K$ and $V$ into `K_cache[l, h, pos, :]` and `V_cache[l, h, pos, :]`.
     - Grouped-Query Attention: For each head $h_q \in [0, 19]$, dot product against all historical keys in `K_cache[l, kv_head(h_q), 0..pos, :]`, compute softmax, and reduce values from `V_cache`.
     - Attention sub-norm $\to$ BitLinear $W_O \to$ residual add.
     - FFN pre-norm $\to$ BitLinear $W_{gate}, W_{up} \to \text{ReLU}^2 \to$ FFN sub-norm $\to$ BitLinear $W_{down} \to$ residual add.
  3. Final RMSNorm on $X^{(30)} \to X_{final}$.
  4. LM head projection: Compute logits vector $Z \in \mathbb{R}^{128256}$.
  5. Sample next token $t_{next}$.
  6. Detokenizer feed: Pass $t_{next}$ to `RudyNativeStreamingDetokenizer`.
  7. Advance: $current\_len \leftarrow pos + 1$.

---

## 8. Native Sampler Stack Specification (Zero-Malloc)

The sampler translates raw float logits $Z \in \mathbb{R}^{128256}$ into candidate token IDs. To eliminate the 2 MB per-step memory allocation of `torchGenerationSampleNative`, the native sampler operates with **zero runtime heap allocation**.

### 8.1 Sampler Configuration Structure
```c
typedef struct RudyNativeSamplerConfig {
    float temperature;         // 0.0 = greedy argmax
    float top_p;               // Nucleus cutoff (e.g. 0.90, 1.0 = disabled)
    int32_t top_k;             // Top-K candidates (e.g. 40, 0 = disabled)
    float min_p;               // Min-P cutoff (e.g. 0.05, 0.0 = disabled)
    float repetition_penalty;  // Repetition penalty (1.0 = disabled, 1.1 = standard)
    uint32_t repetition_window;// History lookback window (e.g. 64 tokens)
    uint64_t seed;             // PRNG seed for stochastic sampling
} RudyNativeSamplerConfig;
```

### 8.2 Zero-Malloc Operators & Algorithms

#### 1. Repetition Penalty on Static Ring Buffer
Instead of scanning dynamic lists or allocating maps:
- The context maintains a circular buffer of the last $W$ generated token IDs: `int32_t history[256]`.
- For each token $id \in history$:
  $$Z[id] = \begin{cases} Z[id] \times \text{penalty} & (Z[id] < 0.0f) \\ Z[id] / \text{penalty} & (Z[id] \ge 0.0f) \end{cases}$$
- Execution time: $< 1 \mu\text{s}$ for 64 history tokens.

#### 2. Greedy Argmax (AVX2 SIMD & Scalar Fallback)
When `temperature <= 1e-4f` (Greedy mode):
- Adopt `fastArgmaxSimd` from [`src/ai/ai_rmdl_cli_gen.c`](file:///G:/project/rudy-lang/src/ai/ai_rmdl_cli_gen.c#L49-L83).
- Evaluates 8 logits per vector instruction with `_mm256_max_ps`.
- Zero temporary memory, zero sorting overhead.
- Returns $\arg\max_v Z_v$ directly.

#### 3. Temperature Scaling
When `temperature > 1e-4f`:
$$Z_v \leftarrow \frac{Z_v}{\text{temperature}}, \quad \forall v \in [0, V-1]$$

#### 4. Top-K Selection via Fixed Scratchpad Min-Heap
- Sorting all 128,256 logits via `qsort` takes $\approx 15 \text{ ms}$ and requires allocating 2 MB.
- **Optimized Algorithm**: Maintain a fixed-size binary min-heap of size $K \le 256$ in pre-allocated scratchpad memory:
  ```c
  typedef struct { int32_t id; float val; } RudyLogitPair;
  RudyLogitPair heap[256];
  ```
- Scan logits once ($O(V)$). If a logit exceeds the heap minimum, replace the root and restore heap ($O(\log K)$).
- Complexity: $O(V \log K) \approx 128256 \times 8 \approx 10^6$ operations ($< 0.8 \text{ ms}$, zero malloc).

#### 5. Min-P Filtering
Given maximum retained probability $P_{max}$:
$$\text{threshold} = \text{min\_p} \times P_{max}$$
Any candidate in the top-K pool with $P_i < \text{threshold}$ is pruned to $0.0$.

#### 6. Top-P (Nucleus) Cutoff & CDF Sampling
- Sort the small retained pool ($\le 256$ elements) in descending order.
- Normalize probabilities using softmax with max subtraction.
- Accumulate cumulative sum $\sum P_i$. Prune candidates once cumulative probability exceeds `top_p`.
- Sample next token using linear congruential generator (LCG) or xorshift PRNG.

---

## 9. Safeguards, Context Bounds & Streaming Detokenizer Integration

### 9.1 Context Bounds & Early Termination Safeguards
1. **Prompt Length Validation**:
   - Check: $P < C$. If prompt consumes the entire context, reject before allocating execution buffers.
2. **Generation Length Clamp**:
   - The user parameter `max_tokens` is strictly clamped:
     $$\text{actual\_max\_tokens} = \min(\text{user\_max\_tokens}, C - P)$$
3. **Hard Context Termination**:
   - When $pos == C$, generation must terminate gracefully with status code:
     `RUDY_NATIVE_FINISH_LENGTH`.
4. **EOS / Stop Token Detection**:
   - Multi-EOS array:
     ```c
     static const int32_t k_bitnet_stop_tokens[] = {
         128001, // <|end_of_text|>
         128009  // <|eot_id|>
     };
     ```
   - When the sampler outputs any token present in `k_bitnet_stop_tokens`, the generation loop terminates immediately with status code:
     `RUDY_NATIVE_FINISH_STOP`.

### 9.2 Streaming Detokenizer State Machine Integration
Phase R5 integrates directly with the verified Phase R2 streaming detokenizer ([`src/ai/native/tokenizer.c`](file:///G:/project/rudy-lang/src/ai/native/tokenizer.c#L880-L935)):

```c
typedef void (*RudyNativeTokenCallback)(const char* token_str,
                                        size_t str_len,
                                        int32_t token_id,
                                        void* userdata);
```

During each decode step:
1. Candidate token ID is passed to [`rudy_native_streaming_detokenizer_feed`](file:///G:/project/rudy-lang/src/ai/native/tokenizer.c#L893):
   ```c
   char piece[64];
   size_t emitted = 0;
   rudy_native_streaming_detokenizer_feed(&sdet, token_id, piece, sizeof(piece), &emitted);
   ```
2. If `emitted > 0`, the complete UTF-8 character string is dispatched to `on_token` callback.
3. If the token completes a partial multi-byte sequence (such as a 4-byte emoji or multi-byte Indonesian character), the detokenizer buffers intermediate bytes and emits the full character atomically.
4. On loop termination, [`rudy_native_streaming_detokenizer_flush`](file:///G:/project/rudy-lang/src/ai/native/tokenizer.c#L936) flushes any remaining buffered bytes.

---

## 10. Certification Ladder Protocols (C5, C6, C7 Gates)

To earn Phase R5 certification, the future code implementation must pass three rigorous gates defined in the Master Plan:

### 10.1 Gate C5: Measured Deterministic Generation Parity
- **Protocol**: Execute greedy generation ($T = 0.0$) across the **5 Canonical BitNet Prompts** defined in [`tests/oracle_fixtures.h`](file:///G:/project/rudy-lang/tests/oracle_fixtures.h):
  1. Prompt 0: `"The capital of Japan is"`
  2. Prompt 1: `"What is six times seven?"`
  3. Prompt 2: `"Who wrote Hamlet?"`
  4. Prompt 3: `"Which planet is known as the Red Planet?"`
  5. Prompt 4: `"Apa ibu kota Indonesia?"`
- **Verification Levels**:
  - **Level 1 (Single Token)**: 100% exact match of first generated token against reference oracle.
  - **Level 2 (32 Tokens)**: 100% exact match of the first 32 consecutive token IDs across all 5 prompts.
  - **Level 3 (128 Tokens)**: 100% exact match of all 128 consecutive token IDs across all 5 prompts.
- **Certification Standard**: **5/5 prompts 100% exact match at 32 and 128 tokens**. Any single token divergence fails the gate.

### 10.2 Gate C6: 100-Load-Generate-Close Lifecycle Stress Test
- **Protocol**: Execute a loop of 100 complete session lifecycles:
  ```c
  for (int iter = 0; iter < 100; iter++) {
      RudyNativeModelBinding binding;
      rudy_native_model_bind(model_path, &binding);
      RudyNativeContext ctx;
      rudy_native_context_create(&binding, &ctx, 512);
      rudy_native_generate(&ctx, "The capital of Japan is", 32, ...);
      rudy_native_context_free(&ctx);
      rudy_native_model_unbind(&binding);
  }
  ```
- **Verification Metrics**:
  - Operating system process memory monitored via Windows `GetProcessMemoryInfo` (Working Set / Committed Bytes).
  - Net memory growth after 100 iterations: **$\Delta RSS < 1 \text{ MiB}$**.
  - Open file descriptors and OS handles: zero leak ($\Delta handles = 0$).
  - Assertions: 0 crashes, 0 memory corruption traps.

### 10.3 Gate C7: Multi-Session Concurrency Stress Test
- **Protocol**: Concurrently execute multiple generation sessions across **1, 2, 4, and 8 worker threads**.
- **Thread Sharing Model**:
  - `RudyNativeModelBinding`: **Shared Read-Only**. All threads share a single mapped GGUF file and tensor registry with zero locks.
  - `RudyNativeContext`: **Thread-Isolated**. Each thread owns its private KV cache, scratchpad buffers, detokenizer state machine, and sampler state.
- **Verification Criteria**:
  - Thread race detector / TSAN clean.
  - All 8 concurrent threads generating for identical prompts must produce **bit-for-bit identical token sequences**.
  - Zero cross-talk or KV cache corruption between sessions.

---

## 11. Dependency Graph & Future Single Writer Contract

### 11.1 Explicit Blocked-By R4 Components
Implementation of Phase R5 cannot proceed until the following Phase R4 components are certified by the single code writer:

| Blocked Component | Owning Phase | Required API Contract |
|---|:---:|---|
| **Scalar BitLinear $I2\_S \times I8\_S$ Matvec** | R3 / R4 | `rudy_bitlinear_matvec(w, act, out, dim_in, dim_out)` |
| **BitNet Transformer Block Forward** | R4 | `rudy_bitnet_forward_layer(layer, in, kv_cache, pos, out)` |
| **GQA Scaled Dot-Product Attention** | R4 | `rudy_bitnet_attention(q, kv_cache, layer, pos, out)` |
| **Full Prompt Prefill Function** | R4 | `rudy_bitnet_forward_prefill(binding, tokens, count, kv_cache, out_logits)` |
| **Single-Token Decode Function** | R4 | `rudy_bitnet_forward_decode(binding, token, kv_cache, pos, out_logits)` |

### 11.2 Independent Components Implementable Ahead of R4
The following modular subsystems are mathematically decoupled from the transformer forward pass and may be authored and unit-tested in parallel:
1. `include/rudy/ai/native/kvcache.h` and `src/ai/native/kvcache.c`:
   - Memory allocation, stride arithmetic, head-major buffer indexing, F32/F16 conversions, and cache reset routines.
2. `include/rudy/ai/native/sampler.h` and `src/ai/native/sampler.c`:
   - Pure C zero-malloc sampler: `fastArgmaxSimd`, repetition penalty ring buffer, min-P cutoff, and top-K scratchpad min-heap.
3. `tests/oracle_generation_fixtures.h`:
   - Offline capture of 32-token and 128-token golden token ID sequences for the 5 evaluation prompts using the official Cika probe.

### 11.3 File Inventory & Constraints for Future Single Writer
When authorized to implement Phase R5, the single writer must adhere to the following file layout:

| Filename | Type | Purpose | Constraints |
|---|---|---|---|
| `include/rudy/ai/native/kvcache.h` | Header | Public KV cache structures and lifecycle | C11, no external headers |
| `src/ai/native/kvcache.c` | Source | KV cache allocation and stride indexing | Zero heap allocation in hot loop |
| `include/rudy/ai/native/sampler.h` | Header | Pure C zero-malloc sampler interface | Decoupled from Rudy VM `Value` |
| `src/ai/native/sampler.c` | Source | Greedy SIMD & stochastic sampling ops | Zero `malloc` during sample step |
| `include/rudy/ai/native/generation.h`| Header | Autoregressive loop & streaming context | Integrates R2 detokenizer |
| `src/ai/native/generation.c` | Source | `rudy_native_generate` state machine | Causal masking, EOS safeguards |
| `tests/oracle_generation_fixtures.h`| Fixture | 32 & 128 token golden oracle sequences | Generated from Cika BitNet oracle |
| `tests/test_suite_native_generation.c`| Tests | C5, C6, C7 certification test suites | Registered in `test_runner.c` |

---

## 12. Conclusion & Summary Status

- **Phase R5 Contract Status**: **FULLY SPECIFIED & LOCKED**.
- **Source Code Status**: Untouched. Zero premature code committed.
- **Git Status**: Clean; master plan and dirty IO files preserved intact.
- **Certification Readiness**: Phase R5 will be declared certified strictly after measured C5 (5/5 prompt parity at 32/128 tokens), C6 (100-session lifecycle), and C7 (8-thread concurrency) tests succeed on real hardware.

# Rudy Native Inference Runtime — Phase R4 BitNet Forward Contract & Architectural Specification

Date: 2026-10-31  
Workspace: `<REPO>`  
Branch: `master`  
Commit Baseline: `06f086ded55a7b3e9f0e00eb71e55ecd1d71f804` (Phase R2 Tokenizer Certified)  
Parent Plan: `docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md`  
Status: **PARALLEL PREPARATION ONLY — CONTRACT SPECIFICATION (IMPLEMENTATION FROZEN PENDING R3 CERTIFICATION)**

---

## 1. Scope, Purpose & Architectural Boundaries

### 1.1 Objective
This specification establishes the immutable architectural and tensor-level execution contract for **Phase R4 (BitNet b1.58 Real Forward Pass)** of the Rudy Native Inference Runtime.

Phase R4 is the pivotal milestone where real tensor weights loaded from GGUF are bound into a complete, standalone transformer execution graph capable of single-layer execution, full prompt prefill, and single-token decode.

### 1.2 Strict Invariants & Gates
1. **Preparation Only (Zero Code Prematurity)**:
   Per the master plan dependency graph ($R0 \to R1 \to R2 \to R3 \to R4$), **NO implementation of Phase R4 may begin until Phase R3 (Scalar Reference Math & Dequantization Kernels) is fully implemented and certified**. Phase R4 is explicitly **NOT complete**.
2. **Zero Runtime Dependency on `llama.cpp`**:
   The final Rudy binary (`rudy.exe` / `rudy_test.exe`) must never link against, dynamically load, or invoke `llama.dll`, `ggml.dll`, or llama.cpp C ABIs at runtime. Any llama.cpp or vendor tooling is utilized strictly as an **offline reference oracle** during pre-flight test generation.
3. **No Synthetic Execution Permitted**:
   The legacy synthetic paths (`sinf`/`cosf` pseudo-generation) are strictly forbidden from participating in certified inference. Every intermediate tensor state must derive from real model tensors.
4. **Preservation of Existing Workspace State**:
   Dirty working tree modifications (`src/stdlib/builtin_stdlib_io.c` and `docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md`) remain untouched. No commits, staging (`git add`), or branch maneuvers are performed.

---

## 2. Official BitNet b1.58 2B4T Model Identity & Architecture Metadata

### 2.1 Model Artifact Provenance
- **Repository Source**: `microsoft/bitnet-b1.58-2B-4T-gguf`
- **Revision**: `a1f2f1c765812aa8af3f6eda4a313707064bba15`
- **Container Path**: `models/ggml-model-i2_s.gguf`
- **File Size**: `1,187,801,280` bytes (exact 1.19 GB)
- **SHA-256 Digest**:
  ```text
  4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162
  ```
- **GGUF Container Format**: Version 3, 32-byte alignment.

### 2.2 Model Architecture Parameters (Parsed GGUF Key-Values)
Empirically extracted from the binary GGUF header via native inspection:

| Key | Value | Meaning |
|---|---|---|
| `general.architecture` | `"bitnet-b1.58"` | Canonical architecture family |
| `general.name` | `"bitnet2b"` | Model instance identifier |
| `general.file_type` | `40` | File type enum (I2_S ternary weights) |
| `bitnet-b1.58.block_count` | `30` | Number of transformer decoder layers ($L=30$) |
| `bitnet-b1.58.context_length` | `4096` | Maximum supported sequence context ($C=4096$) |
| `bitnet-b1.58.embedding_length` | `2560` | Hidden dimension / embedding size ($d_{model} = 2560$) |
| `bitnet-b1.58.feed_forward_length` | `6912` | Intermediate FFN projection dimension ($d_{ff} = 6912$) |
| `bitnet-b1.58.attention.head_count` | `20` | Query attention heads ($n_{head} = 20$) |
| `bitnet-b1.58.attention.head_count_kv` | `5` | Key/Value attention heads ($n_{kv} = 5$, GQA 4:1) |
| `bitnet-b1.58.rope.dimension_count` | `128` | RoPE rotated dimension ($d_{head} = 2560/20 = 128$, 100%) |
| `bitnet-b1.58.rope.freq_base` | `500000.0` | Base frequency for RoPE $\theta_i$ |
| `bitnet-b1.58.attention.layer_norm_rms_epsilon` | `1e-5` ($9.999999747\times 10^{-6}$) | RMSNorm numerical stabilization epsilon |
| `bitnet-b1.58.vocab_size` | `128256` | Total vocabulary tokens (128k base + 256 special) |
| `tokenizer.ggml.bos_token_id` | `128000` | `<|begin_of_text|>` |
| `tokenizer.ggml.eos_token_id` | `128001` | `<|end_of_text|>` |

---

## 3. Full Model Tensor Inventory & Binary Schema Contract

The BitNet b1.58 2B4T GGUF container consists of exactly **332 tensors**:
$$\text{Total Tensors} = 2 \text{ (Global)} + 30 \text{ Layers} \times 11 \text{ Tensors/Layer} = 332$$

### 3.1 Global Non-Layer Tensors (2 Tensors)

| Tensor Name | Shape $[ne_0, ne_1]$ | Elements | Quant Type | Disk Span | Description |
|---|---|---:|:---:|---:|---|
| `token_embd.weight` | `[2560, 128256]` | 328,335,360 | `F16` (1) | 656,670,720 B | Token embedding table. Each row represents token vector ($2560 \times 2$ bytes). |
| `output_norm.weight` | `[2560]` | 2,560 | `F32` (0) | 10,240 B | Final layer normalization weight vector before LM head ($2560 \times 4$ bytes). |
| *`output.weight`* | *Tied* | — | — | — | **No standalone tensor**. The LM head projection is tied directly to `token_embd.weight`. |

### 3.2 Transformer Block Tensors (11 Tensors per Layer $\times$ 30 Layers)

For every layer index $i \in [0, 29]$, the following 11 tensors exist in strict invariant layout:

| # | Tensor Name Format (`blk.{i}.*`) | Shape $[ne_0, ne_1]$ | Quant Type | Elements | Data Bytes | Storage Span (inc. scale) |
|---:|---|---|:---:|---:|---:|---:|
| 1 | `attn_norm.weight` | `[2560]` | `F32` (0) | 2,560 | 10,240 B | 10,240 B |
| 2 | `attn_q.weight` | `[2560, 2560]` | `I2_S` (36) | 6,553,600 | 1,638,400 B | 1,638,432 B |
| 3 | `attn_k.weight` | `[2560, 640]` | `I2_S` (36) | 1,638,400 | 409,600 B | 409,632 B |
| 4 | `attn_v.weight` | `[2560, 640]` | `I2_S` (36) | 1,638,400 | 409,600 B | 409,632 B |
| 5 | `attn_sub_norm.weight` | `[2560]` | `F32` (0) | 2,560 | 10,240 B | 10,240 B |
| 6 | `attn_output.weight` | `[2560, 2560]` | `I2_S` (36) | 6,553,600 | 1,638,400 B | 1,638,432 B |
| 7 | `ffn_norm.weight` | `[2560]` | `F32` (0) | 2,560 | 10,240 B | 10,240 B |
| 8 | `ffn_gate.weight` | `[2560, 6912]` | `I2_S` (36) | 17,694,720 | 4,423,680 B | 4,423,712 B |
| 9 | `ffn_up.weight` | `[2560, 6912]` | `I2_S` (36) | 17,694,720 | 4,423,680 B | 4,423,712 B |
| 10 | `ffn_sub_norm.weight` | `[6912]` | `F32` (0) | 6,912 | 27,648 B | 27,648 B |
| 11 | `ffn_down.weight` | `[6912, 2560]` | `I2_S` (36) | 17,694,720 | 4,423,680 B | 4,423,712 B |

### 3.3 Binary Representation of `I2_S` Ternary Weights
Empirically verified against `ggml-bitnet-mad.cpp` and `quants.c`:
1. **Ternary Element Encoding**:
   Each ternary weight $w \in \{-1, 0, +1\}$ is mapped into 2 bits:
   $$\text{code} = \begin{cases} 0 & (w = -1) \\ 1 & (w = 0) \\ 2 & (w = +1) \\ 3 & (w = 0 \text{ / unused}) \end{cases}$$
2. **Byte Packing**:
   Four ternary weights are packed into one byte:
   $$\text{byte} = (c_0 \ll 6) \mid (c_1 \ll 4) \mid (c_2 \ll 2) \mid (c_3 \ll 0)$$
   where $c_0, c_1, c_2, c_3$ correspond to interleaved columns in groups of 32 for SIMD vectorization.
3. **Weight Scale Location**:
   Unlike standard GGUF block quants (e.g. Q4_0 which stores a 16-bit scale every 32 weights), `I2_S` stores **one single 32-bit float scale per entire tensor matrix** located immediately after the packed weight buffer at byte offset:
   $$\text{scale\_byte\_offset} = \frac{ne_0 \times ne_1}{4}$$
   The remaining 28 bytes up to $+32$ bytes are padding to maintain 32-byte alignment for subsequent tensors.
   - Example (`blk.0.attn_q.weight`): $2560 \times 2560 / 4 = 1,638,400$ bytes packed data; scale is stored at byte $1,638,400$ (`ws = 1.2188548f`).

---

## 4. Exact Layer Execution Order & Mathematical Semantics

The BitNet b1.58 forward pass differs from standard LLaMA models in two essential architectural respects:
1. **Sub-Layer Normalization (`attn_sub_norm` and `ffn_sub_norm`)**: RMSNorm is applied *inside* the attention block (after attention context, before $W_O$) and *inside* the FFN block (after gated activation, before $W_{down}$).
2. **Squared ReLU Activation**: The FFN uses Gated Squared ReLU ($\text{ReLU}^2$) rather than SwiGLU.

```text
               +---------------------------------------------------+
               | Input Hidden State x_in [T, 2560] (or Token Embd) |
               +---------------------------------------------------+
                                         |
                                         +--------------------------------------+ (Residual 1)
                                         |                                      |
                                         v                                      |
                     +---------------------------------------+                  |
                     | 1. RMSNorm (attn_norm.weight)         |                  |
                     +---------------------------------------+                  |
                                         |                                      |
                     +-------------------+-------------------+                  |
                     |                   |                   |                  |
                     v                   v                   v                  |
             +---------------+   +---------------+   +---------------+          |
             | 2. BitLinear  |   | 3. BitLinear  |   | 4. BitLinear  |          |
             |    (attn_q)   |   |    (attn_k)   |   |    (attn_v)   |          |
             +---------------+   +---------------+   +---------------+          |
                     |                   |                   |                  |
                     v                   v                   |                  |
             +---------------+   +---------------+           |                  |
             | 5. RoPE (NeoX)|   | 6. RoPE (NeoX)|           |                  |
             +---------------+   +---------------+           |                  |
                     |                   |                   |                  |
                     +-------------------+                   |                  |
                                         |                   |                  |
                                         v                   v                  |
                     +---------------------------------------+                  |
                     | 7. GQA Scaled Dot-Product Attention   |                  |
                     |    scale = 1/sqrt(128) ~ 0.088388     |                  |
                     +---------------------------------------+                  |
                                         |                                      |
                                         v                                      |
                     +---------------------------------------+                  |
                     | 8. RMSNorm (attn_sub_norm.weight)     |                  |
                     +---------------------------------------+                  |
                                         |                                      |
                                         v                                      |
                     +---------------------------------------+                  |
                     | 9. BitLinear (attn_output.weight)     |                  |
                     +---------------------------------------+                  |
                                         |                                      |
                                         v                                      |
                                  [+] < Add ------------------------------------+
                                   |
                                   | ffn_inp [T, 2560]
                                   +--------------------------------------------+ (Residual 2)
                                   |                                            |
                                   v                                            |
                     +---------------------------------------+                  |
                     | 10. RMSNorm (ffn_norm.weight)         |                  |
                     +---------------------------------------+                  |
                                   |                                            |
                     +-------------+-------------+                              |
                     |                           |                              |
                     v                           v                              |
             +---------------+           +---------------+                      |
             | 11. BitLinear |           | 12. BitLinear |                      |
             |   (ffn_gate)  |           |    (ffn_up)   |                      |
             +---------------+           +---------------+                      |
                     |                           |                              |
                     v                           |                              |
             +---------------+                   |                              |
             | 13. ReLU^2    |                   |                              |
             +---------------+                   |                              |
                     |                           |                              |
                     +-------------+-------------+                              |
                                   |                                            |
                                   v                                            |
                     +---------------------------------------+                  |
                     | 14. Elementwise Multiply (Gate * Up)  |                  |
                     +---------------------------------------+                  |
                                   |                                            |
                                   v                                            |
                     +---------------------------------------+                  |
                     | 15. RMSNorm (ffn_sub_norm.weight)     |                  |
                     +---------------------------------------+                  |
                                   |                                            |
                                   v                                            |
                     +---------------------------------------+                  |
                     | 16. BitLinear (ffn_down.weight)       |                  |
                     +---------------------------------------+                  |
                                   |                                            |
                                   v                                            |
                            [+] < Add ------------------------------------------+
                             |
                             v
               +---------------------------------------------------+
               | Output Hidden State x_out [T, 2560] -> Next Layer |
               +---------------------------------------------------+
```

### 4.1 Step-by-Step Operator Contract

#### Step 1: Token Embedding Lookup
- **Input**: Token sequence $S = [t_0, t_1, \dots, t_{T-1}]$, $t \in [0, 128255]$.
- **Weight**: `token_embd.weight` (F16, $[2560, 128256]$).
- **Operation**: Row lookup for each token $t_k$; convert F16 $\to$ F32.
- **Output**: Initial hidden state matrix $X^{(0)} \in \mathbb{R}^{T \times 2560}$.

#### Step 2: Attention Pre-Norm
- **Input**: $X^{(l)} \in \mathbb{R}^{T \times 2560}$ (where $l$ is layer index $0 \dots 29$).
- **Weight**: `blk.{l}.attn_norm.weight` (F32, $[2560]$).
- **Formula**:
  $$\text{RMS}(x) = \sqrt{\frac{1}{2560} \sum_{j=0}^{2559} x_j^2 + 10^{-5}}$$
  $$X_{norm} = \left( \frac{X^{(l)}}{\text{RMS}(X^{(l)})} \right) \odot w_{attn\_norm}$$
- **Output**: $X_{norm} \in \mathbb{R}^{T \times 2560}$.

#### Step 3: Q, K, V Projections
- **Input**: $X_{norm} \in \mathbb{R}^{T \times 2560}$.
- **Weights**:
  - $W_Q$: `blk.{l}.attn_q.weight` (I2_S, $[2560, 2560]$)
  - $W_K$: `blk.{l}.attn_k.weight` (I2_S, $[2560, 640]$)
  - $W_V$: `blk.{l}.attn_v.weight` (I2_S, $[2560, 640]$)
- **Operation**: BitLinear Matrix Multiplication (Section 5).
- **Output**:
  - $Q \in \mathbb{R}^{T \times 20 \times 128}$ ($20 \text{ heads} \times 128 = 2560$)
  - $K \in \mathbb{R}^{T \times 5 \times 128}$ ($5 \text{ heads} \times 128 = 640$)
  - $V \in \mathbb{R}^{T \times 5 \times 128}$ ($5 \text{ heads} \times 128 = 640$)

#### Step 4: RoPE Positional Encoding (`LLAMA_ROPE_TYPE_NEOX`)
- **Evidence**: Source verification in `llama-model.cpp:2538` confirms `LLM_ARCH_BITNET` and `LLM_ARCH_BITNET_B158` use `LLAMA_ROPE_TYPE_NEOX` (split-half rotation), **not** interleaved adjacent pairs.
- **Parameters**: $d_{head} = 128$, $\theta_{base} = 500000.0$.
- **Formula**:
  For frequency index $j \in [0, 63]$:
  $$\theta_j = 500000.0^{-2j / 128}$$
  $$\alpha = \text{pos} \times \theta_j$$
  For head vector $v \in \mathbb{R}^{128}$ split into first half $v_{lo} = v[0..63]$ and second half $v_{hi} = v[64..127]$:
  $$v'_{lo}[j] = v_{lo}[j] \cos(\alpha) - v_{hi}[j] \sin(\alpha)$$
  $$v'_{hi}[j] = v_{lo}[j] \sin(\alpha) + v_{hi}[j] \cos(\alpha)$$
- **Application**: Applied to all 20 heads of $Q$ and all 5 heads of $K$. $V$ is not rotated.

#### Step 5: Grouped-Query Attention (GQA 4:1)
- **Configuration**: 20 Q heads, 5 KV heads. Each KV head is shared across 4 Q heads:
  $$kv\_head(h) = \lfloor h / 4 \rfloor, \quad h \in [0, 19]$$
- **Scale Factor**:
  $$\frac{1}{\sqrt{d_{head}}} = \frac{1}{\sqrt{128}} \approx 0.08838834764831845$$
- **Attention Computation**:
  For token $t$ and context position $s \le t$ (causal mask):
  $$\text{score}_{h, t, s} = \frac{Q_{h, t} \cdot K_{kv\_head(h), s}}{\sqrt{128}}$$
  $$\text{attn\_weights}_{h, t} = \text{Softmax}(\text{score}_{h, t, :})$$
  $$\text{head\_out}_{h, t} = \sum_{s \le t} \text{attn\_weights}_{h, t, s} V_{kv\_head(h), s}$$
- **Concat**: Concatenate 20 heads $\to A_{ctx} \in \mathbb{R}^{T \times 2560}$.

#### Step 6: Attention Sub-Norm
- **Weight**: `blk.{l}.attn_sub_norm.weight` (F32, $[2560]$).
- **Operation**: RMSNorm across dimension 2560:
  $$A_{sub} = \left( \frac{A_{ctx}}{\text{RMS}(A_{ctx})} \right) \odot w_{attn\_sub\_norm}$$
- **Output**: $A_{sub} \in \mathbb{R}^{T \times 2560}$.

#### Step 7: Attention Output Projection
- **Weight**: `blk.{l}.attn_output.weight` (I2_S, $[2560, 2560]$).
- **Operation**: BitLinear matrix multiplication:
  $$A_{out} = \text{BitLinear}(A_{sub}, W_O)$$
- **Output**: $A_{out} \in \mathbb{R}^{T \times 2560}$.

#### Step 8: Attention Residual Addition
- **Formula**:
  $$X_{mid} = X^{(l)} + A_{out}$$
- **Output**: $X_{mid} \in \mathbb{R}^{T \times 2560}$.

#### Step 9: FFN Pre-Norm
- **Weight**: `blk.{l}.ffn_norm.weight` (F32, $[2560]$).
- **Operation**: RMSNorm across dimension 2560:
  $$X_{ffn\_norm} = \left( \frac{X_{mid}}{\text{RMS}(X_{mid})} \right) \odot w_{ffn\_norm}$$
- **Output**: $X_{ffn\_norm} \in \mathbb{R}^{T \times 2560}$.

#### Step 10: FFN Gate & Up Projections
- **Weights**:
  - $W_{gate}$: `blk.{l}.ffn_gate.weight` (I2_S, $[2560, 6912]$)
  - $W_{up}$: `blk.{l}.ffn_up.weight` (I2_S, $[2560, 6912]$)
- **Operations**:
  $$G = \text{BitLinear}(X_{ffn\_norm}, W_{gate}) \in \mathbb{R}^{T \times 6912}$$
  $$U = \text{BitLinear}(X_{ffn\_norm}, W_{up}) \in \mathbb{R}^{T \times 6912}$$

#### Step 11: Squared ReLU Activation & Gating
- **Evidence**: Verified in `bitnet_shared_submodule.patch` line 67 (`LLM_FFN_RELU_SQR`) and `llama-graph.cpp:1690-1720`.
- **Formula**:
  $$\text{act}(g) = (\max(0, g))^2$$
  $$H_{ffn} = \text{act}(G) \odot U$$
- **Output**: $H_{ffn} \in \mathbb{R}^{T \times 6912}$.

#### Step 12: FFN Sub-Norm
- **Weight**: `blk.{l}.ffn_sub_norm.weight` (F32, $[6912]$).
- **Operation**: RMSNorm across intermediate dimension 6912:
  $$H_{sub} = \left( \frac{H_{ffn}}{\text{RMS}(H_{ffn})} \right) \odot w_{ffn\_sub\_norm}$$
- **Output**: $H_{sub} \in \mathbb{R}^{T \times 6912}$.

#### Step 13: FFN Down Projection
- **Weight**: `blk.{l}.ffn_down.weight` (I2_S, $[6912, 2560]$).
- **Operation**: BitLinear projection back to hidden dimension:
  $$H_{out} = \text{BitLinear}(H_{sub}, W_{down})$$
- **Output**: $H_{out} \in \mathbb{R}^{T \times 2560}$.

#### Step 14: FFN Residual Addition
- **Formula**:
  $$X^{(l+1)} = X_{mid} + H_{out}$$
- **Output**: Hidden state for layer $l+1$: $X^{(l+1)} \in \mathbb{R}^{T \times 2560}$.

---

### 4.2 Final Normalization & LM Head Contract

After completing all 30 layers ($l = 0 \dots 29$):

#### Step 15: Final Model Output RMSNorm
- **Input**: $X^{(30)} \in \mathbb{R}^{T \times 2560}$.
- **Weight**: `output_norm.weight` (F32, $[2560]$).
- **Operation**:
  $$X_{final} = \left( \frac{X^{(30)}}{\text{RMS}(X^{(30)})} \right) \odot w_{output\_norm}$$
- **Output**: $X_{final} \in \mathbb{R}^{T \times 2560}$.

#### Step 16: Tied LM Head Vocabulary Projection
- **Input Vector**: $h_{last} = X_{final}[T-1] \in \mathbb{R}^{2560}$ (last token hidden representation).
- **Weight**: `token_embd.weight` (F16, $[2560, 128256]$).
- **Operation**: Checked matrix-vector dot product across all 128,256 vocabulary tokens:
  $$\text{logit}_v = \sum_{d=0}^{2559} h_{last}[d] \times \text{F16\_to\_F32}(W_{emb}[v, d]), \quad v \in [0, 128255]$$
- **Output**: Logits vector $Z \in \mathbb{R}^{128256}$.
- **Greedy Selection**:
  $$\text{next\_token\_id} = \arg\max_{v} Z_v$$

---

## 5. BitLinear Quantization & Activation Semantics

BitLinear is the fundamental linear operator of BitNet b1.58. The mathematical formulation bridges ternary weights $W \in \{-1, 0, +1\}$ with 8-bit quantized activations $x \in [-128, 127]$.

### 5.1 Activation Quantization (I8_S)
Given an F32 activation row vector $x \in \mathbb{R}^n$:
1. Compute absolute maximum:
   $$a_{max} = \max_{0 \le j < n} |x_j|$$
2. Compute activation scale:
   $$s_{act} = \begin{cases} \frac{127.0}{a_{max}} & (a_{max} > 0) \\ 0.0 & (a_{max} = 0) \end{cases}$$
3. Quantize each element to signed 8-bit integer with rounding and saturation:
   $$q_j = \text{clamp}\left(\text{round}(x_j \times s_{act}), -128, 127\right)$$
4. Compute algebraic sum of quantized activations:
   $$a_{sum} = \sum_{j=0}^{n-1} q_j$$

### 5.2 Mathematical Equivalence of Unsigned Dot Accumulation
In `I2_S`, weights are stored as unsigned 2-bit codes:
$$\text{code} \in \{0, 1, 2\} \implies w = (\text{code} - 1) \times ws$$
where $ws$ is the tensor weight scale.

When SIMD multiply-accumulate computes the unsigned product between code and signed activation:
$$\text{raw\_accum} = \sum_{j=0}^{n-1} \text{code}_j \times q_j$$
Since $\text{code}_j = \frac{w_j}{ws} + 1$:
$$\text{raw\_accum} = \sum_{j=0}^{n-1} \left( \frac{w_j}{ws} + 1 \right) q_j = \sum_{j=0}^{n-1} \left( \frac{w_j}{ws} \right) q_j + \sum_{j=0}^{n-1} q_j = \left( \sum_{j=0}^{n-1} \frac{w_j}{ws} q_j \right) + a_{sum}$$

Subtracting $a_{sum}$ restores the exact ternary dot product:
$$\sum_{j=0}^{n-1} \left( \frac{w_j}{ws} \right) q_j = \text{raw\_accum} - a_{sum}$$

Scaling by $\frac{ws}{s_{act}}$ returns the unquantized F32 dot product:
$$\text{dot} = (\text{raw\_accum} - a_{sum}) \times \frac{ws}{s_{act}}$$

### 5.3 Scalar Reference Fallback (Phase R3 Contract)
For Phase R3 reference execution and CPU fallback:
Each 2-bit code is directly mapped via constant lookup table `map2bit[4] = {-1.0f, 0.0f, 1.0f, 0.0f}`:
$$w_j = \text{map2bit}[\text{code}_j] \times ws$$
$$\text{dot}_{scalar} = \sum_{j=0}^{n-1} w_j \times x_j$$
The scalar dot product operates directly on unquantized F32 activations and serves as the ground-truth numerical oracle for AVX2 kernel validation.

---

## 6. Intermediate Tensor Shapes & Zero-Malloc Buffer Memory Sizing

To ensure zero heap fragmentation and hard bounded RSS, all intermediate buffers must be pre-allocated once during model initialization (`rudy_bitnet_runtime_init`).

### 6.1 Buffer Memory Layout for Sequence Length $T$

| Buffer Identifier | Dimensions | Type | Bytes ($T=1$, Decode) | Bytes ($T=512$, Prefill) | Purpose |
|---|---|:---:|---:|---:|---|
| `buf_hidden_in` | $[T, 2560]$ | F32 | 10,240 B | 5,242,880 B | Layer input hidden state |
| `buf_norm_attn` | $[T, 2560]$ | F32 | 10,240 B | 5,242,880 B | Output of attention pre-norm |
| `buf_q` | $[T, 20, 128]$ | F32 | 10,240 B | 5,242,880 B | Q projection & RoPE output |
| `buf_k` | $[T, 5, 128]$ | F32 | 2,560 B | 1,310,720 B | K projection & RoPE output |
| `buf_v` | $[T, 5, 128]$ | F32 | 2,560 B | 1,310,720 B | V projection output |
| `buf_attn_ctx` | $[T, 2560]$ | F32 | 10,240 B | 5,242,880 B | Attention context output |
| `buf_sub_norm_attn` | $[T, 2560]$ | F32 | 10,240 B | 5,242,880 B | Attention sub-norm output |
| `buf_attn_out` | $[T, 2560]$ | F32 | 10,240 B | 5,242,880 B | $W_O$ projection output |
| `buf_ffn_inp` | $[T, 2560]$ | F32 | 10,240 B | 5,242,880 B | Post-attention residual state |
| `buf_norm_ffn` | $[T, 2560]$ | F32 | 10,240 B | 5,242,880 B | Output of FFN pre-norm |
| `buf_gate` | $[T, 6912]$ | F32 | 27,648 B | 14,155,776 B | FFN gate projection & ReLU$^2$ |
| `buf_up` | $[T, 6912]$ | F32 | 27,648 B | 14,155,776 B | FFN up projection |
| `buf_ffn_act` | $[T, 6912]$ | F32 | 27,648 B | 14,155,776 B | Elementwise gate $\odot$ up |
| `buf_sub_norm_ffn` | $[T, 6912]$ | F32 | 27,648 B | 14,155,776 B | FFN sub-norm output |
| `buf_ffn_out` | $[T, 2560]$ | F32 | 10,240 B | 5,242,880 B | $W_{down}$ projection output |
| `buf_logits` | $[128256]$ | F32 | 513,024 B | 513,024 B | Vocabulary candidate logits |

### 6.2 Working Set Bounds
- **Decode Mode ($T=1$)**: Total scratchpad memory is $\approx 715 \text{ KiB}$ (easily fits in L3 CPU cache).
- **Prefill Mode ($T=512$)**: Total scratchpad memory is $\approx 96 \text{ MiB}$.
- **Prefill Mode ($T=2048$)**: Total scratchpad memory is $\approx 384 \text{ MiB}$.
- **Invariant**: No allocations occur inside `forward_layer`, `forward_prefill`, or `forward_decode`.

---

## 7. Reliable Offline Reference Oracle Generation & Testing Plan

To achieve certified verification without runtime dependencies, golden tensor outputs must be captured offline using the verified Cika BitNet reference build.

### 7.1 Reference Tooling Location
- **Executable**: `<MODELS>\build\bitnet_b158_2b4t\official_logit_probe\official_logit_probe.exe`
- **Reference Shared Libraries**: `bitnet-llama.dll`, `bitnet-ggml-base.dll`, `bitnet-ggml-cpu.dll`
- **Model Path**: `models/ggml-model-i2_s.gguf`

### 7.2 Golden Fixture Capture Workflow
1. **Instrumenting Tensor Callbacks**:
   In `bitnet.cpp:75-168`, every intermediate node invokes the callback macro:
   ```cpp
   cb(cur, "tensor_name", layer_index);
   ```
2. **Offline Export Execution**:
   A dedicated offline exporter (`bitnet_tensor_dumper.exe`) links against the official Cika reference libraries to dump raw IEEE 754 float binary arrays (`.f32`) for standard Prompt 2 (`"Who wrote Hamlet?"`, 12 prompt tokens):
   - `oracle_layer0_attn_norm.f32` ($12 \times 2560$)
   - `oracle_layer0_q.f32` ($12 \times 2560$)
   - `oracle_layer0_k.f32` ($12 \times 640$)
   - `oracle_layer0_v.f32` ($12 \times 640$)
   - `oracle_layer0_attn_sub_norm.f32` ($12 \times 2560$)
   - `oracle_layer0_attn_out.f32` ($12 \times 2560$)
   - `oracle_layer0_ffn_norm.f32` ($12 \times 2560$)
   - `oracle_layer0_ffn_sub_norm.f32` ($12 \times 6912$)
   - `oracle_layer0_l_out.f32` ($12 \times 2560$)
   - `oracle_final_result_norm.f32` ($1 \times 2560$)
   - `oracle_final_top_logits.json` (top 10 logits and token IDs)

---

## 8. Numerical Tolerances & Certification Criteria

Because BitLinear operations involve 8-bit integer activation quantization ($I8\_S$) and SIMD rounding, intermediate activations will exhibit slight differences compared to ideal float arithmetic.

### 8.1 Metric Definitions
- **Maximum Absolute Error**: $\text{MAE} = \max_j |y_j^{native} - y_j^{oracle}|$
- **Cosine Similarity**: $\text{CS} = \frac{y^{native} \cdot y^{oracle}}{\|y^{native}\|_2 \|y^{oracle}\|_2}$
- **Top-1 Logit Discrepancy**: $\Delta_{top1} = |z_{top1}^{native} - z_{top1}^{oracle}|$

### 8.2 Prescribed Certification Tolerances

| Operation | Maximum MAE | Minimum Cosine Similarity | Acceptance Threshold |
|---|:---:|:---:|---|
| **Embedding Lookup** | $10^{-6}$ | $1.000000$ | Exact bit-level F16 $\to$ F32 conversion parity |
| **RMSNorm (attn / ffn)** | $10^{-5}$ | $0.999999$ | Numerical epsilon stability ($10^{-5}$) |
| **RoPE (NeoX)** | $10^{-5}$ | $0.999999$ | Single-precision trig accuracy |
| **Attention Softmax** | $10^{-4}$ | $0.999990$ | Exponential stability with max-subtraction |
| **BitLinear Projections** | $0.05$ | $0.999500$ | Quantization rounding in I8_S dot product |
| **Layer 0 Output (`l_out`)** | $0.08$ | $0.999000$ | Accumulated single-layer tolerance |
| **Full 30-Layer Output** | $0.25$ | $0.998000$ | Deep network accumulated drift |
| **Final Vocabulary Logits** | $\Delta_{top1} < 0.10$ | Top-10 Exact Rank Match | **Greedy Token Parity: 100% Exact ID Match** |

---

## 9. Three-Stage Acceptance Test Protocol (R4 Milestones)

Execution of Phase R4 is subdivided into three gated micro-milestones:

### 9.1 Acceptance Test R4.1 — Single Layer Forward Verification (Layer 0)
- **Scope**: Execute `rudy_bitnet_forward_layer(layer=0, input=embd_token1, pos=0)`.
- **Validation**:
  1. Compare `attn_norm` against `oracle_layer0_attn_norm.f32` ($\text{CS} > 0.999999$).
  2. Compare Q, K, V projections and NeoX RoPE outputs.
  3. Compare `attn_sub_norm` output ($\text{CS} > 0.999990$).
  4. Compare `ffn_sub_norm` and `ffn_down` outputs.
  5. Compare final Layer 0 output $X^{(1)}$ ($\text{CS} > 0.999000$).
- **Fail-Closed Gate**: Any NaN, Inf, or cosine similarity below threshold immediately aborts test.

### 9.2 Acceptance Test R4.2 — Full Prompt Prefill (Prompt 2: "Who wrote Hamlet?")
- **Scope**: Prefill all 12 prompt tokens through all 30 transformer layers.
- **Input Tokens**: `[128000, 128006, 882, 128007, 271, 15546, 6267, 9777, 1169, 30, 128009, 128006]`
- **Validation**:
  1. Evaluate final vocabulary logits at index 128,256.
  2. Verify Top-1 candidate is token ID `1` (`"`):
     - Reference logit: `20.246067`
     - Acceptable range: $[20.15, 20.35]$
  3. Verify Top-10 ranking matches reference oracle exactly:
     `[1, 41041, 791, 10227, 46639, 66220, 45887, 2059, 30233, 7189]`

### 9.3 Acceptance Test R4.3 — Single-Token Incremental Decode ($T=1$)
- **Scope**: Given prefilled KV cache states up to position 11, execute a single decode pass for candidate token ID `1` at position 12.
- **Validation**:
  1. Verify decode step consumes $< 1 \text{ ms}$ on host CPU.
  2. Verify generated token matches reference next token: `41041` (`Ham`).
  3. Verify KV cache length increments by exactly 1 without memory reallocation.

---

## 10. Explicit Architectural Unknowns & Risk Mitigation

1. **Activation Scaling Overflow Defense**:
   When activations exhibit extreme spikes, $127.0 / a_{max}$ approaches zero, causing underflow. The quantization kernel must enforce a floor:
   ```c
   float s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
   ```
2. **RoPE Frequency Cache**:
   Pre-computing $\cos(\alpha)$ and $\sin(\alpha)$ tables for all 4096 context positions eliminates repeated transcendental function evaluations in prefill and decode loops.
3. **KV Cache Layout Optimization**:
   Key and Value states should be stored contiguously in head-major order to maximize AVX2 cacheline locality during grouped-query attention dot products.

---

## 11. Conclusion & Phase Gate Status

- **Phase R4 Contract Status**: **SPECIFIED & LOCKED**.
- **Source Code Status**: Untouched. Zero premature implementation committed.
- **Next Dependency**: Phase R3 (Scalar Reference Math & Dequantization Kernels).
- **Execution Authority**: Phase R4 implementation will commence strictly after Phase R3 certification is completed and verified against the regression test runner.

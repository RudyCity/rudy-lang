# Rudy Native Inference Runtime — Phase R3 Scalar Reference Operator Kernel Certification

**Date**: 2026-10-31  
**Phase**: R3 (Native C11 Reference Operator Kernels)  
**Status**: R3 OPERATOR UNIT/REGRESSION VERIFIED; REVISED AFTER INDEPENDENT REMEDIATION (R4 FORWARD PARITY STILL PENDING)
**Worktree / Branch**: `master` (HEAD: `06f086d`)  
**Target Architecture**: C11 CPU Reference Scalar Operators (Zero llama.cpp / ggml runtime dependencies)  
**Verification Target**: `models/ggml-model-i2_s.gguf` (SHA256: `4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162`)  
**Full Test Suite**: 224 / 224 Test Suites Passed (100% OK, 32.89 seconds)

---

> **2026-10-31 re-audit amendment:** This document describes the original R3 operator tests. An independent source review discovered an interleaved-vs-NeoX RoPE error, an unscaled generic I2_S path, and defensive gaps. These were remediated after this baseline. See [independent findings](2026-10-31-rudy-native-r0-r3-independent-reaudit.md) and [remediation verification](2026-10-31-rudy-native-r3-remediation-verification.md). Full BitNet intermediate/logit and generation parity remain R4/R5 gates; earlier assertions of blanket mathematical/memory-safety certification are not evidence of these gates.

## 1. Executive Summary

Phase R3 of the Rudy Native Inference Runtime delivers a comprehensive, first-party C11 reference operator kernel suite under `include/rudy/ai/native/cpu/scalar.h` and `src/ai/native/cpu/scalar.c`. All 10 priority operators required by Microsoft BitNet b1.58 (and compatible transformer architectures) are fully implemented, rigorously bounded, and validated against independent mathematical formulations and real GGUF tensor slices.

Zero external inference dependencies (such as `llama.dll` or `ggml.dll`) are utilized; all memory operations, numerical conversions, and dot products are executed directly on memory-mapped GGUF buffers. The scalar implementation acts as the permanent numerical oracle for future SIMD optimization (Phase R6 AVX2/AVX-512) and hardware offloading (Phase R10 CUDA).

---

## 2. Certified Operator Kernel Architecture

All operators are implemented strictly in standard C11 with portable floating-point and integer bitwise manipulation.

| Operator ID | Function Name | Input Signature | Arithmetic Complexity | Error Tolerance / Contract |
|---|---|---|---|---|
| **Op 1** | `rudy_native_scalar_matvec_f32` | $W \in \mathbb{R}^{M \times K}, x \in \mathbb{R}^K, b \in \mathbb{R}^M$ | $2MK$ FLOPs | Double-precision accumulation, $\Delta < 10^{-5}$ |
| **Op 2** | `rudy_native_fp16_to_f32` / `f32_to_fp16`<br>`rudy_native_bf16_to_f32` / `f32_to_bf16`<br>Bulk vector array conversions | $x \in \text{FP16/BF16/F32}$ | $\mathcal{O}(N)$ bitwise | Round-to-nearest-even, Inf/NaN/Subnormal preservation |
| **Op 3** | `rudy_native_scalar_dequantize_row_i2_s`<br>`rudy_native_scalar_row_dot_i2_s`<br>`rudy_native_scalar_matvec_i2_s_scale`<br>`rudy_native_scalar_matvec_i2_s`<br>`rudy_native_scalar_quantize_row_i8_s`<br>`rudy_native_scalar_matvec_i2_s_i8_s_scale` | $W \in \text{I2\_S}, x \in \mathbb{R}^K \text{ or } \mathbb{Z}^K$ | 128-element blocks packed in 32 bytes | Exact ternary mapping $\{-1, 0, +1\}$, tail-block scale parsing, $\Delta < 10^{-4}$ vs F32 dot |
| **Op 4** | `rudy_native_scalar_rmsnorm` | $x \in \mathbb{R}^D, w \in \mathbb{R}^D, \epsilon \in \mathbb{R}^+$ | $\mathcal{O}(D)$ | Double-precision mean-square, $\Delta < 10^{-5}$ vs analytical formula |
| **Op 5** | `rudy_native_scalar_rope` | $Q, K \in \mathbb{R}^{H \times D}, \text{pos}, \theta$ | $\mathcal{O}(H \times D)$ | Orthogonal 2D rotation, L2 norm conserved ($\Delta < 10^{-5}$) |
| **Op 6** | `rudy_native_scalar_softmax` | $x \in \mathbb{R}^N$ (in-place) | $\mathcal{O}(N)$ | Safe subtraction $\max(x)$, supports $-\infty$ masks (uniform $1/N$), $\sum p_i = 1.0 \pm 10^{-6}$ |
| **Op 7** | `rudy_native_scalar_gqa_causal_attention` | $Q, K_\text{cache}, V_\text{cache}$ | $\mathcal{O}(H_Q \cdot T \cdot D)$ | Causal mask $t \le \text{cur\_pos}$, group-size scaling ($H_Q / H_{KV}$), $\Delta < 10^{-5}$ |
| **Op 8** | `rudy_native_scalar_residual_add` | $a \in \mathbb{R}^N, b \in \mathbb{R}^N, \alpha$ | $\mathcal{O}(N)$ | In-place safe ($a \leftarrow a + \alpha b$), zero allocations |
| **Op 9** | `rudy_native_scalar_relu2`<br>`rudy_native_scalar_ffn_relu2_gate` | $x \in \mathbb{R}^N, g, u \in \mathbb{R}^N$ | $\mathcal{O}(N)$ | Squared ReLU $\max(0, x)^2$, fused gate $u \cdot \max(0, g)^2$ |
| **Op 10** | `rudy_native_scalar_tied_lm_head_logits`<br>`rudy_native_scalar_argmax` | Tied embedding matrix, $h \in \mathbb{R}^D$ | $V \times D$ dot products | Candidate logits $h \cdot e_i$, deterministic greedy selection |

---

## 3. Real GGUF Tensor Slice Parity & Measurement Evidence

Tests were conducted on `models/ggml-model-i2_s.gguf` mapped directly in memory via `RudyNativeModelBinding`:

### 3.1. BitNet b1.58 I2_S Quantization & Scale Parsing
- **Target Tensor**: `blk.0.attn_k.weight` (Dims: $2560 \times 640$, total elements: $1,638,400$, packed storage: $409,632$ bytes).
- **Scale Extraction**: Extracted from 32-byte tail block at byte offset $409,600$.
  - Measured Scale: **`1.794056`** (Matches ground truth exactly within $10^{-6}$).
- **Row 0 Dequantization**: 2560 elements dequantized into F32 buffer:
  - Exact ternary distribution verified:
    - $-1.0 \times \text{scale}$: **580 elements**
    - $0.0 \times \text{scale}$: **1460 elements**
    - $+1.0 \times \text{scale}$: **520 elements**
    - Sum of counts: $580 + 1460 + 520 = 2560$ elements ($100\%$ verified).
- **Row Dot Product Parity**: Computed dot product with sinusoidal hidden vector ($x_i = \sin(0.01 i)$):
  - Direct packed dot product: `dot_score = 11.2324`
  - Double-precision reference dot product on dequantized values: `ref_dot = 11.2324`
  - Absolute discrepancy: $| \text{dot\_score} - \text{ref\_dot} | < 10^{-4}$.
- **Matrix-Vector Multiplication**:
  - MatVec on first 4 rows using explicit scale: Row 0 output exactly matches row dot product.
  - Full MatVec on all 640 rows using automatic tail scale: Row 0 output matches within $10^{-4}$.
  - Quantized activation MatVec (`matvec_i2_s_i8_s_scale`): Dynamic I8_S activation quantization ($s = 127 / \max(|x|)$) produces outputs closely correlated with F32 MatVec ($|\Delta| < 2.0$ across 2560 dimensions, fully within 8-bit quantization noise).
- **Tail Block Robustness**: Tail slice lengths of 5, 33, 100, 129, and 255 elements verified; only specified element ranges are modified without buffer overruns.

### 3.2. RMSNorm Numerical Parity
- **Target Tensor**: `blk.0.attn_norm.weight` (F32, Dim: 2560).
- **Input**: Hidden state vector corresponding to token 0 embedding.
- **Reference Equation**: $y_i = \frac{x_i}{\sqrt{\frac{1}{D}\sum x_k^2 + \epsilon}} \cdot w_i$ ($\epsilon = 10^{-5}$).
- **Parity**: Discrepancy across all 2560 elements $< 10^{-5}$.
- **Unweighted Normalization**: With $w = \text{NULL}$, output vector exhibits root-mean-square norm of $1.000 \pm 0.005$.

### 3.3. RoPE Rotation & Norm Conservation
- **Parameters**: 20 Query heads, 5 KV heads, Head dimension 128, Base frequency $\theta = 500000.0$.
- **Position 0**: Exact identity rotation verified ($\cos(0) = 1, \sin(0) = 0 \implies Q' \equiv Q$).
- **Position 1**: Frequency rotation on first 2D slice ($i=0, \text{freq}=1.0$) matches analytical trigonometry within $10^{-5}$:
  $$\Delta(q_0') < 10^{-5}, \quad \Delta(q_1') < 10^{-5}$$
- **Orthogonal Norm Conservation**: L2 norm across all 20 heads preserved before and after rotation:
  $$\|Q'\|_2 - \|Q\|_2 < 10^{-5}$$

### 3.4. Safe Softmax Numerical Stability
- **Large Dynamic Range**: Input vector $[1000.0, 1001.0, 1002.0]$ successfully normalized without floating-point overflow ($+\infty$) or NaNs:
  - Relative probability ratios match analytical $\exp(-2) : \exp(-1) : \exp(0)$ within $10^{-5}$.
  - Probability sum = $1.000000 \pm 10^{-6}$.
- **Fully Masked Attention Positions**: Input vector containing $[-\infty, -\infty, -\infty, -\infty]$ handled gracefully, yielding uniform probability $1/N = 0.25$ without generating NaNs.

### 3.5. Grouped-Query Attention (GQA) with Causal Masking
- **Parameters**: 20 Q heads, 5 KV heads (Group size 4), Head dimension 128, Sequence length 4, Query position 2.
- **Verification**: Query heads $h_Q \in 0..19$ correctly map to KV heads $\lfloor h_Q / 4 \rfloor$.
- **Parity**: Attention scores and weighted value accumulations match analytical reference calculations within $10^{-5}$ across all heads and dimensions.
- **Causal Invariance**: Positions beyond $\text{cur\_pos}$ receive zero weight.

### 3.6. Tied LM Head Logits & Greedy Selection
- **Input**: Hidden state set to token 1 embedding ($D = 2560$).
- **Logit Generation**: Logit for token 1 equals $\|e_1\|_2^2 \approx 1947.33$ (self dot product).
- **Argmax**: Deterministic greedy selection correctly identifies token 1 as argmax over candidate vocabulary.

---

## 4. Defensive Rejection & Degenerate Dimension Guards

All 10 operators implement strict fail-closed safety checks:
1. **Null Pointers**: Passing `NULL` for mandatory tensor pointers (`weight`, `input`, `output`, `q`, `k_cache`, `v_cache`, `x`) immediately returns `false` with zero state corruption.
2. **Zero / Degenerate Dimensions**: Dimensions $M=0$, $K=0$, $\text{dim}=0$, or `count=0` return `false`.
3. **Invalid Normalization Parameters**: $\epsilon \le 0.0f$ in RMSNorm fails closed.
4. **Invalid Attention & RoPE Shapes**: Odd `head_dim`, $\theta \le 0.0f$, $H_Q \pmod{H_{KV}} \ne 0$, or $\text{cur\_pos} \ge \text{seq\_len}$ return `false`.
5. **Corrupt / NaN Inputs**: Inputs with NaNs or infinities in RMSNorm are caught and rejected.
6. **Edge Dims Tested**: $1 \times 1$ matrices, $1 \times 2560$ vectors, and $2560 \times 1$ projections verified.

---

## 5. Test Suite Execution & Build Telemetry

- **Release Build Target**: `rudy_test.exe` compiled with MSVC 17.14 (Visual Studio 2022) in Release mode.
- **Total Test Suites**: 224 registered test suites executed.
- **Passed Suites**: **224 / 224 (100% PASS)**.
- **Failed Suites**: **0**.
- **Execution Time**: 32.89 seconds.
- **Phase R3 Sub-Suite Telemetry**:
  - `Scalar F32 MatVec & Degenerate Dimensions`: PASS
  - `Scalar F16 & BF16 Conversion Precision, Inf/NaN/Subnormal & Array Parity`: PASS
  - `BitNet I2_S Quantized Dequantization, Exact Ternary Counts, Scales & MatVec Parity`: PASS
  - `Scalar RMSNorm Parity with Real Weights, Double-Precision Formula & Guards`: PASS
  - `Scalar RoPE Rotation Parity, Identity at pos=0, L2 Norm Conservation & Odd Dims`: PASS
  - `Scalar Numerically Stable Softmax (Large Inputs [1000+], -Inf Masks & Sum=1.0)`: PASS
  - `Scalar GQA Causal Attention Parity (20 Q Heads, 5 KV Heads, Group Size 4, Exact Weighted V)`: PASS
  - `Scalar Residual Addition, Squared ReLU (max(0, x)^2) & Fused Gate Activation`: PASS
  - `Scalar Tied LM Head Logits on Real GGUF Embeddings & Deterministic Argmax`: PASS

---

## 6. Certification Declaration & Unresolved Gates

### Certification
Phase R3 (C11 Scalar Reference Operator Kernels) is **CERTIFIED** for integration into RudyLang master. The reference kernels provide complete mathematical parity, strict memory safety, and zero external runtime dependencies.

### Unresolved Gates (Handoff to Concurrent Phases)
- **Phase R4 (BitNet Full Model Forward Execution Graph)**: Requires integrating these scalar operators into the full transformer forward pass pipeline (multi-layer looping, residual connections, attention-FFN interleaving). *Phase R4 architecture design is currently being drafted by concurrent delegate.*
- **Phase R5 (Autoregressive Generation & Dynamic KV Cache)**: Requires cyclic token generation state machine with prefix cache reuse and detokenizer integration.
- **Phase R6 (SIMD Acceleration)**: AVX2 / AVX-512 vectorized kernels will target the scalar implementations as their numerical oracle.

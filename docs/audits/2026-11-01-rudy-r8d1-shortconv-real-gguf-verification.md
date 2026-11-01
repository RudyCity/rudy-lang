# Rudy Lang R8-D1 — Native LFM3-1.7B Gated ShortConv Real-GGUF Verification

Date: 2026-11-01 (Asia/Jakarta)
Project: `G:\project\rudy-lang`, branch `master`, worktree-free in-place changes.
Scope: **R8-D1 First-Party C11 ShortConv Kernel & 13-Layer State Engine**. Gated causal depthwise 1D convolution (width 7, hidden 2048, 3-way projection 6144, dual-gate modulation, sandwich RMSNorm). No attention (R8-D2), FFN (R8-D3), or generation readiness (R8-E) is claimed.

---

## 1. Executive Summary & Gate Status

- **Status:** **PASS** (R8-D1 Scope Complete).
- **Core Verification Highlights:**
  - Implemented standalone, isolated C11 native shortconv kernel and state lifecycle in `include/rudy/ai/native/lfm3_shortconv.h` and `src/ai/native/lfm3_shortconv.c`.
  - Zero external dependencies: no `llama.dll`, no `llama.cpp`, 100% first-party C11.
  - Derived exact mathematical formulation from official LiquidAI upstream repositories (`lfm3_conv.py` and `modeling_lfm3.py`).
  - Tested against real GGUF weights (`G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf`, 1,099,627,808 bytes, 287 tensors) without copying or mutating the model file.
  - Layer 0 Step 0 output projection L2 norm matches independent PyTorch oracle to within $2.75 \times 10^{-7}$ relative error.
  - Layer 0 Step 1 output projection L2 norm matches independent PyTorch oracle to within $1.86 \times 10^{-7}$ relative error.
  - Multi-token sequence prefill vs token-by-token decode yields exact bitwise equivalence across all channels and state taps.
  - Full sandwich RMSNorm block step matches PyTorch reference to $< 10^{-6}$ relative error.
  - 100% pass across all targeted and regression test suites.

---

## 2. Upstream LiquidAI Reference & Mathematical Derivation

Inspection of official LiquidAI upstream code (`lfm3_conv.py` and `modeling_lfm3.py` at `https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/lfm3_conv.py`) establishes the exact mathematical specification for LFM3 ShortConv blocks:

### 2.1 Dimensional Parameters
- Model Hidden Dimension ($D$): 2048
- ShortConv In-Projection Dimension ($3D$): 6144
- ShortConv Out-Projection Dimension ($D$): 2048
- Conv Kernel Width ($K$): 7 taps
- Number of Convolution Layers: 13 (out of 24 total transformer layers)
- Weight Precision: Q4_K for projections, F32 for convolution kernel and RMSNorm scale

### 2.2 Mathematical Sequence per Token
1. **Sandwich Input RMSNorm:**
   $$x_{\text{norm}} = \text{RMSNorm}(x_{\text{in}}, \gamma_{\text{attn\_norm}})$$
2. **Input Projection:**
   $$Z = W_{\text{in\_proj}} \cdot x_{\text{norm}} \quad (Z \in \mathbb{R}^{6144})$$
3. **Exact 3-Way Partitioning (Order-Critical):**
   $$B = Z[0 \dots 2047]$$
   $$C = Z[2048 \dots 4095]$$
   $$x = Z[4096 \dots 6143]$$
4. **Gate 1 Modulation:**
   $$u = B \odot x \quad (\text{Raw elementwise product; NO SiLU, NO Sigmoid, NO ReLU})$$
5. **Causal Depthwise 1D Convolution (Width 7):**
   - Shift state buffer left by 1 tap: $\text{slot}[c, k] \leftarrow \text{slot}[c, k+1]$ for $k=0 \dots 5$.
   - Insert new sample at tap index 6: $\text{slot}[c, 6] \leftarrow u[c]$.
   - Compute channel-wise dot product:
     $$v[c] = \sum_{k=0}^{6} \text{slot}[c, k] \cdot W_{\text{conv}}[c, k]$$
6. **Gate 2 Modulation:**
   $$y = C \odot v \quad (\text{Raw elementwise product})$$
7. **Output Projection:**
   $$x_{\text{proj}} = W_{\text{out\_proj}} \cdot y \quad (x_{\text{proj}} \in \mathbb{R}^{2048})$$
8. **Sandwich Output RMSNorm & Residual Addition:**
   $$x_{\text{post}} = \text{RMSNorm}(x_{\text{proj}}, \gamma_{\text{post\_attn\_norm}})$$
   $$x_{\text{out}} = x_{\text{in}} + x_{\text{post}}$$

*Note on architectural differences:* Unlike attention layers which use sigmoid head-gating, LFM3 ShortConv gating is strictly linear elementwise multiplication.

---

## 3. Layer Topology & Memory Lifecycle

### 3.1 Layer Assignment Mapping
LFM3-1.7B interleaves Conv and Attention layers across its 24 total transformer blocks. ShortConv layers occupy:
- Block 0 (ShortConv)
- Block 1 (ShortConv)
- Blocks 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23 (ShortConv, 11 layers)
- Total ShortConv layers = 13

The implementation provides a checked, bidirectional mapping function:
```c
int rudy_native_lfm3_shortconv_layer_to_slot(uint32_t layer_idx);
uint32_t rudy_native_lfm3_shortconv_slot_to_layer(uint32_t slot_idx);
```
- Layer 0 $\to$ Slot 0
- Layer 1 $\to$ Slot 1
- Odd layers $L \in \{3, 5, \dots, 23\} \to \text{Slot } 1 + (L - 1) / 2 \in \{2, 3, \dots, 12\}$
- Even layers $L \in \{2, 4, \dots, 22\} \to -1$ (rejected as non-conv attention layers)

### 3.2 State Memory Management
- Each layer holds $7 \times 2048 = 14,336$ F32 values (57,344 bytes).
- Full 13-layer model state: $13 \times 14,336 = 186,368$ F32 values ($745,472$ bytes, $\approx 745$ KB).
- Stack quota safety: `RudyLFM3ShortConvState` is heap-allocated via `rudy_native_lfm3_shortconv_state_init()` to guarantee no stack overflows on standard 1MB Windows thread stacks.
- Lifecycle operations implemented:
  - `rudy_native_lfm3_shortconv_state_init()`: Allocates and clears state with validation magic.
  - `rudy_native_lfm3_shortconv_state_reset()`: Clears tap history while preserving allocation.
  - `rudy_native_lfm3_shortconv_state_reset_layer()`: Clears single layer slot history.
  - `rudy_native_lfm3_shortconv_state_checkpoint()` & `_restore()`: Snapshots for speculative decoding / tree search.
  - `rudy_native_lfm3_shortconv_state_free()`: Zeroes buffer and securely deallocates memory.

---

## 4. Test Verification & Real-GGUF Microparity Evidence

### 4.1 Test Artifacts & Fixtures
- Test runner suite: `tests/test_suite_native_lfm3_shortconv.c`
- Python oracle generator: `tools/ai/lfm3_shortconv_real_oracle.py`
- Emitted test vector fixture: `tests/fixtures/lfm3_shortconv_real_vectors.inc`
- JSON oracle dump: `docs/audits/2026-11-01-rudy-r8d1-shortconv-real-gguf-oracle.json`
- Model file inspected: `G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf`

### 4.2 Test Suite Execution Results

#### Test 1: Topology and Lifecycle (`test_lfm3_shortconv_topology_and_lifecycle`)
- Verified all 24 layer indices: exactly 13 valid conv slots, 11 rejected attention slots.
- Verified bidirectional mapping invariant: `slot_to_layer(layer_to_slot(L)) == L`.
- Verified checkpoint and restore: exact bitwise recovery of internal state buffers.
- Verified state reset: zeroing of all taps and `valid_count = 0`.
- **Result:** **PASS**.

#### Test 2: Causal 1D Conv Synthetic Oracle (`test_lfm3_shortconv_causal_conv1d_synthetic_oracle`)
- 4 channels, width 7, 10 synthetic time steps.
- Tested causal tap shift mechanism: oldest tap dropped, newest tap placed at tap index 6.
- Compared step-by-step decoding vs batched sequence prefill: identical bitwise output.
- Compared against analytical mathematical sum: exact floating point parity.
- **Result:** **PASS**.

#### Test 3: Pure F32 Synthetic Oracle & Safety (`test_lfm3_shortconv_f32_synthetic_oracle`)
- Tested 3-way projection partitioning ($B, C, x$).
- Verified dual-gating modulation ($u = B \odot x$, $y = C \odot v$).
- Injected IEEE 754 NaN and Inf: verified immediate fail-closed rejection with error code `RUDY_AI_ERROR_INVALID_PARAM` and state rollback (state untouched).
- **Result:** **PASS**.

#### Test 4: Negative & Fail-Closed Boundaries (`test_lfm3_shortconv_negative_and_fail_closed`)
- NULL pointer checks for all parameters: rejected with `RUDY_AI_ERROR_INVALID_PARAM`.
- Invalid dimensions ($D \neq 2048$, $3D \neq 6144$): rejected.
- Attention layers (e.g. layer 2, 4): rejected with `RUDY_AI_ERROR_UNSUPPORTED`.
- Uninitialized state (corrupted/missing magic): rejected.
- Mismatched model/state configs: rejected.
- **Result:** **PASS**.

#### Test 5: Real GGUF Layer 0 Microparity (`test_lfm3_shortconv_real_gguf_layer0_microparity`)
- Token 0 (BOS token 1 embedding from GGUF):
  - Pre-conv RMSNorm matches PyTorch: L2 norm = `0.9997559`
  - Step 0 out_proj L2 norm:
    - PyTorch Expected: `0.177965042889`
    - Rudy C11 Actual: `0.177964993880`
    - Relative Error: $2.75 \times 10^{-7}$ (Tolerance: $1.0 \times 10^{-5}$)
- Token 1 (Embedding from GGUF):
  - Step 1 out_proj L2 norm:
    - PyTorch Expected: `0.159700319171`
    - Rudy C11 Actual: `0.159700289459`
    - Relative Error: $1.86 \times 10^{-7}$ (Tolerance: $1.0 \times 10^{-5}$)
- Prefill vs Decode Multi-Token Equivalence:
  - Sequence $[0, 1]$ passed in batch via `rudy_native_lfm3_shortconv_forward_sequence` vs step-by-step via `rudy_native_lfm3_shortconv_forward_step`:
  - Step 0 out_proj difference: `0.0000000000` (exact bitwise match)
  - Step 1 out_proj difference: `0.0000000000` (exact bitwise match)
- Full Sandwich RMSNorm Residual Step:
  - PyTorch Expected Step 0: `0.022067759186`
  - Rudy C11 Actual Step 0: `0.022067757303` (Relative Error: $8.53 \times 10^{-8}$)
  - PyTorch Expected Step 1: `0.022080352530`
  - Rudy C11 Actual Step 1: `0.022080350667` (Relative Error: $8.44 \times 10^{-8}$)
- **Result:** **PASS**.

---

## 5. Build & Test Commands Log

| Command | Target / Suite | Time | Exit Code | Result |
|---|---|---|---|---|
| `cmake --build build --config Release --target rudy_test` | MSVC Release Compilation & Link | 15.4s | 0 | PASS (Zero Errors) |
| `.\build\Release\rudy_test.exe testNativeLFM3ShortConvSuite` | LFM3 Native ShortConv Suite (5/5 tests) | 802 ms | 0 | PASS |
| `.\build\Release\rudy_test.exe testNativeLFM3Suite` | LFM3 GGUF Tensor Suite | 10.78s | 0 | PASS |
| `.\build\Release\rudy_test.exe testNativeLFM3TokenizerSuite` | LFM3 Tokenizer Suite (10/10 tests) | 2.30s | 0 | PASS |
| `.\build\Release\rudy_test.exe testNativeInferenceSuite` | BitNet 30-Layer & Generation Regression | 721.41s | 0 | PASS (100% OK) |

---

## 6. Non-Claims & Pending Scope (R8-E Remains Pending)

1. **No Forward Readiness Claimed:**
   - Full model forward execution (`rudy_native_forward_eval`) for LFM3 remains gated on R8-D2 (Attention / SWA) and R8-D3 (FFN & Block Assembly).
2. **No Generation Readiness Claimed:**
   - Text generation (`rudy_native_generate`) remains gated on R8-E.
   - Model capability flag remains strictly `RUDY_NATIVE_CAP_TENSOR_BOUND`.
3. **Hardware Acceleration:**
   - The current ShortConv kernel is an AVX2-compatible scalar C11 implementation. AVX2/AVX-512 vectorization optimizations are deferred to optimization passes after numerical correctness is locked.

---

## 7. Change Control & File Boundaries

Only the following files are scoped for the R8-D1 delivery:
- `include/rudy/ai/native/lfm3_shortconv.h` (NEW)
- `src/ai/native/lfm3_shortconv.c` (NEW)
- `tests/test_suite_native_lfm3_shortconv.c` (NEW)
- `tests/test_suites.h` (MODIFIED: suite registration)
- `tests/test_runner.c` (MODIFIED: runner dispatch)
- `tests/fixtures/lfm3_shortconv_real_vectors.inc` (NEW: reference vectors)
- `tools/ai/lfm3_shortconv_real_oracle.py` (NEW: independent PyTorch oracle)
- `tools/ai/lfm3_shortconv_emit_c_vectors.py` (NEW: C header generator)
- `docs/audits/2026-11-01-rudy-r8d1-shortconv-real-gguf-oracle.json` (NEW: fixture data)
- `docs/audits/2026-11-01-rudy-r8d1-shortconv-real-gguf-verification.md` (NEW: this audit document)
- `CMakeLists.txt` (MODIFIED: target sources)

All unrelated files (`src/stdlib/builtin_stdlib_io.c`, `include/rudy/core/bigint.h`, `src/core/bigint.c`, `include/rudy/core/object.h`, `src/core/memory.c`) are preserved untouched.
No git worktree was created; no branch was changed; no git push was executed.

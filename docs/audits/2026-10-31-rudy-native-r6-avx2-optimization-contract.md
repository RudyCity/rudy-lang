# Rudy Native Inference Runtime — Phase R6 AVX2 Optimization Contract & Architectural Specification

Date: 2026-10-31  
Workspace: `<REPO>`  
Branch: `master`  
Commit Baseline: `11bb518` (Post-R2 Tokenizer Certified; concurrent docs committed)  
Parent Plan: `docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md`  
Preceding Audits:
- `docs/audits/2026-10-30-rudy-native-runtime-r0-baseline.md` (Verified 30.60 tok/s Baseline)
- `docs/audits/2026-10-30-rudy-native-runtime-r2-tokenizer-certification.md` (100% Tokenizer Parity)
- `docs/audits/2026-10-31-rudy-native-r4-bitnet-forward-contract.md` (Forward Graph Contract)
Status: **PARALLEL PREPARATION ONLY — OPTIMIZATION CONTRACT (IMPLEMENTATION FROZEN PENDING R3 SCALAR & R5 GENERATION CERTIFICATION)**

---

## 1. Scope, Purpose & Governance Mandates

### 1.1 Objective
This specification establishes the definitive architectural, mathematical, and vectorized kernel execution contract for **Phase R6 (AVX2 CPU Backend)** of the Rudy Native Inference Runtime.

The ultimate objective of Phase R6 is to elevate the runtime performance of real GGUF model execution (specifically Microsoft BitNet b1.58 2B4T `I2_S` ternary weights) to practical, interactive CPU speeds on x86-64 hardware without external runtime dependencies (no `llama.dll`, no `ggml.dll`), while preserving strict scalar fallback, bit-level correctness, and zero illegal instruction hazards on older CPUs.

### 1.2 Strict Governance & Engineering Invariants
1. **Preparation Only (Zero Code Prematurity)**:
   Per the master plan dependency graph:
   $$\text{R0 (Baseline)} \to \text{R1 (Binding)} \to \text{R2 (Tokenizer)} \to \text{R3 (Scalar Math)} \to \text{R4 (Forward Pass)} \to \text{R5 (Generation)} \to \text{R6 (AVX2)}$$
   **NO implementation of Phase R6 SIMD kernels may be integrated into the execution engine until Phase R3 (Scalar Reference Math) and Phase R5 (Multi-token Generation Loop) are fully certified**. Phase R6 is explicitly **NOT implemented and NOT certified**.
2. **Sole Code Writer Invariant**:
   The R3 agent is the sole designated writer for reference execution code. This R6 contract document is strictly read-only with respect to codebase sources.
3. **No Certification Claims Before Measured Tests**:
   Throughput goals ($\ge 80\%$ external oracle) and memory footprint limits ($\text{RSS} \le 110\%$ external oracle) are designated strictly as **engineering targets**, never as achievements.
4. **Preservation of Preexisting Workspace State**:
   Dirty working tree modifications (`src/stdlib/builtin_stdlib_io.c` and untracked master plan `docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md`) must be preserved untouched. No git operations (`git add`, `git commit`, `git checkout`, `git reset`, `git clean`) may be executed.
5. **Zero Illegal Instructions on Non-AVX2 Hardware**:
   Every vectorized instruction sequence must be protected by genuine dynamic runtime CPU feature detection. Running on an SSE-only, AVX1-only, or emulated x86 CPU must fall back seamlessly to pure scalar C11 code without raising `STATUS_ILLEGAL_INSTRUCTION` (0xC000001D / `SIGILL`).

---

## 2. Comprehensive Audit of Current Codebase State

An exhaustive audit of the existing Rudy codebase was conducted to evaluate existing CPU detection, compiled AVX2 quant/matvec routines, benchmarking tools, and ternary semantics.

### 2.1 Audit of x86 CPU Feature Detection
Inspection of `src/runtime/simd_vector.c` reveals the current runtime feature detection function:

```c
// File: src/runtime/simd_vector.c (lines 10-16)
bool simdIsAvx2Supported(void) {
#if defined(__AVX2__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
    return true;
#else
    return false;
#endif
}
```

#### Critical Vulnerability Analysis:
1. **Compile-Time False Assumption**:
   Under MSVC x64 compilation (`_MSC_VER && _M_X64`), `simdIsAvx2Supported()` returns `true` unconditionally at compile time without executing a single instruction to query the host CPU!
2. **Absence of CPUID Query**:
   A repository-wide audit revealed **zero calls** to `__cpuid` or `__cpuidex`. Neither CPUID Leaf 1 (ECX bit 28 for AVX, bit 12 for FMA, bit 27 for OSXSAVE) nor Leaf 7 Subleaf 0 (EBX bit 5 for AVX2) are checked.
3. **Absence of OSXSAVE / XCR0 Context Check**:
   There are zero calls to `_xgetbv`. Even if a CPU supports AVX2 in hardware, if the host OS or hypervisor has disabled YMM state saving (XCR0 bits 1 and 2), issuing AVX/AVX2 instructions will immediately trap into the kernel and terminate the process.
4. **Hard Crash Hazard**:
   If an MSVC-built binary is distributed or run on an older CPU (e.g., Intel Nehalem, Westmere, early Celeron/Pentium, early AMD Athlon, or a cloud VM with masked instruction sets), any code gated by `if (simdIsAvx2Supported())` will attempt to execute AVX2 instructions (`_mm256_*`) and immediately crash with `STATUS_ILLEGAL_INSTRUCTION` (0xC000001D).

### 2.2 Audit of Compiled AVX2 Quant & Matvec Paths in Rudy
The repository contains several experimental AVX2 routines across different subsystems. Each was audited for applicability to BitNet GGUF execution:

| Subsystem / File | Function / Path | Implementation Details | Verdict for BitNet GGUF |
|---|---|---|---|
| `src/ai/gguf_pure_inference.c` | `ggufDotProductQ4_0_AVX2` | Unpacks 4-bit nibbles, converts via `_mm256_cvtepi32_ps`, multiplies float by float with `_mm256_fmadd_ps`. | Inapplicable to ternary; uses synthetic float conversion; generation loop uses `sinf`/`cosf`. |
| `src/ai/gguf_pure_inference.c` | `ggufDotProductQ8_0_AVX2` | Loads int8, converts to float via `_mm256_cvtepi32_ps`, accumulates via `_mm256_fmadd_ps`. | Inapplicable to ternary; heavy register pressure from 32-bit float expansion. |
| `src/ai/gguf_pure_inference.c` | `ggufFlashAttention2Pure` | Loops over heads and tokens, but contains dynamic `malloc((size_t)seqLen * sizeof(float))` inside the token loop; pure scalar math. | Not vectorized; violates zero-malloc invariant. |
| `src/ai/gguf_pure_inference.c` | `pureApplyRMSNorm` | Computes scalar sum of squares; scales by $1/\text{rms}$. Does not support weight vector scaling $w_i$. | Pure scalar; incomplete semantics. |
| `src/ai/ai_rmdl_gemv.c` | `rmdlRMSNorm` | Contains AVX2 float path (`_mm256_fmadd_ps` sumSq, `_mm256_mul_ps` scale). | Gated purely by compile-time `#if defined(RUDY_HAS_AVX2)`; lacks runtime CPU dispatch. |
| `src/ai/ai_rmdl_gemv.c` | `rmdlApplyRoPE` | Loops over pairs, calls scalar `powf`, `cosf`, `sinf`. Applies adjacent interleaved rotation ($2 \times ic$, $2 \times ic + 1$). | Pure scalar; wrong rotation semantics (BitNet requires NeoX split-half rotation). |
| `src/ai/ai_rmdl_gemv.c` | `mul_sum_i8_pairs_float_avx2` | Uses `_mm256_sign_epi8`, `_mm256_maddubs_epi16`, and `_mm256_madd_epi16` for Q4_0 / Q8_0 dot products. | Highly efficient AVX2 integer MAC idiom; applicable as architectural template for I2_S. |
| `src/ai/ai_rmdl_gemv_subbyte.c` | `rmdlGemvQ1_58_0` | Unpacks 2-bit values from RMDL 10-byte block container (`RmdlBlockQ1_58_0`). | **100% Scalar loop** with bit-shifts and branching; designed for RMDL container (per-block scale), **not** GGUF `I2_S`. |
| `src/stdlib/builtin_stdlib_bitlora.c` | `simdTernaryGemm2BitNative` | Header comment claims "High-performance CPU OpenMP / AVX2 ternary GEMM". | **100% Scalar loop** with bit-shifts and branching (`if (code == 1) sum += x; else if (code == 2) sum -= x;`). Zero AVX2 intrinsics. |

**Audit Conclusion**: There is currently **zero compiled AVX2 implementation for BitNet `I2_S` ternary weights** anywhere in Rudy. Existing paths are either purely scalar, implemented for different container formats (RMDL), or lack dynamic CPU feature gating.

### 2.3 Audit of Benchmark Harness & Verified R0 Baseline
1. **Current Benchmark Facilities**:
   - `rudy model bench <file>` (`src/ai/ai_model_cli.c` line 390): Benchmarks feed-forward passes for RMDL models via `nnForwardDict`.
   - `rudy run-model <file> --bench` (`src/ai/ai_gguf_cli.c` line 543): Measures generative passes for GGUF files by delegating to `llama.dll` (`newLlamaModelTiered` / `newLlamaContext`).
2. **Verified R0 Baseline Evidence**:
   In `docs/audits/2026-10-30-rudy-native-runtime-r0-baseline.md`, the immutable reference baseline for Microsoft BitNet b1.58 2B4T was captured on host hardware:
   - **Host CPU**: AMD Ryzen 7 6800H (8 physical cores, 16 logical threads, base 3.20 GHz, max boost 4.70 GHz)
   - **Host RAM**: 32.00 GB Physical DDR5 RAM
   - **Host OS**: Microsoft Windows 11 Pro 64-bit
   - **Model Artifact**: `models/ggml-model-i2_s.gguf` (1,187,801,280 bytes, SHA-256 `4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162`)
   - **Measured Reference Decode Throughput**: **30.60 tok/s** (single active request, 8 threads)
   - **Measured Reference Prefill Throughput**: **246.58 tok/s** (`n_batch = 512`)
   - **Measured Reference Peak Process RSS**: **1,259.6 MiB** (mmap file-backed weights)
   - **Deterministic Output Tokens**: 5/5 standard prompts verified (Prompt 0 Tokyo, Prompt 1 42, Prompt 2 Hamlet/Shakespeare, Prompt 3 Mars, Prompt 4 Indonesia).

### 2.4 Audit of Actual `I2_S` Format & Mathematical Semantics
BitNet b1.58 2B4T GGUF weights use quantization type `GGML_TYPE_I2_S` (enum value 36):
1. **Container Schema**:
   The BitNet model contains 332 tensors. Every linear projection matrix ($W_Q, W_K, W_V, W_O, W_{gate}, W_{up}, W_{down}$) across all 30 layers uses `I2_S`.
2. **2-Bit Encoding**:
   Each ternary trit $w \in \{-1, 0, +1\}$ is represented by 2 bits:
   $$\text{code} = \begin{cases} 0 & (w = -1) \\ 1 & (w = 0) \\ 2 & (w = +1) \\ 3 & (w = 0 \text{ / padding}) \end{cases}$$
3. **Tensor Scale Placement**:
   Unlike standard GGUF block quants (e.g. Q4_0 which stores a 16-bit scale every 32 weights), `I2_S` stores **one single 32-bit float scale per entire tensor matrix** located immediately after the packed weight buffer at byte offset:
   $$\text{scale\_byte\_offset} = \frac{ne_0 \times ne_1}{4}$$
4. **Packed Column Interleaving**:
   Weights are packed 4 per byte. In memory, weights are grouped into 32-element vectors matching SIMD register width.
5. **Activation Quantization ($I8\_S$) & Exact Mathematical Identity**:
   Given input activation vector $x \in \mathbb{R}^K$:
   $$a_{max} = \max_j |x_j|, \quad s_{act} = \frac{127.0}{a_{max}}, \quad q_j = \text{clamp}(\text{round}(x_j \times s_{act}), -128, 127)$$
   $$a_{sum} = \sum_{j=0}^{K-1} q_j$$
   Because $\text{code}_j = \frac{w_j}{ws} + 1$, multiplying unsigned code by signed activation yields:
   $$\text{raw\_accum} = \sum_{j=0}^{K-1} \text{code}_j \times q_j = \left( \sum_{j=0}^{K-1} \frac{w_j}{ws} q_j \right) + a_{sum}$$
   Therefore, subtracting $a_{sum}$ restores the exact ternary sum:
   $$\text{dot} = (\text{raw\_accum} - a_{sum}) \times \frac{ws}{s_{act}}$$

---

## 3. Dynamic Dispatch Architecture & Hardware Safety

To eliminate illegal instruction hazards, Rudy Native Runtime must implement a two-tier dynamic dispatch system: robust CPU feature detection followed by a function pointer table.

```text
               +-------------------------------------------------------+
               |        rudy_inference_backend_init()                  |
               +-------------------------------------------------------+
                                          |
                      +-------------------+-------------------+
                      |                                       |
                      v                                       v
         [ Check Environment Override ]             [ Execute CPUID & XGETBV ]
         (RUDY_FORCE_SCALAR / NO_AVX2)             Leaf 1, Leaf 7, XCR0 [1:2]
                      |                                       |
                      +-------------------+-------------------+
                                          |
                                          v
                      +---------------------------------------+
                      | Is AVX2 + FMA + OSXSAVE Verified Safe?|
                      +---------------------------------------+
                                     /         \
                             YES    /           \    NO
                                   v             v
            +---------------------------+   +---------------------------+
            | Bind AVX2 Dispatch Ops    |   | Bind Scalar C11 Ops       |
            | - i2_s_matvec_avx2        |   | - i2_s_matvec_scalar      |
            | - rmsnorm_avx2            |   | - rmsnorm_scalar          |
            | - rope_neox_avx2          |   | - rope_neox_scalar        |
            | - softmax_avx2            |   | - softmax_scalar          |
            | - gqa_attention_avx2      |   | - gqa_attention_scalar    |
            | - ffn_relu2_avx2          |   | - ffn_relu2_scalar        |
            | - lm_head_f16_avx2        |   | - lm_head_f16_scalar      |
            +---------------------------+   +---------------------------+
```

### 3.1 True Multi-Level Hardware Feature Detection
A new dedicated module `rudy_cpu_features.h` / `rudy_cpu_features.c` will replace the naive compile-time macro with genuine runtime inspection:

```c
typedef struct RudyCpuFeatures {
    bool has_sse41;
    bool has_avx;
    bool has_avx2;
    bool has_fma;
    bool has_f16c;
    bool has_bmi1;
    bool has_bmi2;
    bool osxsave_enabled;
    bool avx2_usable; /* AVX2 + FMA + OSXSAVE YMM state enabled */
} RudyCpuFeatures;

static RudyCpuFeatures g_cpu_features = {0};
static bool g_cpu_probed = false;

RudyCpuFeatures rudy_cpu_probe_features(void) {
    if (g_cpu_probed) return g_cpu_features;

    RudyCpuFeatures feat = {0};
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    int info[4];

    // 1. Query Leaf 0: Maximum basic leaf support
    __cpuid(info, 0);
    int max_leaf = info[0];

    // 2. Query Leaf 1: SSE4.1, OSXSAVE, AVX, F16C, FMA
    if (max_leaf >= 1) {
        __cpuid(info, 1);
        feat.has_sse41 = (info[2] & (1 << 19)) != 0;
        feat.has_fma   = (info[2] & (1 << 12)) != 0;
        feat.has_f16c  = (info[2] & (1 << 29)) != 0;
        bool osxsave   = (info[2] & (1 << 27)) != 0;
        bool avx       = (info[2] & (1 << 28)) != 0;
        feat.osxsave_enabled = osxsave;
        feat.has_avx = avx;

        // 3. Check OS YMM context preservation via XGETBV
        if (osxsave && avx) {
            unsigned long long xcr0 = _xgetbv(0);
            // Bits 1 and 2 must be set: XMM (bit 1) and YMM (bit 2) state
            if ((xcr0 & 0x6ULL) == 0x6ULL) {
                // 4. Query Leaf 7 Subleaf 0: AVX2, BMI1, BMI2
                if (max_leaf >= 7) {
                    __cpuidex(info, 7, 0);
                    feat.has_bmi1 = (info[1] & (1 << 3)) != 0;
                    feat.has_avx2 = (info[1] & (1 << 5)) != 0;
                    feat.has_bmi2 = (info[1] & (1 << 8)) != 0;

                    if (feat.has_avx2 && feat.has_fma) {
                        feat.avx2_usable = true;
                    }
                }
            }
        }
    }
#endif
    g_cpu_features = feat;
    g_cpu_probed = true;
    return feat;
}
```

### 3.2 Dispatch Function Pointer Interface
All model forward pass operations interact with low-level kernels exclusively through an immutable dispatch table:

```c
typedef struct RudyBackendOps {
    const char* backend_name;
    void (*rmsnorm)(const float* in, const float* weight, float* out, int64_t dim, float eps);
    void (*rope_neox)(float* q, float* k, int64_t pos, int64_t head_dim, int32_t n_heads, int32_t n_kv_heads, float theta_base);
    void (*softmax)(float* scores, int64_t count);
    void (*i2_s_matvec)(const float* x, const uint8_t* w_packed, float w_scale, float* y, int64_t in_dim, int64_t out_dim);
    void (*gqa_attention)(const float* q, const float* k_cache, const float* v_cache, float* out,
                          int64_t pos, int64_t head_dim, int32_t n_heads, int32_t n_kv_heads);
    void (*ffn_relu2)(const float* gate, const float* up, float* out, int64_t intermediate_dim);
    void (*lm_head_f16)(const float* hidden, const uint16_t* embd_weights, float* logits, int64_t dim, int64_t vocab_size);
} RudyBackendOps;

extern const RudyBackendOps g_rudy_scalar_backend_ops;
extern const RudyBackendOps g_rudy_avx2_backend_ops;

const RudyBackendOps* rudy_get_active_backend(void);
```

### 3.3 Fail-Safe Initialization Logic
During runtime startup, `rudy_get_active_backend()` determines the active dispatch table:
1. If environment variable `RUDY_FORCE_SCALAR=1` or `RUDY_NO_AVX2=1` is set, select `g_rudy_scalar_backend_ops`.
2. Otherwise, call `rudy_cpu_probe_features()`. If `avx2_usable` is `true`, select `g_rudy_avx2_backend_ops`.
3. If `avx2_usable` is `false`, log a diagnostic note and select `g_rudy_scalar_backend_ops`.
4. **Hard Invariant**: If non-AVX2 hardware is detected, **not a single AVX2 instruction is reachable**.

---

## 4. Concrete R6 Vectorized Kernel Implementations

### 4.1 I2_S Ternary Matrix-Vector Kernel (`i2_s_matvec_avx2`)

The BitLinear matvec is the primary compute bottleneck, accounting for $>80\%$ of execution time in BitNet decode.

#### Mathematical Algorithm:
1. **Activation Quantization ($I8\_S$)**:
   - Compute $a_{max} = \max_j |x_j|$ using `_mm256_max_ps` and horizontal reduction.
   - Scale $s_{act} = 127.0f / a_{max}$.
   - Vectorize quantization: Load 8 floats, multiply by $s_{act}$, round with `_mm256_round_ps(..., _MM_FROUND_TO_NEAREST_INT)`, pack to 32-bit int with `_mm256_cvtps_epi32`, pack to 16-bit with `_mm_packs_epi32`, and pack to 8-bit signed int with `_mm_packs_epi16`.
   - Accumulate $a_{sum} = \sum q_j$ using horizontal integer addition.
2. **2-Bit Weight Unpack & Multiply-Accumulate**:
   - In GGUF `I2_S`, weights are stored in 32-element vectors (8 bytes).
   - Each byte holds 4 2-bit codes: $c_0, c_1, c_2, c_3$.
   - Using AVX2 `_mm256_shuffle_epi8` and bitmask operations, expand 8 bytes into 32 unsigned bytes in a `__m256i` register.
   - Now, compute the dot product between 32 unsigned 8-bit weight codes ($C \in \{0, 1, 2\}$) and 32 signed 8-bit activations ($Q \in [-128, 127]$):
     ```c
     // _mm256_maddubs_epi16 treats first arg as unsigned uint8, second arg as signed int8!
     // It multiplies adjacent pairs and adds them into 16-bit signed integers.
     __m256i dot16 = _mm256_maddubs_epi16(codes_u8, acts_i8);
     ```
   - Accumulate 16-bit products into 32-bit accumulators:
     ```c
     __m256i ones = _mm256_set1_epi16(1);
     __m256i dot32 = _mm256_madd_epi16(dot16, ones);
     raw_accum = _mm256_add_epi32(raw_accum, dot32);
     ```
3. **Subtraction of $a_{sum}$ & Rescaling**:
   - Reduce `raw_accum` horizontally across YMM lanes to scalar integer $R$.
   - Compute final dot product:
     $$\text{out}_i = (R - a_{sum}) \times \left( \frac{ws}{s_{act}} \right)$$
4. **4-Row Register Unrolling**:
   To saturate execution ports on Zen 3 / Zen 4 / Skylake architectures, unroll across 4 matrix rows simultaneously ($j, j+1, j+2, j+3$), reusing the same loaded activation register across all 4 rows.

### 4.2 Vectorized RMSNorm Kernel (`rmsnorm_avx2`)

Applied at 4 locations per layer (`attn_norm`, `attn_sub_norm`, `ffn_norm`, `ffn_sub_norm`) and final `output_norm`.

#### Algorithm:
1. **Sum of Squares Accumulation**:
   ```c
   __m256 vsum0 = _mm256_setzero_ps();
   __m256 vsum1 = _mm256_setzero_ps();
   for (int64_t i = 0; i + 16 <= dim; i += 16) {
       __m256 x0 = _mm256_loadu_ps(in + i);
       __m256 x1 = _mm256_loadu_ps(in + i + 8);
       vsum0 = _mm256_fmadd_ps(x0, x0, vsum0);
       vsum1 = _mm256_fmadd_ps(x1, x1, vsum1);
   }
   __m256 vsum = _mm256_add_ps(vsum0, vsum1);
   ```
2. **Horizontal Reduction & Scale Factor**:
   - Extract 128-bit halves, add, and perform `_mm_hadd_ps` to get $S = \sum x_j^2$.
   - Compute scale:
     $$inv\_rms = \frac{1.0f}{\sqrt{\frac{S}{dim} + \epsilon}}$$
   - Broadcast into register: `__m256 vinv = _mm256_set1_ps(inv_rms);`
3. **Vectorized Scaling & Weight Multiplication**:
   ```c
   for (int64_t i = 0; i + 8 <= dim; i += 8) {
       __m256 x = _mm256_loadu_ps(in + i);
       __m256 w = _mm256_loadu_ps(weight + i);
       __m256 res = _mm256_mul_ps(_mm256_mul_ps(x, vinv), w);
       _mm256_storeu_ps(out + i, res);
   }
   ```

### 4.3 Vectorized NeoX RoPE Kernel (`rope_neox_avx2`)

Rotary position embeddings are applied to Query (20 heads) and Key (5 heads). BitNet uses `LLAMA_ROPE_TYPE_NEOX` (split-half rotation), with head dimension $d_{head} = 128$.

#### Mathematical Formulation:
- Vector $v \in \mathbb{R}^{128}$ is split into first half $v_{lo} = v[0..63]$ and second half $v_{hi} = v[64..127]$.
- For each frequency index $j \in [0, 63]$:
  $$\alpha_j = \text{pos} \times 500000.0^{-2j / 128}$$
  $$v'_{lo}[j] = v_{lo}[j] \cos(\alpha_j) - v_{hi}[j] \sin(\alpha_j)$$
  $$v'_{hi}[j] = v_{lo}[j] \sin(\alpha_j) + v_{hi}[j] \cos(\alpha_j)$$

#### AVX2 Vectorization:
1. Pre-compute $\cos(\alpha)$ and $\sin(\alpha)$ tables for all 64 elements at position `pos`.
2. Process in 8-wide blocks:
   ```c
   for (int j = 0; j < 64; j += 8) {
       __m256 vlo = _mm256_loadu_ps(v + j);
       __m256 vhi = _mm256_loadu_ps(v + 64 + j);
       __m256 c   = _mm256_loadu_ps(cos_table + j);
       __m256 s   = _mm256_loadu_ps(sin_table + j);

       // vlo' = vlo * c - vhi * s
       __m256 vlo_prime = _mm256_fmsub_ps(vlo, c, _mm256_mul_ps(vhi, s));
       // vhi' = vlo * s + vhi * c
       __m256 vhi_prime = _mm256_fmadd_ps(vlo, s, _mm256_mul_ps(vhi, c));

       _mm256_storeu_ps(v + j, vlo_prime);
       _mm256_storeu_ps(v + 64 + j, vhi_prime);
   }
   ```
3. Exactly 8 AVX2 iterations rotate an entire 128-dimensional head with zero branching!

### 4.4 Vectorized Softmax Kernel (`softmax_avx2`)

Used during self-attention across context tokens $s \le pos$.

#### Algorithm:
1. **Find Maximum Score ($M$)**:
   - Initialize `__m256 vmax = _mm256_set1_ps(-1e30f);`
   - Iterate 8-wide: `vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(scores + i));`
   - Horizontal max reduction to scalar $M$.
2. **Compute Exponentials & Sum**:
   - Fast vector exponential approximation:
     $$\exp(x - M) \approx \text{clamp\_exp}(x - M)$$
   - Accumulate `vsum = _mm256_add_ps(vsum, vexp);`
   - Horizontal add to get $S = \sum \exp(x_j - M)$.
3. **Normalize**:
   - `__m256 vinv = _mm256_set1_ps(1.0f / S);`
   - Iterate 8-wide: `_mm256_storeu_ps(scores + i, _mm256_mul_ps(vexp, vinv));`

### 4.5 Vectorized Grouped-Query Attention Kernel (`gqa_attention_avx2`)

BitNet b1.58 has 20 Query heads and 5 Key/Value heads ($4:1$ GQA ratio).

#### Algorithm:
1. For each query head $h \in [0, 19]$, the corresponding KV head is $k = \lfloor h / 4 \rfloor$.
2. Scale factor is $\frac{1}{\sqrt{128}} \approx 0.0883883476f$.
3. **Score Vector Computation**:
   - For each context position $t \le pos$:
     - Load $Q_h$ (128 floats = 16 AVX2 vectors).
     - Load $K_{k, t}$ (128 floats = 16 AVX2 vectors).
     - Compute dot product via 16 `_mm256_fmadd_ps` operations, multiply by scale, and store in scratchpad `scores[t]`.
4. Apply `softmax_avx2(scores, pos + 1)`.
5. **Weighted Value Accumulation**:
   - Zero out accumulator `__m256 v_out[16]`.
   - For each context position $t \le pos$:
     - Broadcast weight: `__m256 w = _mm256_set1_ps(scores[t]);`
     - Accumulate 128 Value floats: `v_out[m] = _mm256_fmadd_ps(w, _mm256_loadu_ps(V + m*8), v_out[m]);`
   - Store 128 floats into `out_h`.

### 4.6 Vectorized FFN Gated $\text{ReLU}^2$ Activation (`ffn_relu2_avx2`)

BitNet b1.58 uses Gated Squared ReLU instead of SwiGLU:
$$\text{act}(g) = (\max(0, g))^2$$
$$H_{ffn} = \text{act}(G) \odot U$$
where $G, U \in \mathbb{R}^{6912}$.

#### AVX2 Vectorization:
```c
void ffn_relu2_avx2(const float* gate, const float* up, float* out, int64_t intermediate_dim) {
    __m256 vzero = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= intermediate_dim; i += 16) {
        __m256 g0 = _mm256_loadu_ps(gate + i);
        __m256 g1 = _mm256_loadu_ps(gate + i + 8);
        __m256 u0 = _mm256_loadu_ps(up + i);
        __m256 u1 = _mm256_loadu_ps(up + i + 8);

        // Clamp to 0: max(0, g)
        __m256 relu0 = _mm256_max_ps(g0, vzero);
        __m256 relu1 = _mm256_max_ps(g1, vzero);

        // Square: (relu)^2
        __m256 sqr0 = _mm256_mul_ps(relu0, relu0);
        __m256 sqr1 = _mm256_mul_ps(relu1, relu1);

        // Elementwise gate * up
        __m256 out0 = _mm256_mul_ps(sqr0, u0);
        __m256 out1 = _mm256_mul_ps(sqr1, u1);

        _mm256_storeu_ps(out + i, out0);
        _mm256_storeu_ps(out + i + 8, out1);
    }
    // Scalar tail fallback for any remainder
    for (; i < intermediate_dim; i++) {
        float g = gate[i] > 0.0f ? gate[i] : 0.0f;
        out[i] = (g * g) * up[i];
    }
}
```
Notice that $d_{ff} = 6912$ is an exact multiple of 16 ($6912 / 16 = 432$), so the loop executes cleanly with zero tail!

### 4.7 Vectorized Tied LM Head Kernel (`lm_head_f16_avx2`)

The BitNet LM head is tied to `token_embd.weight` (F16, shape $[2560, 128256]$). Computing logits requires matrix-vector multiplication between final hidden state $h_{last} \in \mathbb{R}^{2560}$ and all 128,256 vocabulary rows.

#### AVX2 + F16C Acceleration:
```c
void lm_head_f16_avx2(const float* hidden, const uint16_t* embd_weights, float* logits,
                      int64_t dim, int64_t vocab_size) {
    #pragma omp parallel for schedule(static)
    for (int64_t v = 0; v < vocab_size; v++) {
        const uint16_t* row_f16 = embd_weights + v * dim;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        for (int64_t d = 0; d + 16 <= dim; d += 16) {
            // Load 8 half-floats and convert to 8 single-precision floats via F16C
            __m128i h0 = _mm_loadu_si128((const __m128i*)(row_f16 + d));
            __m128i h1 = _mm_loadu_si128((const __m128i*)(row_f16 + d + 8));
            __m256 w0 = _mm256_cvtph_ps(h0);
            __m256 w1 = _mm256_cvtph_ps(h1);

            __m256 x0 = _mm256_loadu_ps(hidden + d);
            __m256 x1 = _mm256_loadu_ps(hidden + d + 8);

            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        }

        __m256 acc = _mm256_add_ps(acc0, acc1);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 sum = _mm_add_ps(lo, hi);
        sum = _mm_hadd_ps(sum, sum);
        sum = _mm_hadd_ps(sum, sum);
        logits[v] = _mm_cvtss_f32(sum);
    }
}
```

---

## 5. Alignment, Tail Handling & Memory Safety

### 5.1 Memory Alignment Contract
1. **Scratchpad Alignment**:
   All intermediate scratchpad buffers allocated during model runtime initialization (`rudy_bitnet_runtime_init`) must be aligned to **32-byte boundaries** using a portable alignment wrapper:
   ```c
   void* rudy_aligned_alloc(size_t alignment, size_t size) {
   #if defined(_MSC_VER)
       return _aligned_malloc(size, alignment);
   #elif defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L
       void* ptr = NULL;
       if (posix_memalign(&ptr, alignment, size) != 0) return NULL;
       return ptr;
   #else
       // Fallback manual offset alignment
   #endif
   }
   ```
2. **Defensive Load / Store Policy**:
   Because GGUF tensor views point directly to mmap memory offsets that may not be aligned to 64-byte cachelines:
   - Always use unaligned load intrinsics: `_mm256_loadu_ps` and `_mm256_loadu_si256`.
   - On modern AMD Zen (Zen 3/4) and Intel Core CPUs, unaligned loads executing on addresses that happen to be aligned suffer **zero cycle penalty**.
   - Use aligned store `_mm256_store_ps` strictly on runtime-owned scratchpad buffers where 32-byte alignment is mathematically guaranteed.

### 5.2 Dimension Modulo & Tail Handling Analysis
For Microsoft BitNet b1.58 2B4T, the tensor dimensions are structurally optimal for AVX2:

| Dimension Identifier | Value | Multiple of 8? (Floats) | Multiple of 32? (Int8 / Trits) | Tail Remainder | Handling Strategy |
|---|---:|:---:|:---:|---:|---|
| Hidden Dimension $d_{model}$ | 2560 | YES ($320 \times 8$) | YES ($80 \times 32$) | 0 | Pure unrolled vector loop; zero tail |
| Intermediate Dimension $d_{ff}$ | 6912 | YES ($864 \times 8$) | YES ($216 \times 32$) | 0 | Pure unrolled vector loop; zero tail |
| Head Dimension $d_{head}$ | 128 | YES ($16 \times 8$) | YES ($4 \times 32$) | 0 | Pure unrolled vector loop; zero tail |
| KV Projection Dimension $d_{kv}$ | 640 | YES ($80 \times 8$) | YES ($20 \times 32$) | 0 | Pure unrolled vector loop; zero tail |
| Vocabulary Size $V$ | 128256 | YES ($16032 \times 8$) | YES ($4008 \times 32$) | 0 | Pure unrolled vector loop; zero tail |
| Context Sequence Length $T$ | Variable | Dynamic | Dynamic | $T \pmod 8$ | Scalar C11 tail loop for $s \in [T - (T \pmod 8), T-1]$ |

**Key Architectural Finding**: Because all fixed layer dimensions ($2560, 6912, 128, 640, 128256$) are exact multiples of 32, the inner matvec, normalization, RoPE, and activation loops require **no complex masking instructions (e.g. `_mm256_maskload_ps`)** for feature dimensions! Remainder logic is restricted solely to the dynamic sequence length dimension in prompt prefill.

---

## 6. Numerical Tolerances & Precision Standards

Because the AVX2 BitLinear kernel evaluates activation quantization ($I8\_S$) and SIMD integer dot products, slight differences may occur compared to naive float scalar accumulation.

### 6.1 IEEE-754 Accumulation Standard
- All accumulators in AVX2 dot products, RMSNorm, and attention must maintain IEEE-754 32-bit single-precision floating point precision.
- Intermediate MAC operations in $I2\_S$ matvec accumulate in 32-bit integers before conversion to F32, guaranteeing zero integer overflow for $K \le 6912$ ($6912 \times 2 \times 127 = 1,755,648 \ll 2^{31}-1$).
- Compilation flags must preserve IEEE compliance (no unsafe fast-math flags like `/fp:fast` that permit reassociation across associative boundaries).

### 6.2 Certified Tolerance Limits (Aligned with Phase R4 Contract)

| Kernel / Operator | Maximum MAE | Minimum Cosine Similarity | Acceptance Threshold |
|---|:---:|:---:|---|
| **RMSNorm (`rmsnorm_avx2`)** | $10^{-5}$ | $0.999999$ | Numerical epsilon stability ($10^{-5}$) |
| **RoPE (`rope_neox_avx2`)** | $10^{-5}$ | $0.999999$ | Single-precision trig parity |
| **Softmax (`softmax_avx2`)** | $10^{-4}$ | $0.999990$ | Exponential stability with max-subtraction |
| **BitLinear Matvec (`i2_s_matvec_avx2`)** | $0.05$ | $0.999500$ | Quantization rounding in $I8\_S$ MAC |
| **GQA Attention (`gqa_attention_avx2`)** | $10^{-4}$ | $0.999950$ | Context accumulation parity |
| **FFN Squared ReLU (`ffn_relu2_avx2`)** | $10^{-6}$ | $1.000000$ | Exact bit-level parity |
| **LM Head Logits (`lm_head_f16_avx2`)** | $0.01$ | $0.999990$ | F16C conversion parity |
| **Full Layer 0 Output** | $0.08$ | $0.999000$ | Accumulated single-layer tolerance |
| **Final Vocabulary Top Logits** | $\Delta_{top1} < 0.10$ | Top-10 Exact Rank Match | **Greedy Token Parity: 100% Exact ID Match** |

---

## 7. Feature-Gating & Dual-Path Verification Protocol

To verify that the AVX2 optimization preserves 100% fidelity with the scalar oracle, a dedicated differential test suite must be integrated into `rudy_test`.

### 7.1 Runtime Backend Switching
The test harness must support runtime overriding of the active backend:
1. `rudy_set_backend_override(RUDY_BACKEND_SCALAR)`: Forces all operations through scalar C11 routines.
2. `rudy_set_backend_override(RUDY_BACKEND_AVX2)`: Directs operations through AVX2 routines (asserting `avx2_usable` is true).

### 7.2 Differential Unit Tests
Each operator is tested across randomized inputs:
```c
static void testDifferentialRMSNorm(void) {
    float in[2560], weight[2560], out_scalar[2560], out_avx2[2560];
    generate_random_floats(in, 2560, -2.0f, 2.0f);
    generate_random_floats(weight, 2560, 0.5f, 1.5f);

    g_rudy_scalar_backend_ops.rmsnorm(in, weight, out_scalar, 2560, 1e-5f);
    g_rudy_avx2_backend_ops.rmsnorm(in, weight, out_avx2, 2560, 1e-5f);

    float mae = compute_mae(out_scalar, out_avx2, 2560);
    float cs = compute_cosine_similarity(out_scalar, out_avx2, 2560);

    assert(mae <= 1e-5f && "RMSNorm MAE exceedance");
    assert(cs >= 0.999999f && "RMSNorm Cosine Similarity failure");
}
```

---

## 8. Reproducible Benchmark Methodology & Empirical Performance Targets

### 8.1 Fair Same-GGUF Benchmark Protocol
To ensure fair and uncompromised benchmarking:
1. **Identical Model**: Official `microsoft/bitnet-b1.58-2B-4T-gguf` (`models/ggml-model-i2_s.gguf`).
2. **Identical Hardware**: AMD Ryzen 7 6800H, 8 threads, high-performance power profile.
3. **Identical Inference Parameters**: Single active request, greedy sampling (temperature 0), context length 256, generation lengths 16, 32, and 128 tokens.
4. **No Synthetic Shortcuts**: All tokens must be generated through real autoregressive forward passes.
5. **Memory Instrumentation**: Measure peak working set size (`WorkingSetSize`) via Windows `GetProcessMemoryInfo` before and after generation.

### 8.2 Baseline Verified in Phase R0 Audit
- **External Oracle Decode Throughput**: **30.60 tok/s** (single active request, 8 threads).
- **External Oracle Prefill Throughput**: **246.58 tok/s** (`n_batch = 512`).
- **External Oracle Peak Process RSS**: **1,259.6 MiB**.

### 8.3 Performance Targets (Strictly Labeled as Targets, NOT Achievements)

```text
+-------------------------------------------------------------------------------+
|                       PHASE R6 PERFORMANCE GATES                              |
+-------------------------------------------------------------------------------+
| Metric                      | Baseline (R0) | Minimum Target  | Stretch Target|
+-----------------------------+---------------+-----------------+---------------+
| Decode Throughput (8 thrd)  | 30.60 tok/s   | >= 24.48 tok/s  | >= 30.60 tok/s|
|                             |               | (>= 80% Oracle) | (>= 100%)     |
+-----------------------------+---------------+-----------------+---------------+
| Peak Process RSS            | 1,259.6 MiB   | <= 1,385.5 MiB  | <= 1,259.6 MiB|
|                             |               | (<= 110% Oracle)| (<= 100%)     |
+-----------------------------+---------------+-----------------+---------------+
| Greedy Token Parity         | 5/5 Prompts   | 100% Exact Match| 100% Match    |
+-------------------------------------------------------------------------------+
```

> [!IMPORTANT]
> The figures $\ge 24.48 \text{ tok/s}$ ($\ge 80\%$) and $\le 1,385.5 \text{ MiB}$ ($\le 110\%$) are **hard engineering targets** to be measured during Phase R6 testing. They must **never** be cited or reported as achievements until verified by empirical execution runs on the release binary.

---

## 9. Dependency Sequencing & Strict Execution Gate

```mermaid
flowchart TD
    R0["Phase R0: Baseline & Freeze (COMPLETE)"] --> R1["Phase R1: Real Tensor Binding (COMPLETE)"]
    R1 --> R2["Phase R2: Native Tokenizer (COMPLETE)"]
    R2 --> R3["Phase R3: Scalar Reference Math (IN PROGRESS - R3 Sole Writer)"]
    R3 --> R4["Phase R4: BitNet Real Forward Pass (CONTRACT LOCKED)"]
    R4 --> R5["Phase R5: KV Cache & Generation Loop (PENDING)"]
    R5 --> R6["Phase R6: AVX2 Optimization (CONTRACT SPECIFIED HERE)"]
    R6 --> R7["Phase R7: Native Memory Scheduler Integration"]
    R7 --> R8["Phase R8: LFM3 Architecture Readiness"]

    style R0 fill:#d4edda,stroke:#28a745,color:#155724
    style R1 fill:#d4edda,stroke:#28a745,color:#155724
    style R2 fill:#d4edda,stroke:#28a745,color:#155724
    style R3 fill:#fff3cd,stroke:#ffc107,color:#856404
    style R4 fill:#e2e3e5,stroke:#6c757d,color:#383d41
    style R5 fill:#f8d7da,stroke:#dc3545,color:#721c24
    style R6 fill:#cce5ff,stroke:#004085,color:#004085
```

### Mandatory Execution Pause:
1. **Wait for Phase R3**: The scalar reference implementation of all operators must be implemented, tested, and certified first by the R3 agent.
2. **Wait for Phase R4 & R5**: A working single-layer, full forward pass, and multi-token generation loop running on the scalar backend must pass all 5 deterministic prompt tests before vectorized replacement begins.
3. **Zero Early Code Edits**: No AVX2 kernel code may be committed or merged ahead of R3 and R5 completion.

---

## 10. Summary & Sign-off

- **Document Status**: **COMPLETE, SPECIFIED & LOCKED**.
- **Scope**: Optimization contract for Phase R6 only.
- **Source Code Status**: Untouched. No source modifications, staging, or commits performed.
- **Action Required**: Await completion and certification of Phase R3 (Scalar Reference Math) and Phase R5 (Generation Loop).

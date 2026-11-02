# Rudy Lang R8-E4B — AVX2 GGUF Q4_K/Q6_K Kernel Optimization

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang, branch master
Gate: **PASS for scoped CPU kernel performance and numerical parity. Production/Instabox certification remains NO-GO.**

## Implemented

- Added an architecture-specific first-party kernel in `src/ai/native/cpu/lfm3_qk_avx2.c` and `include/rudy/ai/native/cpu/lfm3_qk_avx2.h`, compiled with MSVC `/arch:AVX2` **only for its own translation unit** on x86/x64. Other code and the original scalar Q4_K/Q6_K dequantizer continue to compile without AVX2 requirements.
- Windows OS/CPU AVX2 availability is checked using `IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)`; the result is cached atomically. `RUDY_LFM3_DISABLE_AVX2=1` before program start forces the scalar fallback. The fallback is also used on non-x86, non-Windows and unsupported hardware.
- `rudy_lfm3_qk_row_dot_checked` continues to validate tensor block sizes, packed-row length, finite quantization scales, and output bounds. For AVX2-capable CPUs, it dequantizes the exact same 256-F32 packed blocks and performs 8-lane loads with finite checks, FP32-to-FP64 conversion, and vectorized FP64 products/accumulation. It rejects malformed input without writing the output logit. Scalar path remains unchanged and selectable.
- Root build and standalone QK smoke CMake were updated to compile/link the isolated AVX2 object. Standalone tests now reject NaN/Inf activations, with output atomicity checks, in both AVX2 and forced-scalar paths.
- **No runtime dependency on llama.cpp/llama.dll** was introduced; the GGUF input is read-only.
- The previously attempted session worker-pool experiment was **reverted**: 4-worker real chat8 was slower (32.422 s pooled vs 30.813 s original). It was never committed. R8-E4A parallel matvec and bounded worker configuration remain unchanged.

## Host and numerical gates

- Windows, MSVC x64 Release build; host 8 physical / 16 logical cores. Real source file `G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf` has 1,099,627,808 bytes.
- `ctest --test-dir build/lfm3_qk_smoke -C Release --output-on-failure`: PASS using AVX2 and also with `RUDY_LFM3_DISABLE_AVX2=1`. Both execute five independent real packed GGUF Q4_K/Q6_K numerical vectors and negative tests, including non-finite input and truncated packed rows.
- Root `testNativeLFM3Suite`: PASS with real layer2 global attention + layer4 SWA attention NumPy oracles and four real GGUF FFN oracles; 7680 Q4_K matrix rows identical for 1/2/4/8 workers.
- Root `testNativeLFM3ForwardSuite`: PASS, all 24 layer-norms, final norm and candidate logits match separately generated NumPy+GGUF single-token reference. For AVX2: last-hidden L2 14.8841554, final L2 67.2643614, token0 logit 14.6232777, EOS logit 6.60397959; identical printed values to previous scalar path.
- Root `testNativeLFM3SamplingSuite`: PASS for all 128k tied-head GGUF vocabulary rows, independent NumPy top1 token ID 0/logit ~14.623276, including exact top-ID/score equality for 1/2/4/8 workers.
- Root `testNativeLFM3TokenizerSuite`: PASS for 18/18 LFM3 and 19/19 BitNet official tokenizer oracle vectors and GGUF malformed input fixtures.
- Root `testNativeLFM3GenerateSuite`: PASS for three-step cached generation.
- Root `testNativeLFM3ChatSuite` full real prompt `Hi`, 8 and 32 generated token cases: both exit code 0, with identical decoded output to earlier R8-E3/R8-E4A.

## Measured timings

All timings below are single-run host measurements, not controlled p50/p95 or validated Instabox results. Workstation background load and OS caches can vary. Separate QK benchmark used 250,000 operations per real GGUF fixture, same executable with AVX2 allowed or force-disabled.

| Sample | Forced scalar | AVX2 | Approx. speedup |
|---|---:|---:|---:|
| Real Q4_K block 0, 250k row-dots | 122 ms | 54 ms | 2.26x |
| Real Q4_K block 4, 250k row-dots | 126 ms | 55 ms | 2.29x |
| Real Q6_K FFN-down block, 250k row-dots | 207 ms | 106 ms | 1.95x |
| Real Q6_K tied LM-head block, 250k row-dots | 196 ms | 108 ms | 1.81x |
| Full chat "Hi", 8 new tokens, 4 workers | 31.719 s | 20.813 s | 1.52x |
| Full chat "Hi", 32 new tokens, 4 workers | Previous R8-E4A 86.594 s | 47.156 s | 1.84x, cross-run |

The Q4_K/Q6_K microbench checksum is identical for AVX2 and scalar: `-16304.415417835`. The 8-token AVX2 run sampled peak process RSS of ~1105.99 MiB and the 32-token run ~1106.05 MiB. These figures are observed Windows working sets and are not maximum private committed RAM or Instabox container budget figures.

Full token0 forward with AVX2: testNativeLFM3ForwardSuite 1.283 s on one warm run; a forced-scalar recheck passed in 1.849 s. These are different sampled runs; no stable throughput percentage asserted.

## What is NOT certified

- Full 231-suite regression, BitNet native full-model inference, and multi-token official LiquidAI PyTorch logit/token-ID parity are NOT yet independently certified.
- No AVX2 testing on physically non-AVX2 hardware (the OS feature gate and scalar override are verified on this CPU only). The separate AVX2 translation unit plus runtime feature check are expected to allow fallback, but old CPU certification still needed.
- Deployment on Instabox 4-vCPU / 8-GB, multi-tenant scheduling, cold-cache p50/p95, private committed memory and 100+ concurrent sessions are not validated.
- Optimize the Q4_K/Q6_K dequantization or portable SIMD only after independent end-to-end parity re-audit; do not replace numerical reference with a self-test.

## Scoped source files

`include/rudy/ai/native/cpu/lfm3_qk_avx2.h`,
`src/ai/native/cpu/lfm3_qk_avx2.c`,
`src/ai/native/cpu/lfm3_qk.c`,
`tests/test_suite_native_lfm3_qk.c`,
`CMakeLists.txt`,
`tools/ai/lfm3_qk_smoke/CMakeLists.txt`.

No new worktree. Existing unrelated Python 3.15.2 modifications are excluded from the scoped commit. No push.

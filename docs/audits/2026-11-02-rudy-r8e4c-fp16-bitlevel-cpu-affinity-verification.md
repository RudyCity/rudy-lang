# Rudy Lang R8-E4C — Exact FP16 Scale Decode and Four-Logical-CPU Proxy Audit

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang
Branch: master
Scope result: **PASS for first-party FP16 conversion optimization, independent packed GGUF numerical validation, and bounded CPU-affinity proxy benchmark.**
Production / actual Instabox deployment: **NO-GO pending host-specific certification.**

## Changes implemented

1. `src/ai/native/cpu/lfm3_qk.c` replaces the old repeated `ldexpf()`-based IEEE binary16 scale conversion with exact bit-based F16 to F32 conversion. The method explicitly normalizes subnormals and handles signed zero, all finite normal values, NaN and Inf while retaining existing GGUF finite-scale rejection logic. This path is used for Q4_K and Q6_K quantization scale decoding and retains the independently verified AVX2 and scalar row-dot implementations introduced in R8-E4B.
2. `tests/test_suite_native_lfm3_qk.c` adds a **full 65,536 binary16-pattern test**, passed through an actual Q6_K packed-block decoding operation and compared bit-for-bit to an independent copy of the previous `ldexpf` formula: 63,488 finite patterns exact, 2,048 NaN/Inf patterns rejected. The prior real GGUF Q4_K/Q6_K vectors, truncation, NaN/Inf activation and fail-closed tests still pass. This test is executed with AVX2 enabled and forced-disabled.
3. `tools/ai/lfm3_r8e4_perf_probe.py` gains `--affinity-logical-cpus {2,4,8}`; affinity is applied to the child process as early as the psutil API allows. The specific CPU IDs are recorded. If affinity cannot be applied, the benchmark is explicitly rejected rather than silently measuring the unrestricted process. This is an **imperfect local Windows proxy** for a VPS CPU restriction, not actual 4-vCPU performance or same CPU topology.

## Attempted optimizations rejected

- Reusable Windows worker pool, evaluated in the previous work: 8-token chat 32.422s pooled vs 30.813s legacy on the same host, so no source commit.
- New **fused AVX2 Q4_K 4-bit unpack + FP64 dot** without a 256-F32 intermediate buffer: numerically passed the real GGUF oracle, but did not improve the microbenchmark relative to existing R8-E4B AVX2 path under comparable contention. Its experimental code was explicitly reverted, so neither the specialized fused kernel nor its overhead is present in this commit.

## Verification evidence

- MSVC Release standalone QK test build and two ctest invocations (default and RUDY_LFM3_DISABLE_AVX2=1): EXIT 0, all real GGUF vectors and the exhaustive F16 test passed.
- MSVC Release root build completed; real GGUF LFM3 testNativeLFM3Suite, testNativeLFM3ForwardSuite and testNativeLFM3SamplingSuite each print **PASS** and maintain NumPy numerical parity. A combined remote command timed out *after* producing PASS logs (don't treat timed-out invocation as exit-0 proof). A second isolated testNativeLFM3ForwardSuite run returned exit 0, 1.35s; testNativeLFM3TokenizerSuite returned exit 0, 3.06s.
- Real full 24-layer model final numeric verification remains: token0 last-hidden L2 14.8841554, final-normalized L2 67.2643614, selected logit token0 14.6232777, EOS logit 6.60397959. These agree with the independent GGUF+NumPy one-token oracle.
- Real GGUF eight-token chat after optimized conversion returned exit 0 in 18.812s, peak sampled Windows RSS ~1106.03 MiB, on 8-physical/16-logical Windows host.
- 4 **logical CPU ID** affinity (0,1,2,3) and four inference workers: forward token0 1.813s (exit 0, observed RSS 852.7 MiB); chat prompt "Hi" generating 8 tokens 21.109s (exit 0, 1105.95 MiB peak RSS); same chat 32-token output 50.297s (exit 0, 1106.0 MiB peak RSS).
- The portable scalar Q6_K microbenchmark after FP16 conversion measured 168–172ms per 250,000 Q6_K dot samples vs previous, less-controlled baseline 196–223ms; AVX2 Q4_K measured 48–51ms vs prior ~96–103ms. Checksums remain identical to existing fixtures: -16304.415417835. The host experienced large variable system contention; single-shot comparisons are **exploratory, not certified speedup**.
- These are local Windows resident-set samples rather than private committed RAM, memory budget or Instabox measurement. The actual GGUF mapped file is 1,099,627,808 bytes. Full 231-suite codebase regression and native BitNet full-model forward were not rerun here.

## Open work

- Verify full multi-token official LiquidAI PyTorch model logits / token IDs and EOS stopping, especially 32-token cases.
- Controlled repeated p50/p95 throughput, cold vs warm caches, CPU-varying workloads, concurrent sessions and memory quotas on **actual Instabox 4 vCPU/8 GiB** are necessary before production approval.
- Q4_K/Q6_K higher SIMD kernel experiments require consistent A/B benchmarks; discard slower fused experiments as done here.
- No new worktree, branch switch, clean/reset/stash, push, or touching concurrent Python 3.15.2 changes.

## Reproduction

```
cmake --build build/lfm3_qk_smoke --config Release
ctest --test-dir build/lfm3_qk_smoke -C Release --output-on-failure
RUDY_LFM3_DISABLE_AVX2=1 ctest --test-dir build/lfm3_qk_smoke -C Release --output-on-failure
cmake --build build --config Release --target rudy_test
./build/Release/rudy_test.exe testNativeLFM3ForwardSuite
python tools/ai/lfm3_r8e4_perf_probe.py --suite testNativeLFM3ChatSuite --workers 4 --tokens 8 --affinity-logical-cpus 4
```

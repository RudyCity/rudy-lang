# Rudy Lang R8-E31 — Q6_K direct AVX2 packed-dot optimization checkpoint

Date: 2026-11-03  
Scope: native Rudy LFM3 CPU inference only  
Release status: **NO-GO / E31 PARTIAL**  
Optimization status: **experimental opt-in, not promoted to default**

## What changed

Wave 1 profiling isolated the dominant Windows Q6_K prefill cost to repeated quantized matvec work. An experimental path now computes a Q6_K 256-element packed block dot directly with AVX2 instead of first materializing a 256-float dequantization scratch block and then reloading it for the dot product.

The path is gated by:

`RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT=1`

Default behavior remains unchanged when the flag is absent or zero. AVX2 runtime capability checks and scalar/legacy fallback remain intact.

Primary implementation files:

- `src/ai/native/cpu/lfm3_qk.c`
- `src/ai/native/cpu/lfm3_qk_avx2.c`
- `include/rudy/ai/native/cpu/lfm3_qk_avx2.h`

E31 instrumentation/harness additions:

- `src/ai/native/lfm3_forward.c` — opt-in per-layer/token profiler
- `tests/test_suite_native_lfm3_official_trace.c` — same-model repeated session-reset trace mode
- `tools/ai/lfm3_r8e31_prefill_benchmark.py`
- `tools/ai/lfm3_r8e31_profile_breakdown.py`
- `tools/ai/test_lfm3_r8e31_prefill_benchmark.py`

## Frozen identities for current A/B smoke

- Model: original LiquidAI Q6_K GGUF
- Model SHA256: `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`
- Native executable SHA256: `c6d137889cab7ddcfa54b7f88f94c19de21aa42e0efce4bf3e23d3f5c082f63f`
- Prompt case: `en_stock`
- Prompt tokens: 19
- Generated tokens: 1
- Matvec workers: 4
- Experimental winpool: off
- Experimental stack scratch: off
- Only A/B variable: Q6 direct packed AVX2 dot flag

The repository is dirty because multiple pre-existing Rudy changes are present. The benchmark therefore records exact binary/model hashes and a working-tree fingerprint. No broad reset/stash was performed.

## Profiling before the direct-dot experiment

Evidence: `docs/audits/2026-11-03-rudy-r8e31-q6-layer-profile.json`

Single diagnostic run with detailed stdout instrumentation:

- generation prefill: 31,251.262 ms
- summed token layer time: 31,098.400 ms
- FFN time: 23,629.399 ms
- operator time: 7,466.976 ms
- cache snapshot sum: 2.442 ms
- embedding sum: 0.307 ms

FFN accounted for roughly 76% of measured layer time. This is hotspot attribution only; detailed profiling perturbs latency and is not a release benchmark.

## Kernel numeric evidence

Standalone Q4_K/Q6_K real-model fixtures pass with the direct primitive compiled. With `RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT=1`, the same oracle also passes through the actual gated row-dot path, including:

- real Q6_K dequant/dot reference fixtures
- exact F32 publication equivalence for the direct packed primitive
- NaN/Inf fail-closed behavior with no partial output publication
- exhaustive 65,536 binary16 decoder patterns

A local microbenchmark over real Q6_K blocks showed the targeted Q6 rows dropping from approximately 75–88 ms to 27–29 ms per 250,000 invocations. This microbenchmark is directional evidence only, not the promotion gate.

## Full-model same-binary A/B smoke

Baseline evidence: `docs/audits/2026-11-03-rudy-r8e31-q6-direct-ab-baseline-smoke.json`  
Candidate evidence: `docs/audits/2026-11-03-rudy-r8e31-q6-direct-ab-candidate-smoke.json`

Each side used one discarded warmup and two measured same-process repetitions.

| Metric | Baseline | Direct Q6 candidate | Change |
|---|---:|---:|---:|
| Prefill median | 19,268.134 ms | 6,698.639 ms | **-65.23%** |
| Prefill p95 (2-sample smoke only) | 19,586.228 ms | 6,704.570 ms | **-65.77%** |
| Peak process RSS | 1,418.984 MiB | 1,419.039 MiB | +0.004% |
| Generated token ID | 49 | 49 | identical |
| Greedy best logit | 23.5052853 | 23.5052853 | identical |

Two samples are insufficient for E31's p95/promotion gate. These results are intentionally labeled smoke evidence.

## Full-model numeric diagnosis

Evidence:

- `docs/audits/2026-11-03-rudy-r8e31-q6-direct-diagnose-baseline.json`
- `docs/audits/2026-11-03-rudy-r8e31-q6-direct-diagnose-candidate.json`

Baseline vs direct candidate comparison on the same Q6 model and prompt:

- generated token IDs: identical
- greedy logits: identical
- three first-step probe logits: identical
- all 24 last-prompt layer L2 values: identical
- maximum reported layer-norm delta: **0.0**

This does not replace full-vector or sanitizer certification, but it rules out the obvious full-model numeric divergence for the measured case.

## Profiling after the direct-dot experiment

Evidence: `docs/audits/2026-11-03-rudy-r8e31-q6-direct-layer-profile.json`

Single detailed diagnostic run:

- generation prefill: 8,361.358 ms
- summed layer time: 8,133.487 ms
- FFN time: 5,871.598 ms
- operator time: 2,260.208 ms

Relative to the earlier detailed profile:

- FFN measured time decreased about **75.15%**
- operator measured time decreased about **69.73%**

FFN remains the largest aggregate compute component, but the former dequantize-to-scratch Q6 row-dot path is no longer dominating at its previous cost.

## Regression evidence already run

- E31 benchmark Python unit tests: 3/3 PASS.
- `testNativeLFM3ForwardSuite`: PASS on the profiler-enabled source build with profiling disabled by default.
- `testNativeLFM3GenerateSuite`: PASS.
- Standalone Q4_K/Q6_K real-vector oracle: PASS with direct primitive, and PASS again with the experimental gate enabled.

A full 232-suite release run, sanitizer run, Linux parity run, and controlled >=30 repetition A/B are still required before promotion.

## Current gate decision

**KEEP EXPERIMENTAL. DO NOT PROMOTE YET.**

The observed speedup is far above the E31 >=15% target and RSS is effectively unchanged in the smoke run. Numeric evidence is strong for the tested path. However, E31 is not complete until controlled repeated latency evidence (>=30 measured samples for required worker configurations), broader regression/sanitizer evidence, and source/binary identity checks are complete.

A 30-repetition worker=4 candidate run was launched, but the MCP gateway returned before the parent benchmark produced its final JSON. That run must only be counted if its final artifact is successfully written and validated; absence of the artifact is treated as no evidence.

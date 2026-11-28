# Rudy Lang R8-E31 — Local Gap Closure & Native Inference Certification

**Date:** 2026-11-03 (Asia/Jakarta)  
**Workspace:** `<REPO>`  
**Scope:** Rudy native LFM3 inference only. No Ollama, llama.cpp, vLLM, or Transformers runtime replacement.  
**Disposition:** **E31 LOCAL CERT PASS / DEFAULT PROMOTION PENDING / PRODUCTION NO-GO**

## 1. Decision

The local correctness, controlled Windows performance, source-build regression, sanitizer, and focused Linux gaps for R8-E31 are closed.

The experimental Q6_K direct packed AVX2 dot remains **opt-in** through:

`RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT=1`

It is **not promoted to the global default yet**. Windows controlled evidence exceeds the >=15% E31 performance target by a large margin, but fresh Linux/WSL ABBA evidence shows only a modest improvement and the target Instabox 4-vCPU/8-GiB host is still not certified. This is an E31-F KEEP-EXPERIMENTAL decision, not a numeric-correctness failure.

## 2. Frozen identities

- Official LiquidAI Q6_K GGUF SHA-256: `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`
- Controlled Windows benchmark executable SHA-256: `c6d137889cab7ddcfa54b7f88f94c19de21aa42e0efce4bf3e23d3f5c082f63f`
- Fresh Windows current-source build: `build/r8e31_cert/Release/rudy_test.exe`
- Fresh Windows binary SHA-256: `64de0c96b3a9e5b9c7a2faf65dc9cfce9e5daa36321c04848ec0a9d4e203d522`
- Fresh Linux current-source build: `/tmp/rudy-r8e31-linux-cert/rudy_test`
- Fresh Linux binary SHA-256: `1f888bd0e01f0b0988b8da2bec901486a928ebf34d605744a65843bcb552cfbc`

The repository remained dirty because unrelated Rudy work was already present and concurrent commits advanced HEAD during testing. No reset, stash, broad clean, or new Git worktree was used. Binary hashes are therefore the authoritative executable identities for these measurements.

## 3. Controlled warm-model prefill evidence

| Workers | Baseline median | Candidate median | Median gain | Baseline p95 | Candidate p95 | p95 gain | Candidate peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | not required for current 4-worker promotion target | 19,708.976 ms | n/a | n/a | 20,354.997 ms | n/a | 1,418.941 MiB |
| 2 | 35,422.439 ms | 11,513.466 ms | **67.50% faster** | 36,844.582 ms | 12,124.674 ms | **67.09% faster** | 1,418.941 MiB |
| 4 | 18,515.385 ms | 6,694.085 ms | **63.85% faster** | 21,633.398 ms | 6,781.862 ms | **68.65% faster** | 1,419.152 MiB |

All candidate worker configurations have 30 measured warm-model repetitions. Worker 2 and worker 4 have 30-sample baseline comparisons. Worker 1 has 30 candidate samples; a symmetric worker-1 baseline is only required if worker 1 becomes a release performance target.

Primary evidence:

- `docs/audits/2026-11-03-rudy-r8e31-q6-direct-worker1-30run-merged.json`
- `docs/audits/2026-11-03-rudy-r8e31-q6-baseline-worker2-30run-merged.json`
- `docs/audits/2026-11-03-rudy-r8e31-q6-direct-worker2-30run.json`
- `docs/audits/2026-11-03-rudy-r8e31-q6-baseline-worker4-30run-merged.json`
- `docs/audits/2026-11-03-rudy-r8e31-q6-direct-worker4-30run-merged.json`

Generated token ID remained `49` for the frozen `en_stock` one-token benchmark.

## 4. Fresh-source Windows regression

A fresh build directory in the same workspace was configured with Visual Studio 17 2022 / MSVC 19.44 and built successfully.

The exact fresh binary `64de0c96...` completed:

- suites 1–222: **222/222 PASS**
- suite 223 `testNativeInferenceSuite`: **PASS**
- suites 224–232: **9/9 PASS**
- strict combined certificate: **232/232 PASS**, missing=0

Certificate:

`docs/audits/2026-11-03-rudy-r8e31-cert-full-232.json`

This closes the local full-regression gap for the current source snapshot. It is not an E38 clean-commit release certificate because the source tree contains unrelated dirty work.

## 5. Sanitizer and Linux source-build evidence

Current Q4_K/Q6_K kernel source was compiled under WSL GCC with:

`-fsanitize=address,undefined -fno-omit-frame-pointer`

with leak checking and halt-on-error enabled. Result: **PASS**, including five real-model fixtures, late-block NaN/Inf fail-atomic behavior, and all 65,536 binary16 patterns.

A separate fresh Linux current-source build `1f888bd0...` completed the registered native LFM3 range 224–232: **9/9 PASS** against the real Q4_K_M fixture.

Evidence:

`docs/audits/2026-11-03-rudy-r8e31-linux-cert-suites-224-232.json`

## 6. Fresh-source Q6 direct-path parity

Fresh Windows source binary, same official Q6_K model:

- baseline smoke median prefill: 19,268.969 ms
- direct-Q6 smoke median prefill: 6,872.533 ms
- trace JSON baseline vs candidate: **exactly equal**
- trace SHA-256: `6f44b4f5abd906981f034789656a09d1b3516955d1fb40304f6de98015794211`

Fresh Windows 8-token same-binary ABBA:

- status: **PASS_ABBA_EXACT_NATIVE_TRACE**
- generated IDs: `[35808, 9, 1712, 510, 358, 1300, 509, 3507]`
- every ABBA trace SHA identical
- direct path produced large local Windows latency improvement in this exploratory n=2-per-side run

Evidence:

`docs/audits/2026-11-03-rudy-r8e31-fresh-q6-direct-abba-8token.json`

Fresh Linux/WSL 8-token same-binary ABBA also produced **exact native trace equality** and the same generated IDs, but the measured performance uplift was modest:

- median baseline prefill from the two ABBA baseline runs: about 22.883 s
- median direct prefill from the two direct runs: about 21.310 s
- approximate prefill improvement: **6.9%**
- harness sampling ratio: **1.051x**

Evidence:

`docs/audits/2026-11-03-rudy-r8e31-linux-fresh-q6-direct-abba-8token.json`

This Linux result is on shared WSL, not the target Instabox host, and is intentionally not treated as an E31 >=15% target-host promotion proof.

## 7. Invalid cross-fixture run explicitly excluded

A diagnostic run forced the official Q6_K model into all tail suites while enabling direct Q6:

`docs/audits/2026-11-03-rudy-r8e31-cert-q6direct-suites-224-232.json`

Four suites failed because those tests intentionally contain Q4_K_M-specific model census, layer norms, or generated-token oracles. Examples:

- architecture suite expects Q4_K tensor count 136;
- ShortConv expects the Q4_K_M norm 0.1779650;
- Forward checks Q4_K_M hard-coded layer L2 values;
- Generate expects the Q4-specific first token.

These failures are **fixture mismatch, not counted as a Q6 runtime regression**. The Q4 assertions were not weakened. Q6 correctness is certified through SHA-pinned same-binary baseline/direct exact-trace comparisons instead.

## 8. Remaining gates

Local E31 evidence is now sufficient to keep the optimization as a valid candidate, but production remains **NO-GO** until at least:

1. E34 obtains trustworthy target-host access and >=30 target-host measurements with real 4-vCPU/8-GiB cgroup telemetry.
2. E32 request deadline/admission replay reaches its own 12/12 gate on the intended target budget.
3. E33 completes the outstanding Q6/Q8 vs official BF16 diagnosis and broader answer-quality gates.
4. E38 performs clean committed-source reproducible release certification and provenance checks.

**Final E31 local disposition:** performance/correctness candidate **PASS**, global default promotion **DEFER**, experimental flag **KEEP**, production release **NO-GO**.

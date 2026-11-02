# Rudy Lang E24 — BitNet R5 I2_S Full-Block F32 Matvec Optimization & Verification

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`; branch `master`. Current HEAD observed: `898c662`.
Scope: First-party Rudy C runtime/compiler, **not** Smart Seller, SaaS, gateway, or deployment. No new worktree, reset, stash, commit, or push.

## Root-cause investigation

The incomplete E23 `testNativeInferenceSuite` (#223) spends extensive CPU time executing genuine BitNet b1.58 2B-4T F32 30-layer passes, followed by many independent R5 streaming, abort, bounded-text and failure test cases. It is not merely a deadlock in a test runner. Test instrumentation already present in `tests/test_suite_native_inference.c` and `tests/test_native_bitnet_generation.c` makes stages observable without removing any assertions.

The native F32 path calls `rudy_native_scalar_matvec_i2_s_scale()`, which repeatedly invokes `rudy_native_scalar_row_dot_i2_s()`. For the common BitNet tensor dimensions of 2560 and 6912, both are multiples of 128. The reference row kernel was doing repeated per-group end-of-row bound tests that are unnecessary for these complete 128-element groups.

## E24 implementation

Modified **only** `src/ai/native/cpu/scalar.c` for production code:
- Add `rudy_native_row_dot_i2_s_fullblocks()`: complete-group I2_S F32 row accumulation using exactly the four original per-byte weighted double additions in the same order. No additional heap allocation or shared state.
- In the existing checked matvec, choose this routine only for `k_cols % 128 == 0` **and** `RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1`. Otherwise keep the legacy/reference scalar path.
- Unchanged public ABI, original default, malformed shape behavior, weight scale validation, token and KV semantics.

Added `tools/ai/bitnet_i2s_fullblock_smoke.c` to test both algorithms; local CMake test harness placed only under ignored `build/bitnet_fullblock_probe/`. The isolated smoke deliberately links `scalar.c` without the model binder and provides a *test-only unused linker stub* for `rudy_native_compute_logit`; it is not part of Rudy's executable or library.

MSVC Release may define `NDEBUG` and remove `assert(expr)` side effects in standalone programs; the test harness explicitly undefines NDEBUG before including `assert.h` so tests actually execute. The first unreliable harness attempt was corrected before any performance claims.

## Verified synthetic I2_S matvec parity & A/B

Release standalone harness built successfully; final program exit **0**, all five geometry variants passed byte-for-byte exact parity, including the non-128-divisible fallback. Alternating ABBA order, QueryPerformanceCounter wall-clock averages over 12 measured operations per variant:

| Rows × Cols | Legacy ms | Opt-in ms | Observed ratio |
|---|---:|---:|---:|
| 2560 × 2560 | 4.7452 | 4.6325 | ~1.024× |
| 6912 × 2560 | 14.2667 | 13.2583 | ~1.076× |
| 2560 × 6912 | 13.7755 | 13.2137 | ~1.043× |
| 17 × 257 | 0.0057 | 0.0057 | parity, fallback |
| 17 × 128 | 0.0034 | 0.0033 | parity |

Source weights in this standalone benchmark are **deterministically constructed I2_S packed tensors**, not a claim of real GGUF whole-model throughput. Shared Windows development host is not isolated; no p95, CI independent sanitizer, POSIX performance, or official Python reference quality certification from this microbenchmark.

## Fresh actual Rudy executable

`cmake --build build/lfm3_f0_profile --config Release --target rudy_test --parallel 4`: PASS, exit 0 after recompile of `scalar.c`. `git diff --check` on touched source and smoke test exited 0.

With `RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1`:
- Suites **1–222**: 222/222 PASS, exit 0, 43.719 s; `docs/audits/2026-11-02-rudy-e24-fastblock-suites-1-222.json`.
- Suites **224–232**: 9/9 PASS, exit 0, 194.265 s; `docs/audits/2026-11-02-rudy-e24-fastblock-suites-224-232.json`.
- Suite **223**: timed out after 160.109 s, `docs/audits/2026-11-02-rudy-e24-fastblock-suite-223.json`, `INCOMPLETE_OR_FAILED`. Last observed `[R8-E23] NativeInference stage=30-layer-forward-start cpu_seconds=43.120`; previous scalar and BitLinear parity, model admission, and first real-layer forward tests passed. No assertion failure is shown. **It is not a PASS.**

Therefore **231 out of 232 registered suites have PASS evidence with the freshly rebuilt executable; one suite timed out**, and there is no single complete clean-tree 232-suite CI certification. Run-to-run host load appears materially variable. Do not claim that 231/232 constitutes production certification.

## Follow-up priorities

1. Instrument 30-layer BitNet F32 token evaluation at phase level (attention projections, FFN gate/up/down, model head) on a controlled host. The heavy path needs profiling on the target CPU before trying SIMD/AVX2, batching or independent worker scheduling.
2. Split the *verification workflow* for #223 into independently bounded real-model subchecks without hiding/skipping assertions, so every remaining P0/P1 security test gets complete evidence and a timeout cannot mask other failures.
3. Test optimized F32 I2_S across real GGUF 30-layer outputs and end-to-end greedy generation against the legacy run on the same pinned CPU; require identical tokens, logits and rollback semantics.
4. Repeat standalone sanitizer/Windows address-sanitizer + POSIX portability, adversarial dimensions, NaN/Inf, and high-concurrency stress.
5. Retain **default OFF**. No deployment promotion, commit, or push performed.

Status: targeted numerical parity PASS, bounded throughput improvement observed in local synthetic probe, real end-to-end performance NOT CERTIFIED, #223 still inconclusive.

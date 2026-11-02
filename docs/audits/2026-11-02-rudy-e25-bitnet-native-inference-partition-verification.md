# Rudy Lang E25 — BitNet Native Inference #223 Partitioned Verification and Layer Profiling Audit

Date: 2026-11-02 (Asia/Jakarta)
Project: `G:\project\rudy-lang` · branch `master` · HEAD observed `898c662`
Scope: first-party Rudy native CPU inference, compiler/runtime test infrastructure only.
**No additional worktree; no branch reset, git commit or git push.**

## Problem

The 232-suite test runner's `testNativeInferenceSuite` (#223) runs every genuine BitNet 2B4T model admission, tokenizer, scalar kernel, full 30-layer F32/I8 forward, and R5 generation, quota, streaming, negative, abort and cache rollback check in **one process**.

Earlier E23 native suite #223 timed out after **480.25 s** (not a failed assertion), and E24 after **160.109 s**. The serial real-model inference work causes test timeouts to obscure complete evidence. A generic suite footer printed after a **partial diagnostic run must never count as full #223 PASS**.

## Code changes

1. `tests/test_suite_native_inference.c`: optional `RUDY_NATIVE_INFERENCE_PART=core|forward|generation`; default no-option path still calls the full suite in its original order. Forward can additionally opt into `RUDY_NATIVE_FORWARD_PART=single|hamlet|indonesian` with independent KV/model setup and retained source-backed oracles. Bad/unmatched nested selectors fail closed instead of silently claiming a complete suite.
2. `tests/test_native_bitnet_generation.c`: optional `RUDY_BITNET_R5_PART=greedy|text|failures`. Heavy failure cases can opt into `RUDY_BITNET_R5_FAILURE_PART=tiny|detok|abort`. All tests remain in the default path; selected partitions explicitly clean up model, tokenizer, memory and cache. No real-model assertion, rollback, quota check, or actual GGUF calculation is substituted with a fake stub.
3. `src/ai/native/bitnet.c`: opt-in phase-level measurements using `RUDY_BITNET_PROFILE_LAYER=<layer index>` (select one of 30 layers to avoid log explosion). It reports per-layer QKV/attention, attention output, FFN up/gate, FFN down/residual, and total elapsed time. No diagnostic timing or logging executes with the environment variable absent.
4. `tools/ai/rudy_e25_bitnet_partition_runner.py`: portable bounded sequential subprocess runner. Requires the actual nonempty `models/ggml-model-i2_s.gguf`, validates each partition's unique completion marker **and** real test footer, rejects `[SKIP]`, records elapsed seconds and per-subtest log, and stores structured JSON. Explicit `is_unpartitioned_suite_223_pass: false`. `FULL_PARTITION_MANIFEST_PASS` (when all nine parts pass) means only a complete *diagnostic partition manifest*, never one uninterrupted #223 PASS.

Optional previous E24 BitNet I2_S F32 fullblock kernel remains opt-in with `RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1`; its production default remains unchanged.

## Actual full-model E25 diagnostic results

All nine partitions executed with real BitNet GGUF under MSVC Release, `RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1`. Each printed the appropriate unique PASS marker, the Rudy one-suite success footer, and exit code **0**.

| Partition | Verification | Time, seconds | Status |
|---|---|---:|---|
| core | GGUF admission, tokenizer/oracles, scalar, KV, concurrency, BitLinear, single layer | ~47.44 | PASS |
| forward_single | 30-layer F32 single-token real model | 19.532 | PASS |
| forward_hamlet | 12 prompt-token 30-layer prefill, decode at 12 & 13, exact top-token oracle | 49.690 | PASS |
| forward_indonesian | 13 prompt-token F32 and I8_S 30-layer prefill, official top tokens; cosine 0.999762 | 70.776 | PASS |
| r5_greedy | real GGUF greedy tokens `1,41041,1169`, EOS, KV reuse/append, streaming | 135.236 | PASS |
| r5_text | high-level bounded `"Hamlet` output, memory quota, input and max token guards | 46.545 | PASS |
| r5_tiny | tiny and exact-capacity output buffers, fail-closed truncation | 164.781 | PASS |
| r5_detok | malformed detokenizer stream and transactional cache rollback | 74.721 | PASS |
| r5_abort | callback cancellation, prefix-preserving multi-turn append rollback and overflow guard | 154.090 | PASS |

**These are independently executed diagnostic partitions, not the result of one uninterrupted #223 suite execution.** The aggregated wall duration is about **12.7 minutes** over nine runs, including repeated model setup; a flat 180–480s deadline for all cases is insufficient on this host. No assertion failure was observed in the completed partitions.

## Profile of real BitNet layer 0 (explicitly opt-in)

Layer 0 F32 real GGUF for one token in a `core` diagnostic case:

| Phase | Measured wall ms |
|---|---:|
| QKV + attention | 11.686 |
| Attention output & norms | 7.823 |
| FFN gate and up | 42.659 |
| FFN down and residual | 24.517 |
| Total | 86.685 |

FFN gate/up consumed about 49% of that sample; other layer-0 observations ranged from ~80 to ~166 ms as the host load changed. The timing is diagnostic only and does not establish end-to-end latency distributions or production p95. **Optimize and benchmark FFN gate/up before attempting high-risk global scheduler changes.**

## Runner smoke validation

`python -m py_compile tools/ai/rudy_e25_bitnet_partition_runner.py`: PASS.

`python tools/ai/rudy_e25_bitnet_partition_runner.py --exe build/lfm3_f0_profile/Release/rudy_test.exe --root . --output docs/audits/2026-11-02-rudy-e25-partition-runner-smoke.json --only forward_single --max-seconds 100 --experimental-fullblock`: PASS, rc=0, 4.469 seconds, marker found, test footer found, fixture skip not found. The single-part manifest correctly reports `PARTIAL_PARTITIONS_PASS`, not `FULL_PARTITION_MANIFEST_PASS`.

To independently re-run all nine later using the explicit harness (may require >12 minutes on a shared Windows host):
```powershell
python tools/ai/rudy_e25_bitnet_partition_runner.py --exe build/lfm3_f0_profile/Release/rudy_test.exe --root . --output docs/audits/rudy-e25-complete-partition-manifest.json --max-seconds 300 --experimental-fullblock
```

## Regression outside the heavy #223 suite, after rebuilding E25

- `docs/audits/2026-11-02-rudy-e25-suites-1-222.json`: **222/222 PASS**, 41.922s.
- `docs/audits/2026-11-02-rudy-e25-suites-224-232.json`: **9/9 PASS**, 122.625s, covering LFM3 real-model paths, streaming, cancellation, long-context experiments and version sync.
- Total **231/231 tested non-#223 suites PASS**, plus nine independently completed #223 diagnostic partitions.
- **Do not report “232/232 suites PASS”**: one uninterrupted run of suite #223 was not completed. This is also still a dirty working-tree build, not isolated clean-commit CI.

## Remaining gates

1. Real-model end-to-end whole suite #223 PASS in an adequate explicit CI/test time budget, OR preserve nine bounded, enumerated partitions as formal independent CI jobs with strict manifest validation and no false full-suite claim.
2. CPU affinity/controlled load, machine-independent p50/p95 layer and full-token benchmark, experimental fullblock A/B, memory RSS and sustained concurrency/fault injection on production-equivalent 4-vCPU / 8-GiB or chosen deployment.
3. Add dedicated corruption/bad-input tests for env selectors; ensure no environmental test selector is set in ordinary CI by accident.
4. Independent Windows sanitizer and POSIX GCC/Clang compilation/parity for E25 instrumentation and optimized matvec.
5. Keep experimental BitNet F32 fullblock and LFM3 matvec stack/threadpool paths **OFF by default** until measured benefit, resource fairness and fault safety are validated.

Conclusion: **E25 partitioned verification succeeds, profiling identifies FFN projection as priority, production promotion and 232-suite unpartitioned certification remain NO-GO.**

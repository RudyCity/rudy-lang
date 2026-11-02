# Rudy Lang E26 — Windows 2/4-Worker BitNet I2_S F32 Native Inference Optimization

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`, branch `master`, HEAD observed `898c662`
Scope: first-party Rudy native inference only. **No worktree created, no reset, no commit, no push.**

## Result

**E26 correctness: PASS for Windows MSVC Release, real BitNet b1.58 2B4T GGUF, all 232 registered Rudy suites across three bounded processes.**

**E26 measured speed: 2.74x mean faster with 4 workers than serial, on actual 12-token Hamlet prefill + two-token decode test on the shared Windows workstation.** This is a real model outcome for that isolated test, NOT a production/general 2.74x tokens-per-second SLA.

**Release gate: NOT CERTIFIED for production deployment.** The working tree is dirty, E26's parallel path is opt-in, CPU quota fairness and POSIX performance not verified, and 232 suites were executed in three separate runs, not one continuous unpartitioned 232-suite process. In particular, #223 itself DID complete unpartitioned with exit 0.

## Implementation

`src/ai/native/cpu/scalar.c`:
- New Windows-only native threadpool parallel projection using `CreateThreadpoolWork` and `WaitForThreadpoolWorkCallbacks`. This is pure Rudy first-party C, no llama.cpp, Ollama, ggml DLL or external runtime.
- Opt-in via `RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32=2` or `4`; unrecognized values, non-Windows builds, odd-size kernels, and matrices under 1024 rows keep the serial fallback.
- Task partitioning by disjoint output row ranges, caller runs task 0, Windows system worker callbacks execute tasks 1..workers-1. Compatible with legacy scalar and earlier E24 exact fullblock rowdot.
- **Failure atomicity:** allocate per-call staged output, create all callback work objects *before* submitting any, clean up on creation failure without publishing results, wait/join every submitted task before scratch is released, validate all task completion and copy staged output into public output only after all succeed. Concurrent sessions have independent task structs and scratch buffers; no global mutable state or external pooled scratch pointers.
- Default remains original synchronous serial implementation. Experimental fullblock may separately be opted in via `RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1`.

`tools/ai/bitnet_i2s_fullblock_smoke.c`:
- Extended original I2_S deterministic weight parity benchmark with Windows 2/4 worker exact `memcmp`, bias parity, invalid-scale unchanged-output sentinels, and 3 independent simultaneous callers × 5 projections.
- Added alternating serial/2/4/4/2/serial timings. All 5 geometry tests passed. Unsupported / non-128-divisible sizes retain scalar semantics.
- Synthetic fixture only in microbench; actual GGUF is covered separately by real-model tests.

`tools/ai/rudy_e25_bitnet_partition_runner.py`: added `--experimental-parallel-workers 0|2|4`; strips inherited worker env to prevent accidental tainted tests. Preserves all nine independent real-GGUF partition validations and explicit incomplete-suite disclaimers.

New verifiers:
- `tools/ai/rudy_e26_verify_bitnet_partition_manifests.py`: validates all 9 real-GGUF partitions across shard JSON + actual log hashes, same model, same binary, same Git HEAD, same env flags, all exit code 0, no `[SKIP]`, no timeouts; `is_unpartitioned_suite_223_pass=false` for the diagnostic manifest.
- `tools/ai/rudy_e26_verify_full_suite_shards.py`: verifies disjoint contiguous suite ranges 1–222, 223, 224–232, exact count 232, expected successes, and log SHA256 hashes; sets `is_monolithic_232_suite_execution=false` and `is_clean_tree_ci_certification=false`.

## Real GGUF BitNet validation — nine independent diagnostic partitions

E26 with four Windows workers + fullblock optimization enabled; *every partition returned rc=0, unique success marker, final suite pass, and no fixture skip*:

| Partition | Seconds | Status |
|---|---:|---|
| core | 24.359 | PASS |
| forward_single (30 layers) | 2.156 | PASS |
| forward_hamlet (prefill & two decodes, official oracle) | 16.938 | PASS |
| forward_indonesian (F32 vs I8_S logit oracle) | 41.829 | PASS |
| r5_greedy (EOS, streaming and KV append) | 46.844 | PASS |
| r5_text (quota and input guards) | 16.484 | PASS |
| r5_tiny (exact buffer/truncation) | 60.687 | PASS |
| r5_detok (detokenizer failure + KV rollback) | 26.579 | PASS |
| r5_abort (callback abort, multiturm rollback, overflow) | 54.187 | PASS |
| **Total measured wall time across nine independent runs** | **290.063** | **9/9 PASS** |

Source evidence: `docs/audits/2026-11-02-rudy-e26-pool4-nine-partition-evidence.json`, including log SHA256. This is NOT a single 223-suite run by itself. Prior E25 same nine partitions without parallel option summed approximately 762.8s on this shared host, but direct cross-iteration comparisons are not controlled experiments.

## Actual model Hamlet A/B: repeated reverse-order validation

Both runs used real loaded GGUF, matching output oracle, same MSVC Release binary, and `RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1`. The only independently varied runtime flag was `RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32`.

| Worker count | Serial / 0 | 2 workers | 4 workers |
|---|---:|---:|---:|
| Forward sequence 0→2→4 (seconds) | 45.953 | 26.266 | 16.704 |
| Reverse sequence 4→2→0 (seconds) | 45.594 | 26.187 | 16.718 |
| **Two-run mean (seconds)** | **45.774** | **26.227** | **16.711** |
| Approx speedup vs serial | 1.00x | **1.75x** | **2.74x** |

These values are wall time of **full real prompt prefill and greedy decode, including startup/model binding and tokenizer**, not just kernel time. Results were checked against official top-token oracle; all six runs PASS. Tests not pinned to a production 4-vCPU CPU quota, and p95 / memory fairness are still open.

Source six JSON and log pairs: `docs/audits/2026-11-02-rudy-e26-hamlet-ab-workers-{0,2,4}.json` and `docs/audits/2026-11-02-rudy-e26-hamlet-reverse-workers-{0,2,4}.json`.

## Isolated deterministic I2_S benchmark

Alternating wall times from one MSVC Release run:

| Rows × Cols | Serial ms | Winpool2 ms | Winpool4 ms |
|---|---:|---:|---:|
| 2560 × 2560 | 4.5786 | 2.4881 | 1.3103 |
| 6912 × 2560 | 12.4487 | 6.5230 | 3.4036 |
| 2560 × 6912 | 12.3696 | 6.4987 | 3.5355 |

The input is a deterministic packed I2_S test matrix, **not a model throughput result**. Each variant matched the reference output bit for bit. 3 concurrent caller threads × 5 projections each all PASS for every large shape.

## All 232 registered Rudy test suites: PASS, three process shards

After E26 rebuilt the normal Rudy MSVC Release binary:

| Range | Executed | Passed | Timeout | Seconds |
|---|---:|---:|---|---:|
| 1–222 | 222 | 222 | no | 38.657 |
| **223, full unpartitioned BitNet native inference suite** | **1** | **1** | **no** | **286.797** |
| 224–232 | 9 | 9 | no | 185.703 |
| **Total** | **232** | **232** | **none** | **511.157** |

Independent verifier produced `docs/audits/2026-11-02-rudy-e26-pool4-232-suite-sharded-cert.json` with status `PASS_ALL_232_SUITES_IN_THREE_PROCESSES` and explicit `is_monolithic_232_suite_execution=false`.

# Next mandatory release gates

1. Reproduce against a **clean commit / pinned binary / CI** with the new Windows pool flag on, and ensure no other dirty worktree changes are accidentally included. No commits/push performed in this audit.
2. Test 4-vCPU CPU quota and thread fairness (concurrent tenants and calls), 8 GiB RAM, threadpool callback creation failure injection, memory pressure/alloc fail, variable input dimensions and worker exhaustion; avoid uncontrolled oversubscription before default-on.
3. Run TSan/ASan where supported and check cross-platform C11/POSIX compilation. On POSIX this experimental flag currently falls back to serial.
4. Compare exact model-level logit differences with/without fullblock and pool, add cold/warm start memory RSS and p50/p95 throughput over long conversations under CPU affinity.
5. Consider user-configurable per-session worker budget, native scheduler and worker admission, instead of relying on process-global environment flags in multi-tenant production.

E26 outcome: **optimistic opt-in performance acceleration with real-model correctness and 232/232 sharded suite passes; production default unchanged and deployment gate still pending.**

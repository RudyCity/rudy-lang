# Rudy Lang — Native LFM3 Experimental Windows Threadpool Matvec A/B Audit

Date: 2026-11-02 (Asia/Jakarta)  
Project: `<REPO>`, `master`  
HEAD observed: `898c662` (before this local change).  
Scope: native Rudy Lang CPU inference only. No SaaS/gateway/tenant, no new worktree, no git push/commit.

## Objective / implementation

The previous checked GGUF matvec used `_beginthreadex` and joined up to seven new Windows worker threads for every matrix-vector projection. Added optional `CreateThreadpoolWork` / `SubmitThreadpoolWork` / `WaitForThreadpoolWorkCallbacks` mode to `src/ai/native/cpu/lfm3_matvec.c`, activated only with `RUDY_LFM3_EXPERIMENTAL_WINPOOL=1`. The operating system can reuse threadpool threads across projections, without application-owned persistent worker lifecycle. The existing POSIX pthread and Windows default paths remain intact.

On optional work-object creation failure, no jobs have been submitted and the function returns false without publishing any partial output. The caller still allocates a transactional scratch buffer and copies to public output only after every worker completed and validated all rows. Each matvec call owns separate task/job objects so concurrent callers have no shared mutable worker descriptors. This is an **experimental path**, not automatically enabled.

Modified in this task: `src/ai/native/cpu/lfm3_matvec.c` and `tests/test_suite_native_lfm3.c`; this audit is new. Other existing dirty files, including Windows/POSIX policy changes to matvec, Python compatibility, attention, tokenizer and GGUF cache, are preserved.

## Real model parity and benchmark

Model fixture: original `LFM3-1.7B-Q4_K_M.gguf`, mapped size **1,099,627,808 bytes**, 24 layers, 287 tensors. Windows MSVC Release isolated `rudy_test.exe` build exited **0**.

`testNativeLFM3Suite` with legacy and experimental paths both exited **0**. Q4_K real matrix 7680 rows × 2048 input columns, 1/2/4/8-worker outputs byte-for-byte matched serial reference. Invalid workers, incompatible shapes and truncated tensor input failed without modifying public output. New extra concurrency test with opt-in mode: **3 simultaneous clients × 3 projections each**, all byte-exact parity, passed.

Microbenchmark: 4 workers, 12 iterations per repetition, elapsed wall clock QueryPerformanceCounter, original real GGUF Q4 weights; no synthetic speed estimates.

| Rep | Legacy ms/projection | Winpool ms/projection |
| --- | ---: | ---: |
| 0 | 7.673975 | 8.232258 |
| 1 | 9.429325 | 7.006525 |
| 2 | 7.592342 | 9.859483 |

Medians: legacy ~7.674 ms; Winpool ~8.232 ms. Means ~8.232 vs ~8.366 ms. Results overlap with run-to-run host variation; **no repeatable microbenchmark speedup demonstrated**. Individual per-call work-object creation may offset the thread reuse advantage.

## Whole native GGUF ChatML generation A/B (12 prompt tokens + 1 generated)

Windows same `rudy_test.exe`, explicit `RUDY_LFM3_MATVEC_WORKERS=4`, native 24-layer model. `RUDY_LFM3_PROFILE_PHASES=1` and `LFM3_CHAT_E2E_REQUIRED=1`. All runs passed independent first token ID 35808, logit 21.922081; decoded UTF-8 text 'Hello'.

| Run | Legacy prefill ms | Winpool prefill ms | Sample ms | Decode ms | Chat e2e ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy first (host unstable) | 63015.027 | — | 12508.709 | 1015.532 | 76539.621 |
| Experimental Winpool | — | 14514.004 | 297.357 | 793.379 | 15605.036 |
| Legacy repeat | 14652.290 | — | 369.486 | 3235.550 | 18257.788 |

The large first legacy outlier (including 12.5 s top-1 projection) indicates uncontrolled contention. Samples are **too few / not isolated** to claim whole-model acceleration. No CPU pinning, CPU quota enforcement, p95 distribution, sustained multithread stress or target Instabox host measurements completed.

## Other targeted checks with Winpool enabled

- `testNativeLFM3ForwardSuite`: PASS exit 0, 56.47 s, real GGUF NumPy causal 24-layer oracles and 8-step FP16-vs-FP32 attention parity; cache rollback.
- `testNativeLFM3GenerateSuite`: PASS exit 0, 23.36 s, independent token ID 0/logit ~14.623278, UTF-8 streaming adapter, cancellations and KV rollback.
- Windows Release rebuilt successfully after adding the concurrent tests.
- `git diff --check` found no whitespace errors for the touched C source and tests prior to report.

## Existing independent broader regression artifact

`docs/audits/2026-11-02-rudy-e22-full-suite.json` reports 222 passed out of 223 executed before a 180.36 s timeout. It is explicitly `INCOMPLETE_OR_FAILED`, not a 232-suite PASS. A separate frozen-binary tail log `2026-11-02-rudy-e22-tail-suites.log` records 9/9 targeted tail suites passed. These runs should not be combined into an unsupported claim of one completed, clean 232-suite run.

## Remaining gates / recommendation

1. **Keep OFF by default.** Need repeatable A/B with alternating order, pinned CPU, controlled host load, p50/p95, peak RSS and a true 4-vCPU/8GiB deployment-equivalent limit.
2. Determine whether reusable per-session work objects or tuned worker admission/NUMA gives actual speedup without unsafe shared global locks; avoid adding a complex global thread pool until it demonstrably pays for itself.
3. Validate Windows runtime with CPU/thread stress, fault injection and independent sanitizer coverage where possible; add POSIX regression (no Windows-only API is compiled on POSIX).
4. Full 232-suite regression from a stable reconciled checkout, no unrelated dirty source modifications, before production promotion.

Conclusion: **Correctness & concurrency targeted PASS; performance gain NOT PROVEN; production default remains unchanged.**

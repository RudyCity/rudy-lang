# Rudy Lang native LFM3 E32 — Bounded POSIX matvec helper admission and GGUF exact parity

**Date:** 2026-11-03 (Asia/Jakarta)  
**Project:** Rudy Lang, `<REPO>`, branch `master`, observed HEAD `5209b1d`  
**Scope:** First-party **native LFM3 inference** inside Rudy Lang. Not Smart Seller, unrelated model training, Python compatibility, or tenant application orchestration. No worktree, reset, stash, commit or push this session.

## Change

`src/ai/native/cpu/lfm3_matvec.c`, preserving earlier unrelated uncommitted edits in the same file:
- Adds **opt-in** `RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET=1|2|4|8` for POSIX LFM3 matrix-vector projections.
- Uses a process-wide C11 atomic reservation of **supplemental** `pthread` helpers. The calling thread still computes its own disjoint row shard. When the global budget is exhausted, a projection runs on its caller thread, with the existing exact row-dot kernel, rather than starting more workers.
- The requested budget is capped by Rudy's existing POSIX CPU worker policy (`rudy_lfm3_default_posix_workers()`, at most 4), including the static host/cgroup/affinity snapshot established for that policy. This is an **admission ceiling**, not a cross-process CPU quota or an operating-system scheduler.
- Invalid explicit values fail closed to serial. If the option is **unset**, the previous LFM3 matvec worker behavior is unchanged.
- All scratch allocations and task joins complete before supplemental reservation release. A `pthread_join` failure now fails-stop rather than releasing memory that an OS thread might still access. Output is committed only after all row tasks succeed.
- Standalone-only `RUDY_LFM3_E32_FAULT_TEST` instruments peak/active helpers, serial fallback, injected first/second `pthread_create` failure and scratch allocation failure; these injection controls are absent in normal Rudy Release builds.
- Windows path unchanged; Windows Rudy Release target was rebuilt successfully.

**Important limitation:** Each independent model caller remains a live OS thread, so the helper limit alone does **not** bound total active caller CPU threads or guarantee fairness between sessions. The LFM3 POSIX CPU policy currently caches system limits once per process, so dynamic post-start CPU quota/affinity changes need a separate remediation. The feature remains opt-in, not enabled by default.

## Deterministic native LFM3 kernel tests

New `tools/ai/lfm3_e32_helper_budget_smoke.c` links only Rudy's first-party POSIX LFM3 matvec kernel and uses explicitly marked deterministic row-dot stubs. It does not pretend to prove GGUF math.

Using `-std=c11 -O2 -Wall -Wextra -Werror -pthread -DRUDY_LFM3_E32_FAULT_TEST`:

- Budgets 1/2/4 with concurrent calling threads 1/2/4/8, each issuing 5 projections: all exact `memcmp` parity against serial, process-wide peak extra helpers never exceeding 0/1/3.
- Invalid budget: all serial and no extra helpers.
- Requested 8: capped by detected host policy to 4.
- Under real Linux `taskset -c 0-1`: requested budgets 4 or 8 capped to 2 total workers; 8-caller output parity PASS.
- Injected helper-create failure at helper 1 and helper 2: fail-closed; unchanged sentinel output, zero leaked reservations.
- Injected scratch allocation failure: fail-closed; unchanged sentinel output, zero leaked reservations.
- Same full kernel corpus compiled with **ASan + UBSan** and run successfully with error/leak checks enabled.

Probe raw logs remain on WSL at `/tmp/rudy-lfm3-e32-helper-probe.log` and `/tmp/rudy-lfm3-e32-helper-asan.log` (ephemeral).

## Real GGUF native LFM3 parity

Linux Rudy `rudy_test` rebuilt from current source. Actual model fixture:
`/tmp/rudy-e28-model-run/models/LFM3-1.7B-Q4_K_M.gguf`.

One-off A/B on the same native Linux binary using `RUDY_LFM3_MATVEC_WORKERS=4`, 12-token official chat-template prompt and 1 generated token; with E32 helper cap unset vs set to 4:

| Field | Baseline (unset) | E32 budget 4 |
|---|---:|---:|
| Exit code | 0 | 0 |
| Full 24-layer prefill | 6026.396 ms | 5322.458 ms |
| Sampling | 207.444 ms | 203.872 ms |
| Decode | 456.755 ms | 490.577 ms |
| Total wall | 7114 ms | 6347 ms |
| Generated greedy token | 35808 | 35808 |
| Full trace fields | **Exact parity** | **Exact parity** |

Every key in the serialized trace—including complete prompt token IDs, generated IDs and greedy logits—was equal. Both official trace tests finished with the expected Rudy success footer. **Only one timing sample per configuration:** the observed ~10.8% reduction in wall time is *not* a statistically robust performance claim or production SLA. WSL is a shared host with variable load.

## Post-fix full native LFM3 regression

After adding fault-injection handling and safe POSIX join fail-stop, the Linux Rudy Release `rudy_test` target was **rebuilt**. The focused LFM3 registered test range **224–232 completed 9/9 PASS**, including real GGUF Official Trace:

`docs/audits/2026-11-03-rudy-lfm3-e32-native-tail-9-final.json`

The runner emitted exit code 0, no timeout, `ALL 9 TEST SUITES PASSED SUCCESSFULLY` and 80.829 s elapsed. This is a focused native-LFM3 test slice, **not** a fresh 232-suite full Rudy regression, not clean CI and not a 4-vCPU/8-GiB production verification.

Windows MSVC Release `rudy_test` build completed successfully after the principal E32 change. All new runtime code is under the POSIX preprocessor branch.

## Next concrete Rudy LFM3 development targets

1. Repeat real GGUF A/B with randomized or ABBA ordering, 8 and 32 generated tokens, plus at least 10 samples per mode to quantify p50/p95 and decide whether the helper cap improves **end-to-end** results. Never enable experimental cap by default from one sample.
2. Replace once-only LFM3 CPU-policy snapshot with safe bounded refresh for quota and affinity changes; include cgroup-v1/v2 nested paths and process restart/fork behavior. Reuse first-party policy work; no dependency on BitNet state or llama.cpp.
3. Independently certify the actual 4-vCPU/8-GiB Linux cgroup quota and per-request RSS, token/s, TTFT for 1/2/4/8 concurrent **native LFM3** model sessions with isolation.
4. Address measured FFN Q4_K/Q6_K row-dot and 128k greedy-head dominant latency, then evaluate native paged FP16 KV / 256K context against official precision oracle.
5. Add full 232-suite rebuild verification on clean source and ASan/UBSan against actual GGUF; keep E32 off by default until release gates pass.

**Verdict:** native LFM3 bounded helper admission and numerical correctness **PASS in scoped Linux probes, actual GGUF and 9/9 native LFM3 suites**. Production enablement, dynamic quota handling and large-scale multi-session throughput: **NOT CERTIFIED**.

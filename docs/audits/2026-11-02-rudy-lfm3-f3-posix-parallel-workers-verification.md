# Rudy Lang — F3 POSIX Parallel Matvec & Greedy Sampling Remediation

**Date:** 2026-11-02 (Asia/Jakarta)
**Workspace:** `G:\project\rudy-lang`, branch `master`; in-place, no worktree.
**Verdict:** **POSIX pthread paths implemented and verified for standalone safety, plus real LFM3 GGUF forward and 128k greedy output parity. Production/Instabox p95: NO-GO.**

## Confirmed gap before fix

- `src/ai/native/cpu/lfm3_matvec.c` forced `workers=1` outside `_WIN32`.
- `src/ai/native/lfm3_sampling.c` forced `workers=1` outside `_WIN32`.
- Consequently Linux workers=2/4/8 requests were silently ignored. Real Instabox CPU-only deployments would not receive the parallel decode advantage demonstrated on Windows.
- The CMake root already links `pthread` to Linux `rudy` and `rudy_test` targets, so no new dependency is introduced.

## Implemented

1. Portable `pthread_create` / `pthread_join` read-only disjoint-row workers for native quantized matvec, retaining 1..8 worker validation and all-or-nothing temporary output publishing.
2. Identical 1..8 POSIX pthread partitioning for all 128k tied LM-head rows in greedy sampling, preserving exact highest-logit selection and lowest-token tie resolution.
3. All started workers are joined before returning, including thread creation failure. Failed or incomplete work leaves caller output unchanged.
4. POSIX default chooses a conservative 1/2/4 worker count using `sysconf(_SC_NPROCESSORS_ONLN)`; matvec still supports explicit `RUDY_LFM3_MATVEC_WORKERS=1|2|4|8` override. No automatic 8-worker or 256K-context claims.
5. Windows remains on its original native thread implementation. No model/container parser changes, no llama/ggml runtime dependency.

Changed sources: `src/ai/native/cpu/lfm3_matvec.c`, `src/ai/native/lfm3_sampling.c`, and their two API header comments.

## Tests performed

### Linux Ubuntu (WSL2) — GCC 13.3

- `gcc -std=c11 -Wall -Wextra -Werror -pthread -fsyntax-only -Iinclude ...lfm3_matvec.c ...lfm3_sampling.c`: exit 0.
- `tools/ai/lfm3_posix_parallel_smoke.c` linked with the real POSIX source; deterministic stub rows show identical 1/2/4/8-worker output and correct rejection of dimensions/worker count. Injected late row error leaves all caller output untouched.
- Same smoke tests 1/2/4/8 greedy argmax on 128k candidate IDs; injected scorer failure does not publish partial output.
- `tools/ai/lfm3_posix_real_model_smoke.c` built from first-party native C11 source and immutable real `G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf` (accessed via `/mnt/g/...`), with no llama.cpp/ggml runtime or Python inference. A real 24-layer token0 forward followed by all 128k LM-head rows scored with 1/2/4/8 workers yielded identical winner token `0` and score `14.6232767` for every worker count; matches prior independent Windows+NumPy reference to the previously certified tolerance. Exit 0.
- WSL GCC AddressSanitizer + UndefinedBehaviorSanitizer \(ASAN_OPTIONS=detect_leaks=1:halt_on_error=1\) on the POSIX 1/2/4/8 deterministic failure-atomicity smoke suite: exit 0, no reported findings.
- Tests use workstation WSL and local NTFS-mounted GGUF, **not** the 4-vCPU Instabox host and not memory-constrained container certification.
- Two exploratory WSL `/usr/bin/time` runs (29.05s and 52.42s) were not accepted as A/B results: outer-shell interpolation stripped the worker-loop variable, while system contention was high. No validated speedup claim.

### Windows — MSVC x64

- Isolated `build/lfm3_f0_profile` Release `rudy_test` rebuild exited 0 after both files changed.
- `testNativeLFM3SamplingSuite` exited 0: real GGUF 128k-row NumPy top1 parity exact across workers 1/2/4/8. No regression observed.
- Existing `testNativeLFM3ForwardSuite` and `testNativeLFM3GenerateSuite` passed for the previous prefill-related changes.
- Full 232-suite run, Linux CI, ASan, Instabox cgroup quotas and multi-concurrent-session performance: **not performed**.

## Remaining gates

1. Execute the native GGUF Linux 1/4-worker *fixed-concurrency* repeated benchmark in the actual 4-vCPU/8-GiB Instabox container, collecting cpu.stat throttling, peak cgroup RAM, end-to-end TTFT/tok/s and p95. Do not use WSL timings as substitute.
2. Check CPU quota / cpuset-aware worker policy, rather than trusting only `sysconf` on CPU-capped containers. Bound session concurrency to prevent oversubscription.
3. Test injected `pthread_create` failures and resource exhaustion in a Linux fault harness / sanitizer build.
4. Validate official LiquidAI PyTorch full-sequence logits before production sign-off. Full batched prefill and native tiered GPU transfer remain separate tasks.

**Release verdict: NO-GO.** Targeted POSIX correctness is verified; production throughput and fair scheduling are not.

# Rudy Lang R8-E12 — Linux cgroup-aware LFM3 worker admission

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>` / `master`
Scope: native CPU matvec and tied-LM-head greedy token scoring only.
**Outcome: scoped correctness / sanitizer PASS; production benchmarking and real Instabox quota certification PENDING.**

## Problem

The previous default POSIX worker policy used `sysconf(_SC_NPROCESSORS_ONLN)`, which may report host CPUs rather than the smaller quota assigned to Linux containers. Individual tokens run many matvecs, and multiple model sessions can oversubscribe constrained Instabox 4-vCPU/8-GiB machines. Explicit manual workers remain available for controlled benchmarks.

## Implemented

- New `include/rudy/ai/native/cpu/lfm3_worker_policy.h` provides strict, overflow-checked cgroup v2 CPU quota parsing (`/sys/fs/cgroup/cpu.max`), effective cpuset list parsing (`/sys/fs/cgroup/cpuset.cpus.effective`), and conservative effective default worker selection, limited to 4.
- `quota/period` is floored (e.g. 150000/100000 => 1 default worker); unlimited quota `max` is ignored as a cap. CPU IDs are parsed as ordered, nonoverlapping ranges; disallowed grammar rejects rather than overallocating.
- `pthread_once` captures CPU limits one time per native subsystem; avoids filesystem I/O on each CPU kernel. Changes to CPU quota during a running process are **not automatically detected** (restart required until the scheduler refresh API is implemented).
- Both `src/ai/native/cpu/lfm3_matvec.c` and `src/ai/native/lfm3_sampling.c` use the same worker admission function on POSIX; Windows policy unchanged. Explicit `rudy_lfm3_matvec_f32_checked(..., workers)`, `rudy_lfm3_greedy_top1_workers(..., workers)`, and `RUDY_LFM3_MATVEC_WORKERS` may request more and must be controlled by the caller/scheduler.
- Fallback when Linux cgroup v2 files are missing: host CPU count, capped at 4. This is a **known limitation** on cgroup v1 and a runtime without mounted cgroup v2.

## Verification

- `tools/ai/lfm3_cpu_worker_policy_smoke.c`: **18 quota parser vectors + 19 cpuset parser vectors + 9 combined-admission cases**, including 1/2/4 vCPU, fractional quota, overflow, duplicates and invalid syntax; 8 concurrent threads assert identical cached worker count.
- Ubuntu/WSL GCC `-Wall -Wextra -Werror -fsanitize=address,undefined`: worker policy smoke PASS, no sanitizer findings on this scope.
- POSIX standalone `tools/ai/lfm3_posix_parallel_smoke.c`: checked matvec 1/2/4/8 rows byte-exact, full-vocab greedy argmax identical, invalid inputs and injected failure preserve output: PASS.
- Isolated Windows MSVC Release `rudy_test` build PASS. Windows `testNativeLFM3SamplingSuite`, `testNativeLFM3ForwardSuite`, `testNativeLFM3GenerateSuite` PASS. The 24-layer real GGUF smoke compiled and ran in Ubuntu/WSL: sampling token 0, logit 14.6232767 identical for 1/2/4/8 workers.
- Sampling Windows (development host only, three warm runs per setting) observed 1 worker ~819.9 ms, 4 workers ~272.7 ms. **This is not a before/after effect of the new policy nor valid target-host evidence.**
- Important: WSL current runtime provided **no readable `cpu.max` or effective cpuset files**, so the cgroup quota integration was validated by parser/admission test vectors rather than a real quota-limited container. Actual Instabox 4-vCPU workload measurements remain pending.

## Production gates / remaining

1. Linux cgroup v1 and cpuset-affinity fallback; nested cgroup ancestor quota and dynamic quota changes need dedicated coverage.
2. Tenant-fair **process-wide** CPU scheduling (not merely per-kernel worker cap), cancellation/backpressure and no thread oversubscription under concurrent sessions.
3. Actual 4-vCPU/8-GiB Instabox with v2 quota readback; confirm policy selects <=effective quota and assess CPU throttling counters, peak RSS and 10+ repeat p50/p95 timings.
4. Paged/compressed KV and correct active-slot scrub on reset/free remain unimplemented and require separate safety/numerical regression tests. Current 256K F32 KV estimated 6.017 GiB in session cache alone.
5. Re-run full 232-suite regression and official BF16/GGUF multi-token independent parity before production certification.

No new worktree, no blanket Git stage/reset, no commit/push in this milestone.

# Rudy Lang E30 — Bounded Linux cgroup quota cache and multi-caller pressure audit

**Date:** 2026-11-02 (Asia/Jakarta)  
**Workspace:** `<REPO>` / `master`  
**Baseline commit:** `5209b1d` (E24–E29 pushed); **E30 changes not committed or pushed**. No worktrees created, no reset/stash. Existing LFM3/Python dirty-tree changes preserved.

## Outcome and scope

- Added a **50 ms per-calling-thread TTL cache** for the Linux cgroup-v1/v2 CPU quota **metadata scan** used by opt-in BitNet I2_S F32 POSIX parallel helper admission.
- The manually requested CPU budget, `sched_getaffinity()` / effective cpuset and host online CPU count remain checked **on each invocation**. The cgroup quota is refreshed at least once every 50 ms per thread (assuming healthy monotonic clock), or immediately on a clock regression.
- Reduced cgroup metadata read overhead by ~**1290x** in one 1000-iteration WSL microbenchmark, where full metadata scan was 400.85 ms and the cached quota read was 0.31 ms. This is **metadata only**, not a kernel or model speedup.
- The actual BitNet GGUF Hamlet forward+decode real-model A/B (serial, parallel4, parallel4, serial) returned exit code 0 in all four subprocesses: ~**36.82 s serial** versus **17.45 s parallel4**, **2.11x observed model-level speedup** on the shared WSL host. Not an isolated, statistically robust or production benchmark.
- All **232/232 registered Rudy suites locally PASS on a rebuilt E30 Linux binary in three separate processes**, including the full non-partitioned native BitNet #223 and actual LFM3 GGUF official trace in 224–232. Independent raw-log verifier confirms full suite markers; see evidence limitation below.
- Windows MSVC Release standalone BitNet probe rebuilt and passed, confirming no Windows regression.
- Added 1/2/4/8-concurrent-caller deterministic packed I2_S CPU pressure test and captured per-caller completion times. Peak supplemental worker count stayed within 3 and all outputs remained bit-exact. **This measures contention, not tenant fairness certification**.

## Changed implementation

### `src/ai/native/cpu/scalar.c`

Under `__linux__` only:
- `RudyBitNetLinuxQuotaCache`, stored as `static _Thread_local` cache for the calling OS thread.
- `bitnet_linux_cached_quota_from(group_file, mount_file, now_ns, cache)` performs a fresh scan on first call, when TTL reaches 50 ms, or if the monotonic timestamp regresses. Otherwise returns the sampled CPU quota budget. The stored value is bounded 1..4.
- `bitnet_linux_cached_runtime_quota()` derives monotonic ns with explicit error/overflow handling; clock failure bypasses the cache and reads the current quota.
- `bitnet_posix_cpu_budget()` continues reading `sysconf(_SC_NPROCESSORS_ONLN)`, `sched_getaffinity` and the manual environment cap on each call, then clamps them to cached quota.
- The existing POSIX process-wide helper reservation CAS is preserved. No shared scratch state introduced.
- Test-only quota injection / counters compiled with `RUDY_BITNET_E28_FAULT_TEST` in standalone probes only, not in the ordinary Rudy Release binary.

**Safety boundary:** Linux kernel cgroup enforcement is immediate, but Rudy's *extra helper admission decision* can use a stale quota for up to 50 ms after dynamic tightening. Consequently this is bounded freshness, **not** hard real-time synchronous quota-change enforcement. A per-thread cache does not guarantee a cross-tenant fairness policy or OS thread cap. Default Rudy BitNet path stays serial unless opt-in flags are set.

### Probe and evidence extensions

- `tools/ai/bitnet_e29_cgroup_fixture_test.c` now checks cgroup quota 2→1 and 1→3 at artificial nanosecond times, pre-TTL staleness, exact 50 ms refresh, and backward-clock invalidation. Still checks v1 remapped roots, v2 nested parent quotas and real Linux mounts.
- The same fixture runs 1000-call uncached versus cached metadata-only A/B; reported checksum confirms the same quota budget.
- `tools/ai/bitnet_i2s_posix_e28_smoke.c` adds **1/2/4/8 caller x 5 projections** on the large FFN geometry 6912x2560; captures min/mean/max call durations and contention-induced serial fallbacks, checking exact bitwise output.
- `tools/ai/rudy_e29_verify_linux_232.py` now supports `--phase E30` (E29 default maintained), accurately identifies the phase and honestly records that an independent process exit code was not captured for the full unpartitioned #223, while the raw final success footer and all assertion markers were verified.

## Verified E30 results

### Linux cgroup and atomicity

Deterministic WSL GCC C11 standalone tests:
- Nested cgroup-v2 parent quota overrides child; quotas 1 and 2: PASS.
- Dynamic 2→1 at t +50 ms, 1→3 at t +100 ms; old samples before TTL: PASS.
- Monotonic clock regression forces fresh quota read: PASS.
- cgroup-v1 remapped mount root, unlimited v1 root, traversal rejection, live /proc mount discovery: PASS.
- Linux CPU affinity and explicit manual budget caps unchanged.
- 5-shape packed I2_S numeric parity, 3 independent caller threads, fail-atomic pthread creation and staged-output allocation failures: PASS.
- `git diff --check`: PASS.

Sample of 1000 repeated metadata reads on WSL (uncontrolled):
- Uncached: **400.8492 ms**
- Cached: **0.3107 ms**
- Ratio: **1290.04x** (metadata calls ONLY)
- Under two CPU taskset affinity: 626.5624 ms uncached, 0.3702 ms cached (also reflects host variability).

### 1/2/4/8 concurrent callers

`/tmp/rudy-e30-multiclient-probe.log` copied to `docs/audits/2026-11-02-rudy-e30-multiclient-smoke.log` (local ignored log).

All use opt-in 4-worker request, a process helper CPU budget of 4 and exactly five deterministic FFN I2_S projections per caller. All output byte comparisons PASS.

| Callers | Min call wall ms | Mean call wall ms | Max call wall ms | Max/min | Peak extra helpers | Serial fallbacks |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23.843 | 23.843 | 23.843 | 1.000 | 3 | 0 |
| 2 | 25.772 | 39.133 | 52.493 | 2.037 | 3 | 2 |
| 4 | 52.300 | 82.813 | 110.981 | 2.122 | 3 | 12 |
| 8 | 57.224 | 108.462 | 138.760 | 2.425 | 3 | 29 |

The max/min ratio grows as concurrent calling threads contend. It is *not* a p95 latency, starvation proof, or per-tenant fairness guarantee. This test does not quantify a model-session queue; none exists in the matvec helper budget.

### Real-model Hamlet A/B

The rebuilt E30 `/tmp/rudy-e28-linux-build/rudy_test` (path name inherited from earlier Linux build; binary rebuilt for E30), actual local GGUF fixture on Linux native ext4, opt-in F32 fullblock:

| Execution order | Serial seconds | 4-worker seconds |
|---|---:|---:|
| 1st serial, 1st parallel | 35.567 | 17.510 |
| 2nd parallel, 2nd serial | 38.069 | 17.398 |
| Mean | 36.818 | 17.454 |

Observed ~2.11x faster, every run reported code 0. Source logs are in `/tmp/rudy-e30-hamlet-ab-*.log` on WSL; not a stable, controlled production benchmark.

### E30 full registered regression

| Suite IDs | Outcome | Duration | Evidence |
|---|---|---|---|
| 1–222 | 222/222 PASS | 257.969 s | `docs/audits/2026-11-02-rudy-e30-linux-suites-1-222.json`, .log |
| 223 full | 1/1 PASS | 492.678 s (raw suite runner) | `docs/audits/2026-11-02-rudy-e30-linux-suite-223-full.log` |
| 224–232 | 9/9 PASS | 97.235 s | `docs/audits/2026-11-02-rudy-e30-linux-suites-224-232-with-fixture.json`, .log |

`docs/audits/2026-11-02-rudy-e30-linux-232-suite-verified.json` reports `PASS_232_LINUX_E30_IN_THREE_PROCESSES`, sha256 log hashes and full real GGUF #223 assertions. Suite #223's raw last footer and all contract assertions were checked, but the detached original long-running wrapper's exit code was not captured by the independent verifier, and the evidence explicitly records that limitation. This is **three processes**, not a monolithic 232-test process and not clean-tree CI.

Windows MSVC Release standalone Windows-pool BitNet probe rebuilt and completed all five geometry cases including injected failures and 3 independent callers. This Linux-only cache change does not modify Windows worker admission.

## E31 priorities and remaining release gates

1. **Tenant-level admission and fairness:** Introduce a bounded, cancellation-aware model-session scheduler above the kernel matvec. Helper-slot limits are not a total caller CPU budget. Verify 1/2/4/8 tenant end-to-end token latency and queue wait with target memory/CPU limits before setting production defaults.
2. **Real 4-vCPU/8-GiB InstaBox:** Run Linux cgroup-limited multi-session GGUF tests with RSS, CPU throttling, per-session prefill/decode p50/p95, KV memory quota, cancellation and error rollback. E30 tests were Windows/WSL and synthetic concurrency, not production certification.
3. **Quota-change latency acceptance:** Measure real cgroup writes (when authorized) with quota 4→2→1 and back to 4, confirming the 50 ms cache freshness and the absence of leaked helper permits.
4. **Cache robustness:** Consider namespace/cgroup migration and per-thread refresh on process fork; measure /proc metadata refresh on high-thread-count hosts. Default serial optimization policy remains unchanged.
5. **Clean CI and release:** Re-run from a clean committed revision on both Windows and Linux. The working tree remains dirty from other active LFM3/Python work and this E30 implementation. **No commit/push was requested this turn and none was performed.**

**Disposition:** E30 kernel-cgroup cache PASS; synthetic concurrency correctness PASS; 232/232 registered suite regression PASS in three Linux processes; full production multi-tenant, fairness and cgroup-limited resource certification **PENDING**.

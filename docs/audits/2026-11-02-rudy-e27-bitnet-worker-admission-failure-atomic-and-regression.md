# Rudy Lang E27 — Process-Wide BitNet Parallel Helper Admission, Fail-Closed Fault Injection, and Full Regression

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang` on `master`. Last checked HEAD `898c662`.
**No new worktree; no reset, stash, commit or push.** All E26 and unrelated dirty-tree changes preserved.

## Scope and outcome

E26 demonstrated correct and faster Windows I2_S fullblock F32 matvec using 2/4 OS threadpool workers, but each independent caller requested up to 3 additional helpers. On a shared 4-vCPU deployment, several simultaneous calls could oversubscribe CPU.

E27 adds **nonblocking process-wide helper-slot admission** to the existing Windows-only, opt-in Rudy first-party BitNet F32 matvec. The requested worker count is downgraded based on helper capacity; zero available helpers produces a serial calculation by the existing calling thread with no heap scratch, job submission, or waiting for another tenant. This is a *helper-slot bound*, **not** a full fair queue, per-tenant scheduler, or process-wide total CPU thread cap. Independently active caller threads still consume CPU.

**Correctness: PASS (MSVC Release, real GGUF, 232/232 registered Rudy suites across three processes); multi-tenant cloud / Linux resource certification remains NO-GO.** Default BitNet CPU matvec remains serial.

## Code changes

- `src/ai/native/cpu/scalar.c`: Windows `InterlockedCompareExchange` CAS for the static process-wide active-helper reservation counter. Capacity = min(4, system logical CPU count)-1 by default, or explicitly configured `RUDY_BITNET_PARALLEL_CPU_BUDGET=1|2|3|4` minus one. Bad explicitly supplied setting fails closed to caller-only serial rather than silently restoring the larger host default. A 4-worker request can receive 3/2/1 helpers if spare, or 0 and fall back serial, avoiding extra work-queue oversubscription; counter released once after all callbacks join and validation. Threadpool callback work creation/allocation failure still returns false without publishing staged output and releases the helper reservation.
- Diagnostics and negative fault injection are included **only** when the standalone probe is built with `RUDY_BITNET_E27_FAULT_TEST=1`; release Rudy binary does not use this build flag. Standalone injections cover failing work-item creation at helper 1 and helper 2, failing staged-output allocation, peak helper count, resource leak check, and fallback counts.
- `tools/ai/bitnet_i2s_fullblock_smoke.c`: deterministic packed weights for five sizes; exact bitwise parity for serial/2/4 workers and optional bias; invalid-scale sentinels; 3 simultaneous caller threads × 5 projections each at CPU budgets 1/2/4; CPU-budget clamp and injected error cleanup checks. Standalone test CMake is under ignored `build/bitnet_fullblock_probe/CMakeLists.txt`.
- `tools/ai/rudy_e25_bitnet_partition_runner.py`: new `--parallel-cpu-budget 0|1|2|3|4` option. Child subprocess inherits none of the three experimental BitNet flags unless explicitly passed, preventing accidental performance/config mismatch.
- `tools/ai/rudy_e27_verify_suite_shards.py`: independently verifies the exact ranges of 232 registered suites, matching exit code 0, no timeout, no failed test names, raw runner success footers, and non-skipped full real GGUF #223 markers. Output explicitly disclaims monolithic 232-suite, clean-commit CI and production capacity certification.
- `tools/ai/rudy_e27_windows_affinity_smoke.ps1`: repeatable real GGUF forward-Hamlet partial suite with process affinity mask `0xF` (four Windows logical CPU IDs), deterministic timeout, independent exit-code verification, JSON, stdout/stderr logs and sampled process peak working-set telemetry. This is **not** a Linux cgroup or an 8-GiB memory limit.

## Bounded resource admission — standalone test results

MSVC Release standalone I2_S kernel probe PASSED all five shapes and fullblock parity. For every large shape (2560×2560, 6912×2560, 2560×6912):

- Explicit CPU budget 1: observed 0 extra helpers and serial fallback.
- Budget 2: 1 extra helper peak, no leak.
- Budget 4: 3 extra helpers peak, no leak.
- Inject worker item creation failure at first and second helper: caller-visible output remained untouched, reservation returned to zero.
- Inject scratch allocation failure: output unchanged, no reservation leak.
- Explicit invalid budget text: reliably fell back to serial.
- 3 concurrently active independent callers × 5 projections each, each checked bytewise against serial oracle. Highest number of shared helpers did not exceed budget-1. With budget 1, **all 15** concurrent calculations used serial fallback as expected. Budget 2 and 4 showed dynamic mix of granted slots and serial fallback during contention.

Captured: `docs/audits/2026-11-02-rudy-e27-admission-fault-smoke.log`.

## Model-level A/B — actual BitNet GGUF, real oracle, same rebuilt Rudy executable

All six Hamlet full-model runs returned status PASS, unique partition marker, real GGUF (not skipped), exit code 0.

| Forward order | CPU budget 1, serial (seconds) | CPU budget 2 (seconds) | CPU budget 4 (seconds) |
|---|---:|---:|---:|
| 1→2→4 | 49.000 | 52.875 | 20.078 |
| 4→2→1 | 47.406 | 29.187 | 21.188 |
| Mean (two runs) | 48.203 | 41.031 | 20.633 |

4-worker CPU budget ~2.34× faster than caller-only serial in these two uncontrolled real-model runs, despite contention variance. **The budget-2 result is inconsistent**: first run slower than serial. No universal speedup, p95 or concurrent multi-tenant SLA is claimed. CPU budget controls maximum extra pool tasks; it does not cap OS CPU use by the caller or guarantee 4 actual vCPUs.

Individual `docs/audits/2026-11-02-rudy-e27-hamlet-budget{1,2,4}.json` and `...hamlet-reverse-budget{1,2,4}.json` include raw logs and signatures.

## Full Rudy regression after E27 rebuild

All three shards used `RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32=4`, `RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1`, `RUDY_BITNET_PARALLEL_CPU_BUDGET=4` on the same updated MSVC Release executable.

| Registered suite range | Executed/passed | Time seconds | Result |
|---|---:|---:|---|
| 1–222 | 222/222 | 52.453 | PASS |
| **223 full real-model BitNet native suite** | **1/1** | **395.109** | **PASS, no timeout** |
| 224–232 | 9/9 | 218.281 | PASS |
| **Total** | **232/232** | **665.843** | **PASS in 3 separate processes** |

#223 is a complete, **unpartitioned internal test suite** in one child process, including 30-layer model, greedy/text generation, quota and overflow guards, detokenizer failure, truncation, cancellation, KV multi-turn rollback, with a final actual assertion success marker and exit code 0. The overall 232-suite registry was NOT run as one single monolithic invocation.

JSON evidence:
`docs/audits/2026-11-02-rudy-e27-budget4-232-suite-evidence.json`.
The verifier checks actual log hashes and disclaims clean-tree production readiness.

## Four-logical-CPU affinity approximation

`tools/ai/rudy_e27_windows_affinity_smoke.ps1` using `ProcessorAffinity=0xF`, actual GGUF Hamlet forward+decode and 4-worker budget:
- **PASS**, subprocess exit code 0, no skip.
- Wall time **18.677 seconds**.
- Observed peak per-process working set **1,198,006,272 bytes (~1.12 GiB)**.
- `docs/audits/2026-11-02-rudy-e27-affinity4-hamlet.json` and its stdout/stderr files.

An earlier Start-Process version could not reliably retrieve subprocess exit code and correctly reported **INCOMPLETE_OR_FAILED**; the runner was corrected to use `System.Diagnostics.Process.Start` and consume both redirected streams asynchronously. The successful result above is from the corrected version with confirmed exit code 0.

**Limitations:** Windows CPU affinity is not a container CPU quota, nor does a single 1.12-GiB working set demonstrate simultaneous-session RAM requirements. No target Linux Instabox cgroup-4vCPU/8GiB production proof.

## Technical blockers and next actions

1. **Linux POSIX backend:** The new bounded Windows system pool is `#ifdef _WIN32`. Linux Instabox continues serial for this BitNet F32 path. A POSIX equivalent with quota-aware worker admission, no extra library inference runtime, and robust fail-atomic join is required before claiming Linux speed gains.
2. **Tenant-level fairness:** Process-wide supplemental helper slots prevent unbounded extra threads, but do not schedule the independent calling threads or provide per-tenant throughput guarantees. Introduce a tenant-scoped request queue and priority/fairness policy *above* matvec after measuring multi-session.
3. **Resource certification:** Validate real 4-vCPU/8GiB Linux cgroup workload: 1, 2, 4, 8 concurrent tenants; RSS, CPU throttling, tokens/s, prefill and decode p50/p95, memory admission/rollback, and long-context KV under pressure.
4. **A/B confidence:** Run fixed-affinity full-token performance and model oracle differential on a controlled, otherwise idle host with many iterations. E27 is a safety/capacity step; speedup varies with host load.
5. **Clean CI:** Create clean revision and run ordinary entire 232-suite CI plus ASan/UBSan and Windows concurrent pressure tests. No worktree/commit/push in this turn, preserving dirty user edits. Do not accidentally enable the E27 fault injection macro in release targets.

Final E27 disposition: **native Windows bounded helper admission implemented; correctness/regression locally PASS; experimental feature remains disabled by default; production/Instabox certification pending.**

# Rudy Lang E28 — Native POSIX BitNet I2_S F32 Backend + Linux Full Suite Validation

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`, branch `master`, HEAD `898c662` at initial/final Git checks.
**No additional worktree, stash, reset, commit or push.** Existing dirty edits preserved.

## Executive result

- **E28 Linux/POSIX inference backend IMPLEMENTED**, Windows remained compatible.
- Actual Linux (WSL2 Ubuntu 24.04, GCC 13.3) single-token BitNet 30-layer real GGUF: **PASS** with 4 worker, runner wall **1.41 s** (after copying model to native ext4).
- Actual Linux BitNet 12-token Hamlet prefill + two decode steps: serial **28.6176 s**, 4-worker **16.0469 s** (~**1.78x**), both oracle PASS.
- Actual Linux native BitNet **suite #223 internally complete** (not partitioned) PASS, **0 internal fixture skips**, runner duration **313.19 s**, exit 0, including F32/I8 oracle, negative cases, streaming, quota, detokenizer fail and KV rollback.
- Linux 232 registered Rudy suites: **232/232 PASS in three separate process shards**, independently checked, with **4 optional internal fixture skips in the 1–222 shard**. This is NOT 232 test suites in one uninterrupted process, and NOT every optional fixture/case executed.
- A separate Linux portability defect in package registry string compaction was fixed (see below); Windows package-registry suite also PASS.
- **Production/Instabox deployment remains NO-GO** pending 4vCPU/8GiB Linux cgroup tests with many tenants, CPU throttling/latency/RSS, clean build CI, and stress/fault verification. All E28 optimization paths are OFF by default.

## Implemented source changes

### `src/ai/native/cpu/scalar.c`

`#else` POSIX backend, without external inference runtimes:
- Uses C11 `stdatomic` bounded process-wide *supplemental* worker admission. Requested 2 or 4 workers; share spare helper slots from process capacity (max 3 additional) via lock-free CAS. Exhausted capacity -> scalar caller-only computation (nonblocking).
- Uses `pthread_create` with at most three helper threads plus the caller. The model's original per-row F32 I2_S accumulation order and bias addition are preserved bitwise. Disjoint output row ranges are assigned to separate tasks with independent task structures and per-call memory.
- Allocates staged output buffer; no partial mutation of caller-visible output; all started helper threads are joined before releasing scratch or reservation. On injected thread start failure, joins already-created workers without public commit. Unexpected pthread join failure is considered an unrecoverable process state (abort), not silent use-after-free.
- CPU budget defaults to min(online logical CPUs, 4) and consults cgroup v2 `/sys/fs/cgroup/cpu.max`, then cgroup v1 quota/period files when present. Explicit `RUDY_BITNET_PARALLEL_CPU_BUDGET=1|2|3|4` is honored; malformed explicitly provided values fail closed to single caller. On nested/nonstandard cgroup mount hierarchy, detection is NOT yet exhaustive (must be addressed for production).
- Feature only enabled via `RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32=2|4` with 128-divisible columns and at least 1024 rows, and remains scalar/default otherwise.
- Separate compile-time-only `RUDY_BITNET_E28_FAULT_TEST` metrics and pthread-create/staged-allocation failure injection: **not compiled into standard Rudy test/runtime targets**.

### `tools/ai/bitnet_i2s_posix_e28_smoke.c`

First-party standalone C11 probe, linked directly against Rudy's real scalar implementation, not against llama.cpp, Ollama or third-party math:
- 5 matrix geometries, deterministic packed weight oracle, optional bias, byte-for-byte parity and fallback.
- CPU budgets 1/2/4: observed extra helper peaks 0/1/3.
- Failed helper creation at 1st or 2nd helper and staged-buffer allocation all returned failure, left public output unchanged, and leaked 0 helper reservations.
- Invalid CPU budget string forced serial.
- Three simultaneous independent callers × 5 projections each, with peak helper count bounded by budget.
- Synthetic kernel ABBA timings in a verified Ubuntu GCC Release run:

| Shape (rows x cols) | Serial (ms) | 2 workers (ms) | 4 workers (ms) |
|---|---:|---:|---:|
| 2560 x 2560 | 5.3844 | 2.9725 | 1.8649 |
| 6912 x 2560 | 14.1968 | 7.3336 | 4.0341 |
| 2560 x 6912 | 14.2281 | 7.5897 | 4.3376 |

These are **local synthetic kernel** results; do not extrapolate to production throughput.

Command on Linux:

```sh
gcc -std=c11 -O2 -Wall -Wextra -Werror -pthread \
  -DRUDY_BITNET_E28_FAULT_TEST -Iinclude \
  tools/ai/bitnet_i2s_posix_e28_smoke.c \
  src/ai/native/cpu/scalar.c -lm -o /tmp/rudy-bitnet-e28
/tmp/rudy-bitnet-e28
```

All checks PASS. Also built standard Windows MSVC Release `rudy_test.exe` after E28 changes.

### `src/tooling/pkg_registry.c` Linux portability defect

First Ubuntu full 1–222 regression found an assertion failure in `testPkgRegistrySuite` (suite #221) because compaction of a version string array called `snprintf(versions[i], ..., "%s", versions[i])` on the **same source/destination buffer**, undefined behavior. Under glibc the version string became empty, producing `hello_pkg//meta.toml` despite valid SHA metadata on disk, and incorrectly rejecting local package install.

Corrected with an in-place no-op when source and destination are already the same; otherwise a bounded `memmove`. Rebuilt the Linux Rudy test executable; standalone #221 PASS including SHA256 verification/corruption detection; MSVC Windows #221 PASS. This bug is unrelated to POSIX BitNet concurrency but blocked full Linux regression.

## Actual Linux GGUF tests and filesystem

- Windows-mounted GGUF at `/mnt/g/project/rudy-lang/models/ggml-model-i2_s.gguf` caused severe mmap I/O delay. Aborted only that test process and copied models (not moved) to the native WSL temporary folder `/tmp/rudy-e28-model-run/models`:
  - BitNet b1.58 `ggml-model-i2_s.gguf` (~1.2 GiB)
  - Qwen2.5 0.5B secondary GGUF (~469 MiB), to avoid #223 optional secondary-model SKIP
  - Original LFM3-1.7B Q4_K_M GGUF (~1.1 GiB), sourced from Cika, read through `RUDY_LFM3_GGUF_PATH`
- No model files were edited or replaced in the Windows source tree. WSL temporary copies permit native ext4 mmap I/O.
- Linux CMake 3.28.3 installed within Ubuntu WSL, and normal project test target built with GCC 13.3 in `/tmp/rudy-e28-linux-build`; no Windows repository worktree added.

## Linux 232-suite verification

| Suite range | Count | Status | Details |
|---|---:|---|---|
| 1–222 | 222 | PASS | 99.778 seconds; **4 internal optional fixture SKIPs** |
| #223, unpartitioned native inference (both BitNet and Qwen models present) | 1 | PASS | Runner **313.19 seconds**; **0 SKIPs**, full 30-layer/oracles/stream/rollback |
| 224–232 | 9 | PASS | 71.739 seconds; **0 SKIPs**, LFM3 original 8-token official trace (no reduced token-count flag) |
| **All registered** | **232/232** | **PASS, in three separate processes** | Not one monolithic run |

- `docs/audits/2026-11-02-rudy-e28-linux-suites-1-222.json`
- `docs/audits/2026-11-02-rudy-e28-linux-full-suite-223.json`
- `docs/audits/2026-11-02-rudy-e28-linux-full-suite-223.log`
- `docs/audits/2026-11-02-rudy-e28-linux-suites-224-232-standard-trace.json`
- Independent verifier: `tools/ai/rudy_e28_verify_linux_suite_shards.py`; output `docs/audits/2026-11-02-rudy-e28-linux-232-suite-evidence.json` with status `PASS_232_REGISTERED_SUITES_THREE_LINUX_PROCESSES`, and explicit optional skip list and SHA256 log hashes.

The Linux test binary hash recorded from the first completed regression: `de2dd839103c207168df43139b3288cfff63a0ad7290b27823e1891d92b33b3d` (post-package-registry fix). **Important environmental race:** during the final audit, a separate ongoing WSL Rudy build was observed updating the *same* `/tmp/rudy-e28-linux-build/rudy_test` path, and that binary was temporarily 0 bytes while linking. The earlier completed test logs remain valid, but the current path must not be treated as a permanently pinned immutable artifact. Future CI must use independent immutable build outputs, not this shared path. No unrelated process was killed.

## Remaining mandatory gates

1. **Real target service**: build and run Rudy on an actual InstaBox Linux 4vCPU/8GiB deployment with a cgroup CPU quota; check cgroup v1/v2 nested paths, CPU affinity and cpuset effective CPU count, memory RSS/cgroup pressure, thread count, CPU throttling and quota behavior.
2. **Concurrency fairness**: the process-wide helper cap does not limit independent calling threads or implement per-tenant fairness. Run 1/2/4/8 simultaneous tenant sessions using native Linux; budget peak helper count, queue fairness/p95 latency, memory admission and cancellation.
3. **Failure hardening**: production-scope ASan/TSan/UBSan where available; pthread creation fault injection, allocation failures, kill/cancel under contention, end-to-end model differential at varying worker budgets.
4. **Clean immutable CI**: start from clean commit, build with Linux GCC and Clang and Windows MSVC, preserve default serial behavior, and run all test suites (including optional fixture availability).
5. **Performance**: compare p50/p95 token generation throughput under controlled CPU quotas and true multi-session load; current 1.78x Hamlet prefill+decode improvement is only a local shared-WSL measurement.

**Final E28 decision:** native POSIX implementation + full local Linux BitNet model correctness: **PASS**; 232 registered Linux suites across three processes: **PASS with four optional internal SKIPs**; production shipping: **NO-GO until above gates.**

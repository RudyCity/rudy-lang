# Rudy Lang E29 — Nested Linux cgroup CPU quota, effective cpuset and 232-suite full regression

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`, branch `master`; observed Git HEAD `898c662`.
No worktree created, no git reset/stash, no commit or push. Shared working-tree edits retained.

## Result / disposition

**Linux WSL2 E29 implementation and local correctness: PASS. All 232 Rudy registered suites completed with PASS in three independent processes, including the full unpartitioned #223.** Four-worker Linux BitNet GGUF Hamlet forward+decode test was ~2.32x faster than serial in two-order A/B wall-time smoke on this host. **Not production-certified:** this WSL host is not a real restricted 4-vCPU/8-GiB InstaBox cgroup deployment, the dirty tree is not a clean CI build, and no per-tenant fairness/performance SLA is claimed.

## Source modifications

`src/ai/native/cpu/scalar.c`:
- Retains existing E28 native POSIX pthread BitNet packed I2_S parallel backend with process-wide bounded helper reservation and rollback-safe staging.
- Corrects an E28 quota limitation: `bitnet_posix_cpu_budget()` used to read only `/sys/fs/cgroup/cpu.max` or the cgroup-v1 mount **root**, not necessarily the current process's nested cgroup. Observed actual WSL process `2:cpu:/init.scope` while previously inspected path was `/sys/fs/cgroup/cpu/cpu.cfs_quota_us`, bypassing a potential nested restriction.
- New bounded Linux parser uses `/proc/self/cgroup` and `/proc/self/mountinfo`; finds visible cgroup-v2 and v1 CPU mounts (including remapped mount roots), constructs the actual process path without duplicating mount root, and walks visible parent directories reading `cpu.max` or `cpu.cfs_{quota,period}_us`, taking the **minimum detected CPU budget**.
- Uses `sched_getaffinity` / `CPU_COUNT` under Linux to honor process affinity and effective cpuset restrictions; combines with online CPU count and an explicit request cap `RUDY_BITNET_PARALLEL_CPU_BUDGET=1..4`. Malformed explicit caps stay fail-closed at 1.
- Helpers are admitted by the existing POSIX C11 atomic reservation counter, with zero helpers leading to serial execution, and caller-visible output staged atomically on the parallel path.
- Fault-injection / introspection entrypoints are compiled only under the preexisting `RUDY_BITNET_E28_FAULT_TEST` standalone flag; normal Rudy Release binary does not include them.
- No dependency on Ollama, llama.cpp, ggml inference library or an external inference service.

`tools/ai/bitnet_e29_cgroup_fixture_test.c` (new): standalone deterministic local cgroup resolver fixture with no writes to real cgroups. Under `/tmp/rudy-e29-cgroup-*`, simulates nested v2 limits and ancestor quota, remapped cgroup-v1 mount root, unlimited v1 quota, rejects path-traversal cgroup names, and tests the real WSL proc mounts. Also prints effective real-process CPU budget for separate `taskset` validation.

`tools/ai/rudy_e29_verify_linux_232.py` (new): independent three-shard validator for actual suite logs and 232-suite registry. Checks individual shard status, exit code, duration metadata, exact counts, raw final test runner markers, real BitNet #223 contract assertions, no skipped GGUF in #223, and LFM3 official trace suite pass. Emits SHA256 of all three logs; explicitly disclaims monolithic 232-suite, production InstaBox and clean-commit CI certification.

## Verified cgroup / affinity tests

Linux GCC C11 standalone fixture results:

- E29 cgroup-v2 parent quota **1 CPU** overrides leaf quota 4: PASS.
- E29 cgroup-v2 parent quota **2 CPUs** overrides leaf quota 4: PASS.
- E29 cgroup-v1 remapped mount root `/parent`, process `/parent/child`, parent quota 2: PASS.
- Unlimited cgroup-v1 parent quota does not create an artificial limit: PASS.
- Reject suspicious `/../escape` cgroup path: PASS.
- Actual WSL `/proc/self/cgroup` + `mountinfo` resolver: PASS.
- With environment request `RUDY_BITNET_PARALLEL_CPU_BUDGET=4`: host effective budget = **4**.
- With the same request, but `taskset -c 0,1` (two logical CPUs): effective budget = **2**.
- Invalid explicit budget `invalid`: effective budget = **1** (serial).

The prior `tools/ai/bitnet_i2s_posix_e28_smoke.c` was recompiled against the updated scalar kernel; all deterministic I2_S packed matvec geometry, exact bitwise parity, 3 simultaneous clients × 5 projections, 1/2/4 helper limits, staged-output allocation and pthread creation failure checks PASS.

## Real Linux model E29 regression — post-fix binary

Rebuilt `/tmp/rudy-e28-linux-build/rudy_test` with GCC CMake Release target after updating Linux cgroup resolver; the model GGUF fixture resides on native Linux WSL ext4, not a missing Windows path.

| Suite index range | Observed status | Evidence |
|---|---|---|
| 1–222 | **222/222 PASS** | `docs/audits/2026-11-02-rudy-e29-linux-suites-1-222.json`, corresponding .log |
| 223 | **1/1 PASS**, full native BitNet GGUF suite without internal partition environment | `docs/audits/2026-11-02-rudy-e29-linux-full-suite-223.log` |
| 224–232 | **9/9 PASS**, real LFM3 official trace fixture present | `docs/audits/2026-11-02-rudy-e29-linux-suites-224-232-with-fixture.json`, corresponding .log |
| **Total** | **232/232 PASS in three processes** | `docs/audits/2026-11-02-rudy-e29-linux-232-suite-verified.json` |

The first tail 224–232 trial failed because the LFM3 official-trace test requires `RUDY_LFM3_GGUF_PATH`, while its default points to a Windows path. This was an external **test fixture configuration issue**, not a BitNet code failure. Re-running with the actual existing Linux model path `/tmp/rudy-e28-model-run/models/LFM3-1.7B-Q4_K_M.gguf` completed all nine including official trace, no code changes to the LFM3 test.

The #223 source log was copied from ephemeral `/tmp/rudy-e29-linux-full-suite-223.log` into the Rudy audit tree, and the independent verifier rerun against its persistent copy. It checks core model forward 30 layers, generation, EOS/reset, multi-turn rollback, detokenizer transactional failure and callback abort; exit code 0 and final suite success footer were observed.

## Real model parallel-vs-serial A/B on WSL

Real BitNet GGUF Hamlet prefill+two decodes, identical oracle, opt-in fullblock, sequence **serial → 4 worker → 4 worker → serial**:

| Mode | First run | Second run | Two-run mean |
|---|---:|---:|---:|
| Serial | 28.992 s | 27.905 s | **28.449 s** |
| Four-worker | 12.602 s | 11.901 s | **12.252 s** |
| Observed A/B speedup | | | **~2.32x** |

All four commands exit 0. Logs preserved in `docs/audits/rudy-e29-hamlet-ab-*.log`. Shared WSL host load is not isolated or pinned; numbers are workload-specific wall times and not general throughput guarantees.

## Open limits / E30 candidates

1. Read cgroup hierarchy correctly in real container variations with cgroup mount path escapes, nested namespace path remapping, and quota on grandparents. The current parser recognizes basic Linux v1/v2 mappings and may not decode all mountinfo escaped paths or cover unreadable permission-restricted mount cases.
2. A POSIX path reads proc and cgroup metadata each projection. Consider a bounded, invalidation-aware cached *detected quota* to control filesystem overhead, while retaining correct response to CPU quota/cpuset changes. Measure before optimizing.
3. Process-wide helper count is bounded, but active independent caller threads are not. Add scheduling/admission above matvec for multi-tenant fairness.
4. Perform an actual restricted Linux cgroup-v2 4-vCPU/8-GiB model run (InstaBox), with 1/2/4/8 concurrent tenants, RSS, throttling and p50/p95 latency, and controlled cold/warm model load.
5. Clean-tree CI, compiler diagnostics, sanitizers, cross-platform POSIX and Windows build regression. Do not flip the optimization to default-on before these gates.

**Outcome:** E29 resolver bug corrected, tested under synthetic nested cgroups and actual taskset effective affinity, real Linux BitNet GGUF PASS, 232/232 sharded registry PASS, default behavior serial and no production-certification claim.

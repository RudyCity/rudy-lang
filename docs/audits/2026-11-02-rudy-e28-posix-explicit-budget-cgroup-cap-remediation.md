# Rudy E28 quota-safe POSIX BitNet worker admission — follow-up audit

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`, branch master, HEAD observed `898c662`.
No new worktree, commit, push or reset.

## Existing implementation discovered

At the start of this work, `src/ai/native/cpu/scalar.c` already contained an E28 `pthread` backend under non-Windows compilation, process-wide atomic helper reservations, fail-atomic staging and join, and Linux cgroup-v1/v2 budget detection. The repository also already contained `tools/ai/bitnet_i2s_posix_e28_smoke.c`, `tools/ai/rudy_e28_wsl_full_bitnet_suite.sh` and previous Linux WSL2 real-model and suite reports. These were retained and independently checked rather than reimplemented or overwritten.

Prior Linux WSL2 reports observed:
- `docs/audits/2026-11-02-rudy-e28-linux-suites-1-222.json`: 222/222 PASS;
- `docs/audits/2026-11-02-rudy-e28-linux-full-suite-223.json`: full unpartitioned BitNet #223 PASS, 257 seconds, exit code 0;
- `docs/audits/2026-11-02-rudy-e28-linux-suites-224-232.json`: 9/9 PASS.
Those reports predate the budget fix below. **Do not represent them as post-fix 232-suite verification.**

## New quota cap correction

In `src/ai/native/cpu/scalar.c`, `bitnet_posix_cpu_budget()` previously returned an explicitly configured `RUDY_BITNET_PARALLEL_CPU_BUDGET=4` immediately without consulting online processor count or cgroup quota. This could defeat the host's cgroup-v1/v2 CPU quota check and oversubscribe a constrained container.

**Corrected:** manual budget is now only a request ceiling. The function still computes its online-CPU ceiling and reads Linux cgroup quota where available, then returns the lesser of requested and detected budget. An invalid explicitly configured value still falls back to caller-only serial.

This is intentionally conservative, but cgroup parsing is still incomplete for nested/non-root cgroup paths, cpuset and cgroup mounts. It is not a general scheduler. The 4-worker runtime flag remains experimental and opt-in; default matvec is unchanged.

## Tests executed after correction

1. Recompiled POSIX kernel smoke from current workspace using real GCC in Ubuntu WSL2:
   `gcc -std=c11 -O2 -pthread -DRUDY_BITNET_E28_FAULT_TEST -Iinclude tools/ai/bitnet_i2s_posix_e28_smoke.c src/ai/native/cpu/scalar.c -lm -o /tmp/rudy-bitnet-e28-updated`
   - Five deterministic I2_S geometry cases, serial/parity and 2/4 helper scheduling: PASS.
   - 1/2/4 CPU budget, peak helper limits, 3 simultaneous calling threads ×5 projections per case: PASS.
   - First/second pthread-create failure, stage allocation failure, unchanged output and released helper slots: PASS.
   - Bad explicit CPU setting fails closed to serial: PASS.
   - These are synthetic deterministic matrices, not production throughput.

2. Rebuilt Linux `rudy_test` successfully via `cmake --build /tmp/rudy-e28-linux-build --target rudy_test -j 4` against updated `src/ai/native/cpu/scalar.c`.

3. Re-ran the **real GGUF** Hamlet prefill+decode+top-token oracle subset with `RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32=1`, `RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32=4`, `RUDY_BITNET_PARALLEL_CPU_BUDGET=4`. Result: `[R8-E25] PASS forward subset=hamlet prefill+decode+oracle`, Rudy test success footer, process exit 0. Log: WSL `/tmp/rudy-e28-quota-fix-hamlet.log`.

4. `git diff --check -- src/ai/native/cpu/scalar.c`: PASS.

## Remaining release gates

- Repeat **full 232-suite regression on this exact post-fix Linux binary**; previously recorded WSL 232-suite results were from before this change.
- Test budget selection using a *genuine* restricted cgroup path with an explicit value greater than quota, for example 4 requested versus 2 effective vCPU, not only a synthetic 1/2/4 setting. Measure peak threads and CPU throttling.
- Honor nested cgroup mount paths and cpuset / effective CPU masks, including cgroup-v1 and cgroup-v2 hybrid configurations. Consider reading `/proc/self/cgroup` and mountinfo for exact container paths; fail conservatively when unknown.
- Test performance, p95 latency, RSS, multi-tenant fairness and native 4-vCPU/8-GiB InstaBox deployment. WSL smoke is not production resource certification.
- Retain serial path as the default until cross-platform CI, resource fairness and controlled production-equivalent A/B are complete.

**Disposition:** POSIX backend existed and was tested; a real CPU quota override hazard was corrected and verified with Linux C11 kernel and actual GGUF smoke. Production/Instabox certification is still pending.

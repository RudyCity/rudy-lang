# Rudy Lang R8-E13 — cgroup v1 and Linux Affinity-Aware CPU Worker Policy

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>`, branch `master`, direct edits; no new worktree.
Scope: LFM3 native CPU matvec/sampling worker policy hardening, **not** generic Python compatibility or inference-weight changes.

## Design and implemented work

R8-E12 used cgroup v2 `cpu.max` / `cpuset.cpus.effective` and `sysconf(_SC_NPROCESSORS_ONLN)` to choose up to four workers by default. This is insufficient on cgroup v1 containers and on Linux hosts that do not expose the cgroup filesystem.

R8-E13 introduces in `include/rudy/ai/native/cpu/lfm3_worker_policy.h`:

1. Strict, bounded cgroup v1 CFS quota-period parser (`cpu.cfs_quota_us` and `cpu.cfs_period_us`). Quota `-1` denotes unlimited; fractional quotas floor to one logical worker. Overflow, zero, malformed text, and partial input are rejected conservatively.
2. Read common CPU v1 mount locations `/sys/fs/cgroup/cpu` and `/sys/fs/cgroup/cpu,cpuacct`, applying their quota only when available; unreadable/malformed present v1 quota returns a safe serial default.
3. Read `Cpus_allowed_list` from `/proc/self/status`, combine the actual process/thread affinity with host CPU count and visible cgroup limits. This handles Linux/WSL where the container's cgroup filesystem is hidden. Only the most restrictive known limit determines the default; 1–4 workers.
4. Preserve POSIX `pthread_once` immutable per-translation-unit snapshot: no repeated cgroup/proc filesystem I/O on the matvec hot path. Runtime quota changes require a restart or a future explicit reconfiguration API.
5. Extend `tools/ai/lfm3_cpu_worker_policy_smoke.c` with 16 v1 CFS quota-period cases (valid/unlimited/malformed/overflow) and a live `/proc/self/status` allowed-CPU probe.
6. Extend `tools/ai/lfm3_posix_real_model_smoke.c` to call real `rudy_lfm3_greedy_top1` under the detected default worker policy in addition to explicit 1/2/4/8 controls.

## Verification completed

- GCC Ubuntu/WSL, `-Wall -Wextra -Werror -fsanitize=address,undefined` cgroup parser test: PASS (18 cgroup v2 quota + 19 cpuset + 16 cgroup v1 quota cases).
- POSIX 1/2/4/8 matvec row parity and 128K vocabulary greedy argmax with injected failure/output atomicity: PASS.
- Real Linux scheduler affinity via `taskset -c 0`, `taskset -c 0,1`, `taskset -c 0-3`: respectively picked defaults of **1, 2 and 4** workers. Unlike parser-only simulations, these use the Linux kernel's actual affinity restriction.
- `/proc/self/status` in the development WSL host showed 0–15 allowed CPUs; `cpu.max` and v1 cgroup CPU quota files were absent.
- Independent proof of a cgroup v1 quota on an actual Instabox deployment remains **PENDING**; mount-path variants, parent cgroup limits, cgroup v2 ancestor delegation and process-wide fair scheduling are also pending.
- WSL whole-GGUF `-Werror` build hit an existing `lfm3_attention.c` warning (`type-limits`) unrelated to this policy; strict `-Werror` syntax checks on the **changed** worker policy/matvec/sampling files separately PASS.
- A whole-GGUF test under `taskset -c 0,1` was started from this session but exhibited severe WSL/host contention (elapsed over six minutes, very little CPU time). It was deliberately stopped by sending SIGTERM to that test process. **This run is INCONCLUSIVE, not PASS and not a valid benchmark.** Earlier independent real GGUF native math 1/2/4/8 sampling parity from R8-E12 remains valid, but it does not certify this new default policy under container quotas.

## Constraints

Explicit `*_workers(..., 1..8)` calls and `RUDY_LFM3_MATVEC_WORKERS` override can exceed CPU quota; the tenant scheduler must control them. No automatic process-wide multi-session resource fairness, K/V memory compression, 256K serving, or production throughput claim. This change is separate from running CPython 3.15.2 agent work; do not stage, stash, reset or delete unrelated files.

No commit or push requested for this round.

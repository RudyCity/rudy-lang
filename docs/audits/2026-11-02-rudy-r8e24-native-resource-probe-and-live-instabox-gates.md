# Rudy Lang R8-E24 — Native CPU / Memory Benchmark and Instabox Gate

Date: 2026-11-02 (Asia/Jakarta)
Canonical workspace: <REPO>, branch master.
**Verdict: LOCAL NATIVE BENCHMARK + PORTABLE PROBE IMPLEMENTATION PASS; NEW LIVE INSTABOX CERTIFICATION PENDING; OVERALL PRODUCTION NO-GO.**

## 1. Scope and evidence integrity

Only first-party Rudy native LFM3/BitNet executables were used. Neither Ollama, llama.cpp, vLLM nor PyTorch/Transformers were used to run inference. The prior R8-E23 native regression independently certified 232/232 test suites from one executable SHA. No source tree cleaning, worktrees, service restarts, or broad staging/commits occurred in this milestone.

The existing Chrome CDP target list for this session had only a local 3D video, downloads and a new tab, **not an authenticated Instabox dashboard/terminal**. Therefore no NEW target-host command, memory readback, CPU throttling readback or live tenant request was performed. All current Windows and WSL observations below are explicitly NON-Instabox.

## 2. New portable Linux/cgroup resource probe

Implemented:
- `tools/ai/rudy_r8e24_linux_resource_probe.py`: launches an explicitly supplied existing Rudy native executable with resource limits and strong exit/expected-result gating; records immutable executable SHA-256 and optionally authentic model SHA-256, wall-clock waves, process sampled RSS and VmHWM, cgroup CPU quota/throttling and memory current/peak/events; publishes logs/JSON. Bounded concurrency 1/2/4 and repetitions 1..30.
- Both cgroup **v2** (`cpu.max`, `cpu.stat`, `memory.max/current/peak/events`) and common cgroup **v1** (`cpu.cfs_quota_us`, `cpu.cfs_period_us`, `cpu.stat`, `memory.limit/usage/max_usage_in_bytes`, `memory.failcnt`, `memory.oom_control`) are supported. Missing/unlimited quota is **not** represented as a genuine 4-vCPU/8-GiB reservation. Cgroup-v1 throttled_time is nanoseconds; v2 throttled_usec is microseconds.
- Strict target mode `--require-4vcpu-8gib` validates the **actual** `/sys/fs/cgroup` mount, refusing synthetic fixtures, absent limits and incorrect 4-vCPU/8-GiB quota. Preflight also checks both host available RAM and quota remaining before launching.
- Optional local-loopback `--health-url` refuses non-loopback requests, HTTP redirects and non-200 health responses; no production port is opened. Cgroup OOM/oom_kill/max-event increments reject a wave. Optional `--nice-level` only lowers priority (0..19). Child process-groups are killed only if their OWN bounded probe times out, never another service.
- Optional `--expected-first-id 24359 --expected-result-count 2` checks EVERY real Rudy RESULT line for correct Q6 oracle greedy output, not just a generic process exit.
- `tools/ai/instabox-probes/r8e24_q6_native_live_gate.sh`: safe target-host wrapper for existing official Q6 GGUF, actual health port 8080, 2 CPU matvec workers, nice 12, memory floor 3000 MiB, default 1 process/1 repetition, 2 synthetic tenants, original model checksum and expected first token. Does not start services, install packages, download weights, create remote instances/worktrees, or change another host's running state. **NOT EXECUTED on Instabox in this turn.**

Unit/integration verification:
- `tools/ai/test_rudy_r8e24_linux_resource_probe.py` **11/11 PASS** on Ubuntu/WSL: synthetic v1/v2 quota fixtures, CPU throttling fields, memory/oom data, strict 4vCPU/8GiB detection, missing/unlimited fail-close, refusal of external health URLs, required per-result first token ID.
- `bash -n tools/ai/instabox-probes/r8e24_q6_native_live_gate.sh` PASS.
- Built first-party Rudy POSIX persistent queue from current code and ran `tools/ai/lfm3_persistent_queue_contract.py`: fair round-robin, repeated FLUSH, 10 negative admissions and deadline input validation PASS.
- Linux/WSL no-model two native Rudy subprocesses × 2 waves with nice=12: **4/4 PASS**. Source manifest `docs/audits/2026-11-02-rudy-r8e24-wsl-native-2process-nice12.json`; no official model loaded, no model inference or Instabox claim. The WSL host lacks accessible cgroup quota files so `cgroup_quotas_observed=false`; strict target qualification would fail closed.

## 3. Native Q4_K_M original GGUF local Windows measurements

First-party executable: `build/r8e23_diagnostics/Release/rudy_test.exe`, same native executable used for R8-E23's 232/232 full suite on prior evidence. Official full 1,099,627,808-byte Q4_K_M GGUF at `<MODELS>\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf`. **Model SHA-256 verified during BOTH runs** against official SHA `3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4`.

Windows 11 host, four logical CPUs via affinity (NOT a 4-vCPU container), 2 native matvec workers, 12-token original prompt, 3 subprocess repetitions for each scenario. All six runs exited 0 with first-party native profile markers and suite success. Time values are **exploratory medians of 3**, not release-valid p95.

| Workload | Median total process wall | Median prefill | Median sample | Median decode | Median sampled process RSS |
|---|---:|---:|---:|---:|---:|
| 12 input + 1 generated | **21.111 s** | 17.987 s | 0.325 s | 1.535 s | 1106.125 MiB |
| 12 input + 8 generated | **33.881 s** | 17.542 s | 2.515 s | 12.393 s | 1106.156 MiB |

8-token **incremental generation** measured from sampled phases: 8 / (12.393 + 2.515) seconds = approximately **0.537 generated tokens/s**, excluding prefill, startup, and tokenizer/model bind; this is only a scope-specific estimate, not a deployed continuous server rate. Time to first visible token and HTTP latency are NOT directly measured by the current test harness. The F0 script marks `p95_release_eligible=false` because n=3.

Raw evidence:
- `docs/audits/2026-11-02-rudy-r8e24-local-q4-4cpu-3run.json`
- `docs/audits/2026-11-02-rudy-r8e24-local-q4-4cpu-8token-3run.json`

## 4. Prior real Instabox evidence already in repository — historical, not rerun

Real host `smart-seller-vision-01` Linux, 4 vCPU / 8 GiB, existing shared Smart Seller LFM3-VL-2B service; source revision for an earlier live smoke is `39061c9`, which differs from current local `898c662` executable lineage. Original official Q6_K GGUF 1,427,638,304 bytes, SHA `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`. See existing audits:
- `docs/audits/2026-11-02-rudy-lfm3-q6-live-instabox-4vcpu-benchmark.md`: actual native 21-prompt+1-token ~28.32 s / ~1411 MiB with 2 workers, 8 generated tokens ~37.63 s; early smoke.
- `docs/audits/2026-11-02-rudy-lfm3-instabox-avx2-workers-concurrency-p95.md`: 4-worker AVX2, 10/10 process samples PASS; exploratory p50 **10.1025 s**, interpolated p95 **10.47305 s** for 21 input + 1 output, native process RSS median ~1411.77 MiB, health 200. Two concurrent Rudy processes with two workers each both PASS ~19.3 s, ~1412 MiB process RSS each. These are **not** live HTTP p95 nor 30+ release-grade samples.
- `docs/audits/2026-11-02-rudy-instabox-q6-persistent-queue-reuse-isolation-pilot.md`: real official model retained in memory across four queued synthetic tenant requests, one model load, ~1421.49 MiB process RSS, bounded fair queue CLI only. Not an authenticated production service.

Do **not** compare Windows Q4/2-worker sample medians with Linux Instabox Q6/4-worker AVX2 results as a controlled A/B performance improvement.

## 5. Mandatory open production gates

1. **Live R8-E24 re-run on existing Instabox** with current Rudy source/binary, actual cgroup v1/v2 quota readback and health/OOM monitoring. The existing Chrome CDP session today had no Instabox dashboard/terminal tab. The new wrapper is prepared but not run.
2. Capture at least 30 carefully controlled warm/cold or named warm-like repeated target-host runs; report sample p50/p95 with service health/API impact and full container RSS; 1,2,4 concurrent sessions with bounded worker admission, request deadlines and fairness. Health 200 alone does not prove tenant API p95.
3. True cold-cache runs must explicitly control page cache and avoid disrupting shared services; do not call host cache-warm runs 'cold'.
4. FP16 streaming/256K real-context official independent BF16/PyTorch multilingual quality, multi-session isolation, and production serving authentication remain pending.
5. First-party Rudy is the ONLY inference runtime in this deliverable; PyTorch may serve as an offline independent oracle for separate E25 gates. **Production release overall NO-GO**, despite local R8-E23 232/232 PASS.

No unrelated Python 3.15.2 files, production services, worktrees, credentials, or model weights were changed or staged. No commit/push performed.

# Rudy Lang — Live Instabox Q6_K deployment smoke and CPU baseline

**Date:** 2026-11-02 (Asia/Jakarta)
**Source revision:** `39061c9` on `master`, Rudy Lang
**Host:** existing Instabox `smart-seller-vision-01`, Linux, 4 vCPU, 8 GiB RAM, 20 GiB disk
**Verdict:** **PASS for bounded CPU inference smoke (1 and 8 generated tokens) in real Instabox; not a production/SLO certification.**

## Safety and isolation

The test reused an existing Instabox machine accessed through the already-authenticated dashboard Chrome CDP terminal. No new machine or repository worktree was created. The existing Smart Seller LFM3-VL-2B llama service was left running. Its local HTTP `/health` returned **200 after both benchmarks**; a health response does not prove absence of temporary contention.

A separate directory was used:

`/data/workspace/rudy-lfm3-r8e12-20261102/`

The scoped `rudy_lfm3_smoke` executable was compiled on this Linux instance with GCC using the original Rudy C native LFM3 source from commit `39061c9`. It does not expose a new HTTP port or install a system service.

Authentic `LiquidAI/LFM3-1.7B-GGUF` file `LFM3-1.7B-Q6_K.gguf` was downloaded **on the machine itself**, not transferred from Windows. The completed 1,427,638,304-byte model passed `sha256sum -c` against official model-tree LFS SHA256:

`54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`

Model tensor census at load: **Q4_K=0, Q6_K=154, Q8_0=0**. Rudy accepted the 21-token input, completed forward-cache admission, and generated token ID **24359**, matching the first greedy choice from the genuine official BF16 model on the same Indonesian math prompt in R8-E12.

## Measurement conditions and results

- User prompt: `Berapa hasil 12 dikali 7?`, rendered through the actual matching LiquidAI chat prompt tokenizer (21 input IDs).
- Native CPU-only Rudy, official Q6_K GGUF.
- `RUDY_LFM3_MATVEC_WORKERS=2`, `nice -n 10`, 240-second outer timeout.
- End-to-end process tests executed individually, not concurrently.
- Wall times reported from the binary's monotonic clock; peak RSS from Linux `getrusage(RUSAGE_SELF).ru_maxrss`.
- Both exit status files contain **0**; baseline first-token ID **24359**.

| Single-run workload | Measured inference wall time | Peak process RSS | Exit |
|---|---:|---:|---:|
| 21 input + 1 greedy token | approximately **28.32 s** | approximately **1,411 MiB** | 0 |
| 21 input + 8 greedy tokens | approximately **37.63 s** | approximately **1,412 MiB** | 0 |

The 8-token result is a capped greedy output sample, not necessarily an EOS-complete natural-language answer. The service was not reconfigured or restarted.

Local benchmark logs on Instabox:

- `/data/workspace/rudy-lfm3-r8e12-20261102/q6_benchmark.log`
- `/data/workspace/rudy-lfm3-r8e12-20261102/q6_benchmark.exit`
- `/data/workspace/rudy-lfm3-r8e12-20261102/q6_benchmark_8tokens.log`
- `/data/workspace/rudy-lfm3-r8e12-20261102/q6_benchmark_8tokens.exit`

## Safe reproduction

From a terminal in the existing Instabox machine:

```bash
cd /data/workspace/rudy-lfm3-r8e12-20261102
echo '54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6  LFM3-1.7B-Q6_K.gguf' | sha256sum -c -
RUDY_LFM3_MATVEC_WORKERS=2 nice -n 10 timeout 240 \
  ./rudy_lfm3_smoke ./LFM3-1.7B-Q6_K.gguf 8
```

This deliberately does not create any deployment daemon, systemd unit, automatic restart, or port listener. Do not run multiple simultaneous probes on a shared Smart Seller host before measuring service latency.

## Explicit limits / next gates

These are **two individual** warm-ish host observations on an already active shared instance, without controlled cold-cache, variable-length prompts, multi-session concurrency, repeated p50/p95, or multi-hour reliability. The file-backed model occupies approximately 1.43 GB on disk; peak native process RSS near 1.4 GiB does not include the separate Smart Seller service, OS overhead or total committed/cgroup memory. CPU quotas and service contention were not quantified.

For a deployment certification, implement bounded reusable session APIs, full EOS/generation checks on diverse prompts, timed CPU/memory sweeps with repetitions and warm/cold splits, ongoing LFM3-VL service latency observations, and CPU/RAM admission under 2+ simultaneous tenants. Commercial deployment remains subject to the LFM Open License v1.0 terms.

**Workspace boundaries:** Do not commit model weights or Instabox SSH/session credentials. No production server stop/restart, new instance, worktree, reset or push was performed.

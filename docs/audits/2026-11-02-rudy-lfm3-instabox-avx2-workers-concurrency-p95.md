# Rudy Lang — Live Instabox Q6_K AVX2, worker scaling and concurrency audit

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang, branch master
Machine: existing smart-seller-vision-01 Linux Instabox, 4 vCPU, 8 GiB RAM.
Verdict: SCOPED PASS — POSIX AVX2 correctness, bounded worker benchmark, n=10 sample p50/p95, and 2 simultaneous native requests. Production multi-tenant service remains NO-GO.

## Source, model and isolation

Reused the existing authenticated Instabox browser terminal and separate working directory /data/workspace/rudy-lfm3-r8e12-20261102. Did not stop or restart the Smart Seller LFM3-VL-2B service, create a new instance/worktree, or change a production port.

Authentic official LiquidAI LFM3-1.7B-Q6_K GGUF: 1,427,638,304 bytes; SHA256 54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6 verified against the original Hugging Face LFS OID. Rudy accepted Q6_K tensor census 154 + F32 census 133 and the 21-token official Indonesian prompt Berapa hasil 12 dikali 7?. Native greedy first-token ID 24359 matches the authentic official BF16 checkpoint's choice from the earlier independent research.

## CPU implementation

src/ai/native/cpu/lfm3_qk_avx2.c now supports real GCC/Clang POSIX x86 AVX2 dot-product via per-function target("avx2"), runtime CPU/OS support test __builtin_cpu_supports("avx2") following __builtin_cpu_init(), and atomic once caching. The existing Windows/MSVC AVX2 code and binary F64 dot math remain unchanged. RUDY_LFM3_DISABLE_AVX2=1 explicitly forces scalar fallback, and unsupported CPU builds retain scalar fallback without globally compiling -mavx2.

Linux compilation GCC -O3 -Wall -Wextra -Werror succeeded. tools/ai/lfm3_posix_avx2_probe.c confirmed CPU support, independent F64 dot parity and disabled fallback on real Instabox. The same native 24-layer Q6_K executable generated identical eight greedy token IDs on AVX2 and scalar paths. A new Linux binary rudy_lfm3_smoke_avx2 was built separately; previous scalar-only rudy_lfm3_smoke was retained as baseline.

On Windows, an isolated MSVC Release rudy_test binary rebuilt and the focused Native LFM3 model, forward, generate and sampling suites each reported PASS. The combined connector invocation did not return a definitive wrapper exit code despite all four PASS lines; do not represent this as fresh 232-suite certification. The full 232-suite was independently verified on an earlier revision.

## Direct real Instabox measurements

Every process ran CPU-only, a 21-token prefilling prompt, one greedy output token, with source outputs and getrusage Linux process peak RSS. All recorded first output tokens were ID 24359.

1. Legacy scalar-only Linux binary worker comparison (3 sequential runs each, nice=12):
- 2 workers: observed 28.566, 29.553, 30.118 seconds, sample median 29.553 seconds.
- 4 workers: observed 16.172, 15.407, 15.084 seconds, sample median 15.407 seconds.
- About 1,412 MiB process peak RSS. Three samples are not reliable p95 estimates.
- Evidence: opt_runs.csv, opt_stats.json, opt_summary.txt, opt_w*.log on Instabox.

2. Same optimized binary 4-worker scalar versus AVX2 AB comparison, in order scalar, AVX2, AVX2, scalar:
- Two samples per mode, scalar median approximately 14.97 seconds; AVX2 median approximately 10.18 seconds.
- Around 32% lower observed median latency for one particular 21-input/one-output benchmark, not a guaranteed model-wide speedup.
- Eight greedy generated token IDs in both modes were identical. Evidence: avx2_ab.csv, avx2_ab_stats.json, avx2_ab.status, avx2_8tokens_scalar.log and avx2_8tokens_avx2.log on Instabox.

3. Optimized AVX2 four-worker repeated 21-input/one-output benchmark:
- Ten separate sequential process executions, each nice=12 with available-memory and service-health checks before and after.
- 10/10 PASS. Sample p50 inference 10.1025 seconds; p95 via linear interpolation 10.47305 seconds.
- Median peak process RSS approximately 1,411.77 MiB.
- All sampled local Smart Seller HTTP /health checks 200, maximum observed health response time approximately 0.0064 seconds.
- These are ten local process samples on a busy machine with noncontrolled file cache; NOT actual HTTP serving p95, not a statistically reliable production p95.
- Evidence: avx2_n10.csv, avx2_n10_stats.json, avx2_n10.status and ten avx2_n10_*.log files on Instabox.

4. Two concurrently running Rudy processes:
- Each Q6_K AVX2 process used 2 workers, nice=15, bounded 120s, separate model mapping and native cache.
- Both exited 0, output ID 24359, inference times approximately 19.3 seconds each; peak process RSS approximately 1,412 MiB each.
- Smart Seller HTTP /health remained 200 during and after the run.
- Independent processes prove basic two-request execution, not tenant fairness or production queue safety.
- Evidence: conc_a.log, conc_a.exit, conc_b.log, conc_b.exit on Instabox.

## Recommendation and limitations

Use worker=2 as conservative initial setting when sharing the four vCPUs with live Smart Seller, even though isolated first-token throughput is better with four workers. A dedicated isolated Rudy service with CPU admission and traffic-aware worker policy can consider four. The best observed AVX2 p50 ~10.1s is not a satisfactory interactive serving SLA for most customer-facing workloads.

For production: add persistent model mapping and real session reuse, bounded per-tenant queue/fair scheduling and cancellation, repeated multi-turn EOS correctness, cgroup quotas, 2-8 concurrent request stress, explicit API latency impact measurements, 30+ warm/cold repeats, and OOM/memory pressure tests. Verify the original model's LFM Open License v1.0 terms before commercial deployment.

No large weights, SSH credentials, model files or browser state are staged. Executed probe scripts preserved in tools/ai/instabox-probes for reproducibility. No new worktree, reset, unrelated Python 3.15.2/FP16-KV edits or Git push.

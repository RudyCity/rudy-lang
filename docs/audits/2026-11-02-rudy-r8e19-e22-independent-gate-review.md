# Rudy Lang R8-E19–E22 Independent Gate Review (2026-11-02)

Workspace: <REPO>; branch master. This document evaluates existing artifacts WITHOUT rebranding an incomplete test as a production certification.

## R8-E19: local performance data — PARTIAL PASS, Instabox gate NO-GO

Source: `docs/audits/2026-11-02-rudy-e19-local-f0.json`.
- Current artifact is a **Windows 11 local** experiment with 4-logical-CPU affinity, 2 workers, 1 generated token and 2 samples. It is *not* an Instabox container measurement.
- Example actual first run: wall 21,160.696 ms; tokenizer load 124.575 ms; model bind 671.419 ms; 12-token prefill 17,841.397 ms; decoding 1 token 1,646.797 ms; sampled peak working set / RSS 1,132.719 MiB. Values are one development-host run under shared contention and do not establish stable p50/p95 or tokens/s.
- Full model integrity SHA-256 was **not reverified** in this particular experiment (`sha256_checked_this_run=false`). Source JSON says NO-GO until official parity and Instabox.
- The existing `tools/ai/test_lfm3_f0_profile_benchmark.py` 7 parser tests passed in this review.

## R8-E20: numerical quality — PARTIAL PASS, independent long-prompt oracle NO-GO

Available prior audits `r8e15b`, `r8e17`, `r8e18`: real LFM3-1.7B Q4_K_M FP32 vs experimental FP16 streaming on one synthetic 32-token sequence. 11/11 selected full-vocabulary top-1 checkpoints match; worst observed final normalized vector delta 0.142930448. Scope does **not** cover diverse natural prompts, full official LiquidAI PyTorch/BF16 32-token logits, or Q6/Q8/long-context inference. FP32 remains default; do not silently promote FP16/streaming.

## R8-E21: scheduler/fairness — NOT CERTIFIED

Native CPU worker policy has cgroup/affinity handling tests and experimental persistent queue artifacts. This review did not establish a passing multi-session fairness/stress/cgroup OOM matrix, verified 4-vCPU Instabox quota, or multiple-session p95/peak RSS. Session ownership, rollback and bounded KV allocation have passed scoped tests in earlier R8-E14–E18 audits. That is not a server-concurrency certification.

## R8-E22: suite certification — INCOMPLETE

Existing files:
- `docs/audits/2026-11-02-rudy-e22-full-suite.json`: TIMEOUT after 180.36s; 223 suites executed, 222 marked passed, no explicit failed suite names, **no final suite summary**. Do not treat as passing.
- `docs/audits/2026-11-02-rudy-e22-native-inference-suite.json`: timed out after 340.328s, suite 223 attempted, no final PASS.
- `docs/audits/2026-11-02-rudy-e22-tail-suites.json`: suites 224–232 **9/9 PASS** but on a frozen local executable, not a clean-source full 232-suite CI matrix.
- Crucially, source tree is concurrently modified/untracked by Python 3.15.2 and native contributors; do NOT blanket stage, clean or commit unrelated files to fabricate a green CI state.

## Prioritized corrective actions and mandatory evidence

1. Produce a **clean, reproducible test binary** from an isolated source snapshot (with explicit source SHA and manifest), without resetting or overwriting other contributors' work. Rerun suite 223 with sufficiently bounded diagnostics / test process isolation, investigate it before asserting 232/232.
2. Add independent official BF16/PyTorch per-layer/logit oracle tests on a natural ID/EN prompt corpus, with fixed seeds, accepted tolerances, multiple Q4/Q6/Q8 GGUF models, and 32/256-token scenarios.
3. In a real Instabox **4 vCPU / 8 GiB** container, record cgroup limits and CPU throttling, model SHA, worker count, 10+ repeated cold/warm TTFT and tok/s runs, peak RSS and memory.events, 1/2/4 simultaneous sessions, timeout/OOM/rollback and p50/p95. Avoid invented Instabox figures.
4. Validate cancellation/fault-injected KV allocation, budget enforcement across all sessions and no cross-session cache corruption. Define explicit GO/NO-GO thresholds.
5. Only after those independent gates pass, selectively commit native Rudy paths and run release CI; until then **production NO-GO** and FP32 as default.

## Evidence integrity

This report was authored from directly inspected workspace JSON, scoped test results and current Git status on 2026-11-02. It does **not** certify total 232 suite completion, production use, or Instabox deployment.

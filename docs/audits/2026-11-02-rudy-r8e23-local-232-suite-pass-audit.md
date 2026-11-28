# Rudy Lang R8-E23 — Local 232/232 Native Regression Verification

Date: 2026-11-02 (Asia/Jakarta)
Workspace: <REPO>, branch master.
Source HEAD at final verification: 898c662.
**Verdict: LOCAL REGRESSION GATE PASS — 232/232 first-party Rudy suites.**
**This is not a production deployment/Instabox or clean-source certification.**

## Resolution of suite 223 timeout

The previously inconclusive suite index 223 is testNativeInferenceSuite, a CPU-heavy *native BitNet* b1.58 GGUF test (30-layer forward, F32/I8_S parity, real R5 generation, callback abort, detokenizer error handling, bounded buffers, rollback). The short 180–340-second timeouts were inadequate.

New trace in dedicated Windows MSVC Release diagnostic executable:
- 30-layer BitNet forward phase starts 36.065 process CPU seconds
- R5 generation starts 158.351 CPU seconds
- High-level generation starts 294.249 CPU seconds
- Truncation/short buffer checks start 338.623 CPU seconds
- Detokenizer negative checks start 512.725 CPU seconds
- Transactional callback abort starts 588.059 CPU seconds
- Output-capacity overflow checks start 711.300 CPU seconds
- ALL assertions PASS and suite finishes at 752.508 process CPU seconds, with total process elapsed ~752.922 seconds

**No tests were skipped or their assertions weakened.** This resolves the observed runner timeout as an insufficient deadline for this workload, not an established deadlock.

## Verified same-binary evidence

One dedicated native Windows MSVC Rudy binary was used for all tests:
- Path: build/r8e23_diagnostics/Release/rudy_test.exe
- Executable SHA256: 5a963a746274e75bf5ba080d0d580611b30a7ea7ad5aa81a09f0efc11c5aa3e8
- Registry from binary --list: 232 suites.

| Run | Suite indices | Passed | Total elapsed across individual processes |
|---|---:|---:|---:|
| First group | 1–222 | 222/222 | 224.12 seconds |
| Heavy native inference | 223 | 1/1 | 752.92 seconds |
| Last group | 224–232 | 9/9 | 196.16 seconds |
| **Total** | **1–232** | **232/232** | **1173.20 seconds** |

These times are sums of per-suite subprocess durations, NOT a monolithic single-process benchmark.

The evidence combiner independently verified each suite's first-party exit code 0, exact PASS marker, full success summary, same executable SHA256, uniqueness and complete coverage. No missing/duplicate suites.

Canonical output:
- docs/audits/2026-11-02-rudy-r8e23-full-232-certified.json

Per-group primary evidence and individual per-suite logs:
- docs/audits/2026-11-02-rudy-r8e23-first222.json (222)
- docs/audits/2026-11-02-rudy-r8e23-suite223-long.json (1)
- docs/audits/2026-11-02-rudy-r8e23-last9.json (9)
- Each JSON file's sibling -logs directory contains individual full suite logs.

Tail suites with real GGUF models also PASS, including native LFM3 full 24-layer forward (105.344 s), generation (24.593 s), and official trace (25.203 s).

## Code and independent guardrails

- tools/ai/rudy_r8e23_suite_runner.py: first-party isolated test runner, timeouts by suite, hash validation, log capture and strict exit-0/summary PASS, optional trace, safe resume with full log/SHA revalidation.
- tools/ai/rudy_r8e23_combine_manifests.py: accepts only same-SHA first-party test registry with no duplicates/missing suites and all independently verified PASS logs.
- tools/ai/test_rudy_r8e23_suite_runner.py + tools/ai/test_rudy_r8e23_combine_manifests.py: 12/12 focused unit tests PASS, including falsified/partial log rejection, hash mismatch, duplicates, timeout.
- tests/test_suite_native_inference.c + tests/test_native_bitnet_generation.c: opt-in CPU tracing of heavy tests; no assertion and no coverage changes.
- A separate build/r8e23_diagnostics directory was used because another native Rudy process held the main executable lock. No new Git worktree, no unrelated process killed.

## Remaining release gates

1. A clean pinned **source** build and independent CI replay should confirm this same regression pass without concurrent dirty workspace changes. The 232/232 evidence is from one executable SHA, not a clean tree or a single-process run.
2. Real Instabox 4-vCPU/8-GiB end-to-end inference p50/p95, peak RSS, cgroup memory/CPU throttling, multi-session fairness and error isolation remain unproven.
3. Independent official BF16/PyTorch long-prompt quality/quantization oracle and genuine 256K full-context inference remain unproven.
4. Therefore **R8-E23 local regression is PASS, but overall production release is still NO-GO**. FP32 is the default; paged FP16 and streaming-softmax remain opt-in.
5. No commit/push in this turn. Other agents' Python 3.15.2 work was not staged, reset or overwritten.

## Reproduction

From the repo root use first-party Rudy binary and these commands:

python tools/ai/rudy_r8e23_suite_runner.py --binary build/r8e23_diagnostics/Release/rudy_test.exe --start 1 --end 222 --timeout 300 --output docs/audits/new-first222.json

python tools/ai/rudy_r8e23_suite_runner.py --binary build/r8e23_diagnostics/Release/rudy_test.exe --suite testNativeInferenceSuite --timeout 900 --trace-native --output docs/audits/new-suite223.json

python tools/ai/rudy_r8e23_suite_runner.py --binary build/r8e23_diagnostics/Release/rudy_test.exe --start 224 --end 232 --timeout 300 --output docs/audits/new-tail.json

python tools/ai/rudy_r8e23_combine_manifests.py --binary build/r8e23_diagnostics/Release/rudy_test.exe --manifest docs/audits/new-first222.json --manifest docs/audits/new-suite223.json --manifest docs/audits/new-tail.json --output docs/audits/new-232-verification.json

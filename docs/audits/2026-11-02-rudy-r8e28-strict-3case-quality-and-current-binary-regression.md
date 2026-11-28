# Rudy Lang R8-E28 — Strict BF16 Reference, Three-Case Q6 Quality Gate and Updated Native Regression

Date: 2026-11-02 (Asia/Jakarta). Canonical workspace: <REPO>, master. First-party native Rudy LFM3 only.
Verdict: **SCOPED Q6 QUALITY PASS (3 exact prompts / 19 original BF16 greedy tokens)**. Overall production release: **NO-GO**.

## Remediation implemented

The earlier Q6 quality launcher trusted a checkpoint SHA text field inside an independently generated BF16 reference JSON, without checking the entire original reference file. It also accepted matching short native prefixes as PASS even when the independent BF16 trace contained more tokens. These weaknesses could lead to an unjustified model-quality certificate.

- Updated tools/ai/lfm3_quality_preset.py to enforce a full SHA256 allowlist of original official BF16 reference JSON byte streams; require the original LiquidAI pretrained 3,457,635,448-byte BF16 model with re-computed complete SHA256; require exact case and EOS-policy identity; and require complete reference-generated-token matching by default. An explicit --allow-short-prefix flag is diagnostics-only.
- The model itself remains unmodified. Quality = official original Q6_K; compact = Q4_K_M; maximum = Q8_0. All three variants have pinned original GGUF SHA256 checks, and generated outputs come from native Rudy 24-layer C inferencing, not PyTorch serving or logit overrides.
- New tools/ai/lfm3_r8e28_quality_certify.py re-verifies the original Q6 model SHA256, native executable SHA256, official actual BF16 checkpoint, exact BF16 reference files, every native output JSON, and matching successful native test-suite logs. Requires all three cases and rejects partial, duplicate/mismatching or tampered evidence.
- tools/ai/test_lfm3_quality_preset.py: 16/16 tests PASS including tampered reference, wrong EOS policy, partial prefix and unknown unpinned case. tools/ai/test_lfm3_r8e28_quality_certify.py: 11/11 PASS including false suite PASS, wrong source binary/model hash, wrong tokens and short reference. tools/ai/test_lfm3_quality_queue.py: 6/6 PASS.

## Scoped Q6 official BF16 comparisons, same current Rudy MSVC Release executable

Executable: build/r8e27_quality/Release/rudy_test.exe, SHA256 prefix 003b9b88ae1b68ff. First-party 24-layer real model forward. All sources original and SHA checked.

| Prompt | Native model | Independent official BF16 match | Evidence |
|---|---|---:|---|
| Indonesian math, 21 prompt tokens | Q6_K quality | 8/8 tokens | docs/audits/2026-11-02-rudy-r8e27-quality-q6-current-bf16-parity.json |
| English Hi, 12 prompt tokens | Q6_K, stop-on-EOS | 10/10 including EOS 124900 | docs/audits/2026-11-02-rudy-r8e28-q6-hi-eos-current-bf16-parity.json |
| Indonesian system instruction + emoji, 33 prompt tokens | Q6_K | 1/1 token | docs/audits/2026-11-02-rudy-r8e28-q6-utf8-current-bf16-parity.json |

Canonical independent verification: docs/audits/2026-11-02-rudy-r8e28-q6-3case-pinned-quality-cert.json. Its verdict is SCOPED_QUALITY_PASS, production_approval NO_GO. These 19 total greedy reference tokens across three prompts are NOT a large representative quality benchmark. Official BF16 inference was performed offline in earlier E25, not as Rudy runtime.

Q4_K_M (compact) real math prompt remains a documented first-token quality divergence: native 873 versus genuine BF16 24359. The Q4 native arithmetic matched the independently dequantized Q4 GGUF reference previously; do not hardcode scores to conceal the quantization difference.

## Current Rudy binary regression (same SHA for all batches)

- Suites 1..222: 222/222 PASS; docs/audits/2026-11-02-rudy-r8e28-current-build-1-222.json.
- Suites 224..232: 9/9 PASS; docs/audits/2026-11-02-rudy-r8e28-current-build-224-232.json.
- Suite 223: **1/1 PASS** after 801.50 seconds (bounded 900-second run) including BitNet 30-layer forward, true R5 generation, detokenizer error handling, callback abort, transactional rollback and output-capacity overflow protection. Full exit code 0, exact [1/1] suite PASS and full summary validated. Evidence: docs/audits/2026-11-02-rudy-r8e28-current-build-223.json.
- All **232/232 first-party Rudy suites PASS** from a single Windows MSVC Release executable SHA256 **003b9b88ae1b68ff0228e75da96c6e460857bf7a1f02970b1af7edfee1a09a2b**, validated again by the independent same-SHA combiner. Canonical aggregate: docs/audits/2026-11-02-rudy-r8e28-current-binary-full-232-verified.json. The three Q6 quality cases / 19 BF16 token IDs use **the exact same executable SHA**. Batches are isolated subprocesses, not a monolithic same-process run; clean-source CI and actual Instabox production behavior are separate release gates.

## Live Instabox status and limitations

Authenticated CDP showed smart-seller-vision-01 configured for 4 vCPU and 8 GiB. The machine was initially listed Paused, then showed Running after viewing details; this may reflect Instabox automatically waking the machine when opened. The xterm.js terminal was not readable through CDP and a verified execute_terminal command refused dispatch without terminal readback. No blind shell instruction, production service restart or remote benchmark was issued. R8-E28 does not certify current Instabox p50/p95, cgroup OOM, or per-tenant throughput.

## Remaining gates

1. **Completed:** latest-binary suite 223 PASS and 232/232 same-SHA per-suite subprocess certification. **Still required:** clean committed-source independent CI replay and optionally same-process-order interaction testing.
2. Representative multilingual and complex ID/EN quality benchmark with BF16 teacher-forcing, 32+/256-token context, EOS and multi-turn cases; current three-case certification is narrow.
3. Live Instabox 4-vCPU/8-GiB resource/latency p50/p95, memory/CPU throttling, multi-session fairness, safe service monitoring and rollback.
4. Commercial LFM Open License v1.0 compliance review before distribution.

No new worktree, no unrelated source reset/stash, no commit/push. FP32 default and compact Q4 are unchanged outside explicit quality launchers.

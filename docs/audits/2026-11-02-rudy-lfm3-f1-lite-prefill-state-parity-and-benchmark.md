# Rudy Lang — F1-Lite Causal Prefill Optimization and Regression Audit

**Date:** 2026-11-02 (Asia/Jakarta)
**Workspace:** `G:\project\rudy-lang`, branch `master`
**Verdict:** **PASS: native causal state/output and failure rollback; performance impact NOT CERTIFIED.** Production remains NO-GO; this is not true layer-wise batched prefill.

## Scope and cause

The native GGUF generator previously called `rudy_lfm3_forward_token` for every prompt token. All those calls computed final output RMSNorm and copied last-hidden/normalized buffers even though only the **last prompt token** supplies the first logits to the tied 128k-vocabulary scorer. This is a small but real unit of avoidable work, separate from the dominant Q4_K/Q6_K matvec cost.

Implemented:
- `src/ai/native/lfm3_forward.c`: internal, shared `rudy_lfm3_forward_token_core`; exported `rudy_lfm3_forward_token_prefill(session,id)` for early prompt tokens. It executes all 24 native blocks and keeps original bounded per-token conv/KV backups, finite-value checks, transaction rollback and token position increment. It intentionally does **not** calculate unused final RMSNorm nor per-layer diagnostic sqrt. Existing `rudy_lfm3_forward_token` remains a compatible wrapper with output pointer requirements and unchanged published final output.
- `include/rudy/ai/native/lfm3_forward.h`: clear new prefill-only API contract.
- `src/ai/native/lfm3_generate.c`: only positions `0..prompt_count-2` use prefill-only; last input token is always full forward. `RUDY_LFM3_PREFILL_LEGACY=1` restores legacy all-full processing for A/B tests.
- `tests/test_suite_native_lfm3_forward.c`: validate invalid token fail-close, identical ShortConv state (13 layers) and 11 KV positions/data against the old full-forward result, late layer23 FFN failure rollback, and bit-exact next-token final norm/hidden/logit.

This does not batch matrix products across tokens or change QK kernels; the per-token ShortConv and attention dependencies stay in causal order. There are no hidden conversions, model-file writes, memory schedule changes, or llama/ggml runtime dependencies.

## Build/test evidence

- `git diff --check` on the four scoped source/header/test files: exit 0.
- Isolated MSVC x64 Release build: `cmake --build build/lfm3_f0_profile --config Release --target rudy_test`: exit 0.
- `./build/lfm3_f0_profile/Release/rudy_test.exe testNativeLFM3ForwardSuite`: exit 0. Independent GGUF/NumPy 1/2/3-token 24-layer oracles PASS, existing rollback PASS, **new lightweight prefill state/output/rollback PASS**.
- `./build/lfm3_f0_profile/Release/rudy_test.exe testNativeLFM3GenerateSuite`: exit 0 (one and three token ID generation, first sampled ID matches independent full-vocab oracle).
- Native chat benchmark harness verifies 1/8 generated-token chat and exact expected first generated token; both legacy and optimized 8-token runs produced the same decoded output `Hello! How can I help you today` with successful exit.
- This scoped test does not constitute all 232 registered suites, a sanitizer test, official PyTorch checkpoint parity or real 4-vCPU Instabox certification.

## Phase-timed A/B evidence (Windows local, four matvec workers, actual GGUF)

Raw files:
- `docs/audits/2026-11-02-rudy-lfm3-f1-lite-legacy1.json`
- `docs/audits/2026-11-02-rudy-lfm3-f1-lite-fast1.json`
- `docs/audits/2026-11-02-rudy-lfm3-f1-lite-fast2.json`
- `docs/audits/2026-11-02-rudy-lfm3-f1-lite-legacy2.json`
- `docs/audits/2026-11-02-rudy-lfm3-f1-lite-chat8-legacy.json`
- `docs/audits/2026-11-02-rudy-lfm3-f1-lite-chat8-fast.json`

| Prompt → generated | Version | Prefill ms | Decode ms | Whole-process ms |
|---|---|---:|---:|---:|
| 12→1 | Legacy sample 1 | 15962.012 | 804.362 | 18738.233 |
| 12→1 | Lite sample 1 | 8435.305 | 825.267 | 10628.259 |
| 12→1 | Lite sample 2 | 8155.962 | 845.773 | 10333.256 |
| 12→1 | Legacy sample 2 | 8736.665 | 842.756 | 10993.711 |
| 12→8 | Legacy sample 1 | 8287.909 | 6716.405 | 18200.026 |
| 12→8 | Lite sample 1 | 8517.438 | 19302.358 | 33251.397 |

**Analysis:** There is no reproducibly demonstrated end-to-end speedup; the oldest legacy 12→1 run is a high-load outlier and one lite 12→8 run has decode contention. Prompt-path savings are tiny compared with repeated quantized matvec and scheduler/thread startup costs. Never compare only the outlier as if a 2x native throughput win. Repeated fixed-host runs and real cloud CPU throttling metrics are needed. This phase primarily establishes **correctness and an API basis** for future batched prefill, not a performance release claim.

## Next required work

1. Profile matvec allocations, worker thread spawn/join and Q4_K/Q6_K decode across FFN and ShortConv. On Windows worker creation is currently per matvec call, while portable Linux matvec remains serial; avoid automatically restoring previously slower persistent-pool trial.
2. Implement true bounded **layer-wise or operator-wise batch** only after a technically proven causal schedule preserving convolution history and the distinct SWA/global attention dependencies.
3. Benchmark real 4-vCPU/8-GiB Instabox with p50/p95, token parity, hard RAM/CPU quota and no overcommit.
4. Official LiquidAI PyTorch GGUF/quantization tolerance reference is still needed before production GO.

**Policy:** In-place only, no new worktree, do not touch active Python 3.15.2 files or other agents' untracked/staged work; do not push automatically.

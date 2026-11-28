# Rudy Lang — Native LFM3 UTF-8 Streaming Adapter Verification

Date: 2026-11-02 (Asia/Jakarta)  
Workspace: `<REPO>`  
Branch: `master`  
Scope: Native LFM3 inference runtime only. No Smart Seller, gateway, remote deployment, or multitenant changes.

## Baseline and safety

- Baseline: `07dcb50` cancellable generation with transactional cache rollback; current HEAD observed `898c662` opt-in raw-token streaming with TOKEN/COMMIT/ABORT.
- Repository already contained unrelated dirty changes to attention, KV FP16, matvec, CMake, and Python compatibility. **Do not reset/stash/clean** those changes. Changes in this task are limited to `include/rudy/ai/native/lfm3_generate.h`, `src/ai/native/lfm3_generate.c`, `tests/test_suite_native_lfm3_generate.c`, and this report.
- No additional worktree, commit, or push performed.

## Implemented

Added `RudyLFM3TextStreamAdapter` and `rudy_lfm3_text_stream_adapter_init()` / `rudy_lfm3_text_stream_adapter_event()`. Callers initialize the adapter with a loaded `RudyNativeTokenizer` then pass the event function as the raw generator's `on_event` callback.

- Reuses existing `RudyNativeStreamingDetokenizer`: UTF-8 code points split across token boundaries are buffered; emitted chunks are whole UTF-8 byte sequences.
- UTF-8 chunks from TOKEN events are **provisional**; consumers discard if native generation returns false or sends ABORT. ABORT/COMMIT are forwarded as terminal notifications.
- COMMIT may carry a final U+FFFD replacement for an incomplete trailing UTF-8 sequence. This terminal callback cannot cancel the raw generator because public token IDs were already committed.
- Rejects invalid token IDs, index discontinuity, unknown events, repeated events after terminal, and oversized detokenizer output. Fixed 8 KiB token scratch avoids per-token heap allocation. Tokenizer must belong to the same model; adapter and session are synchronous single-owner, not thread-safe.
- Existing raw streaming, cancellable generation, and legacy generation ABI remain unchanged. This feature is opt-in, not a production-default switch.

## Verification — Windows MSVC Release

`cmake --build build/lfm3_f0_profile --config Release --target rudy_test --parallel 4` exited **0**.

Real-model fixture enforced with `LFM3_REAL_GGUF_REQUIRED=1`. The following suites executed on the freshly rebuilt executable `build/lfm3_f0_profile/Release/rudy_test.exe`:

| Suite | Elapsed | Outcome |
|---|---:|---|
| testNativeLFM3GenerateSuite | 33.20 s | PASS, exit 0 |
| testNativeLFM3TokenizerSuite | 4.39 s | PASS, exit 0 |
| testNativeLFM3ForwardSuite | 42.38 s | PASS, exit 0 |
| testNativeLFM3ChatSuite | 0.26 s | PASS, exit 0 |
| testNativeLFM3SamplingSuite | 5.97 s | PASS, exit 0 |

Generation checks: emoji `😀 🚀 🌟 🇮🇩 🔥` reconstructed byte-for-byte using the 13-token official vector; adapter rejection and ABORT terminal event; malformed token ID rejection; real GGUF native 24-layer generation through the text adapter; original raw streaming, rollback, and output semantics still passed. First independent NumPy greedy reference token remains ID 0, logit approximately 14.623278.

Existing tokenizer suite passed all 18 exact official token vectors and 18 byte-for-byte roundtrips. Forward suite passed independent 24-layer causal/cache checks, opt-in paged FP16 path, rollback and 8-step numeric comparison. Sampling suite measured full-vocabulary first-party greedy scan in 3 warm repeats at 1/2/4/8 CPU workers; these are microbenchmarks, not whole-model speed claims.

`git diff --check` exited 0 before this report. No deliberate changes to existing unrelated dirty files.

## Still missing before broader readiness

1. Full 232-suite run on a stable, reconciled source tree; only five targeted suites were run for this change.
2. POSIX GCC/Clang build, ASan/UBSan, malformed-token fuzzing and callback reentrancy abuse checks for this new adapter.
3. End-to-end streaming latency (TTFT/p50/p95), peak RAM, CPU throughput and cancellation pressure on the intended constrained host. The synchronous callback cannot preempt a single native forward.
4. Long natural-prompt BF16/PyTorch parity, 256K real-context validation and multi-quantization checks remain separate blockers for experimental attention and production readiness.

Status: **Targeted acceptance PASS; full regression and production certification pending.**

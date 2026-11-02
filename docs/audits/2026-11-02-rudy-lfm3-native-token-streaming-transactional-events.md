# Rudy Lang — Native LFM3 Token Streaming with Transactional Events

Date: 2026-11-02 (Asia/Jakarta)
Project: G:/project/rudy-lang, branch master
Scope: First-party native LFM3 inference only; no SaaS, Smart Seller, gateway, tenant scheduler, external provider or deployment changes.

## Implementation

New opt-in native API: rudy_lfm3_generate_greedy_ids_stream(), in include/rudy/ai/native/lfm3_generate.h and src/ai/native/lfm3_generate.c. The synchronous callback RudyLFM3StreamCallback receives three event types:

- RUDY_LFM3_STREAM_TOKEN: after each generated token's full 24-layer forward succeeds and before public result commit; contains raw ID, finite logit and 0-based token index; is provisional. Returning false requests cancellation.
- RUDY_LFM3_STREAM_COMMIT: exactly once after the result buffers and count are published; token index equals generated count. Callback return ignored.
- RUDY_LFM3_STREAM_ABORT: emitted if provisional TOKEN events occurred before a cancellation or failure; index denotes count of provisional tokens. Callback return ignored.

Cancellation before any provisional token, or invalid arguments, can return false without emitting an ABORT. Consumers must discard or explicitly mark all provisional tokens as aborted whenever the function returns false. This API emits raw IDs, not UTF-8 text. A callback must not free/mutate session, model or output buffers; the current session is single-owner, synchronous, not concurrently thread-safe. Cancellation is cooperative at safe token boundaries and does not preempt a 24-layer forward or 128K-vocabulary argmax.

Original rudy_lfm3_generate_greedy_ids() ABI and previous rudy_lfm3_generate_greedy_ids_cancellable() remain unchanged via shared internal generation. On abort, public result buffers/count are untouched and the KV/ShortConv session is reset.

## Windows verification (isolated MSVC Release, real GGUF)

The executable rebuilt successfully and testNativeLFM3GenerateSuite exited 0 (16.93 seconds). Checks included original NumPy greedy reference token ID 0 and score 14.623278; legacy cancellation; stream abort via TOKEN callback returning false; stream cancellation after a provisional token; exact three-token TOKEN/TOKEN/TOKEN/COMMIT and public ID/logit/count parity; empty reusable cache after abort; and original three-token generation unchanged.

Additional separate suites, exit 0 each: testNativeLFM3ForwardSuite, testNativeLFM3ChatSuite and testNativeLFM3SamplingSuite. Total four targeted suite PASS; full 232-suite battery not rerun on this revision. Other agents have unrelated dirty native and Python files, so testing validates the combined current checkout and not a pristine isolated-commit build.

## Linux x86 original GGUF verification

Standalone tools/ai/lfm3_posix_stream_smoke.c compiled with GCC using native Rudy sources on the existing Instabox test host. No service changes, new machine or HTTP listener. Authentic LiquidAI LFM3-1.7B-Q6_K GGUF had been verified by upstream LFS SHA256 and has 1,427,638,304 bytes. The original 21-token Indonesian math ChatML prompt was used: Berapa hasil 12 dikali 7?.

A single model/session performed: stream success (TOKEN/COMMIT), callback rejection after provisional TOKEN (TOKEN/ABORT plus no public output, empty cache), and legacy generation after reset (exact same first ID 24359 and logit delta below 0.000002). Tool printed:
PASS LFM3 Q6_K Linux streaming TOKEN/COMMIT/ABORT and legacy parity
STREAM_EXIT_CODE=0

This scope does not certify all prompts, long context, UTF-8 text streaming, a serving transport, or production latency.

## Rudy core priorities

Next: Unicode-correct native text streaming built on existing RudyNativeStreamingDetokenizer; reduce first-token latency and costly matvec thread creation; verify final forward/cached-state contract prior to optimizing decode; long-context SWA/global KV correctness; repeat the full 232-suite after concurrent native work lands.

No new worktree, broad staging, reset/stash/clean or push Git.

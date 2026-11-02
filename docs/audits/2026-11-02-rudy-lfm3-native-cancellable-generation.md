# Rudy Lang — Native LFM3 cooperative cancellation and transactional rollback

Date: 2026-11-02 (Asia/Jakarta).
Workspace: G:/project/rudy-lang, master.
Scope: core native inference only. No Smart Seller, Instabox deployment, gateway, queue or SaaS changes.

## Implementation

A new opt-in API in include/rudy/ai/native/lfm3_generate.h:
rudy_lfm3_generate_greedy_ids_cancellable(..., RudyLFM3ShouldCancel should_cancel, void* cancel_user_data)

The existing rudy_lfm3_generate_greedy_ids(...) API remains present as a wrapper with NULL callback. The change is isolated to the native generation implementation and its tests. The callback is checked before work, between prompt prefill token steps, between sampled token steps, and before result publication. A callback returning true aborts generation and invokes the existing session KV/ShortConv reset. The public result IDs, scores and generated count are not modified until the entire operation succeeds, so cancellation preserves transactional output semantics.

The callback must be fast, must not mutate or free the session/model and must not change output storage; it does not preempt a single in-flight 24-layer token forward or a full-vocabulary greedy scan. This is cooperative per-token cancellation, **not hard real-time preemption**.

## Test result, original real GGUF

Isolated Windows MSVC Release rudy_test rebuilt successfully. The checked real-LFM3 GGUF fixture path was available. Explicit tests:
- Cancellation before first token: callback invoked, no change to public output or empty cache.
- Cancellation after a real prefill forward: existing model cache reset to token zero, zero cached attention tokens and convolution count; public outputs unchanged.
- Cancellation after the first generated token has been processed but before publishing: same cache rollback and no partial generated result escapes.
- Non-cancellable legacy API still emits independent GGUF NumPy fixture token ID 0 with score about 14.623278, then completes its existing three-token generation and cache lifecycle checks.

Verification:
- testNativeLFM3GenerateSuite: **PASS exit 0**, 1/1 suite, ~9.72 seconds.
- testNativeLFM3ForwardSuite: **PASS exit 0**.
- testNativeLFM3ChatSuite: **PASS exit 0**.
- testNativeLFM3SamplingSuite: **PASS exit 0**.

The full 232-suite battery has not been rerun on this code. Concurrent other agents' modified F32/FP16 cache, CPU/matvec, Python compatibility and CMake sources were left unchanged and are not included in this commit. Tests ran on the current dirty workspace; they certify the tested combination, not a clean CI build of the isolated commit.

## Further Rudy core priorities

Prioritize token-level streaming with an explicit transactional state contract, bounded latencies and stop/abort semantics, then allocation reduction in native per-token matvec, persistent internal worker pools, long-context correctness and CPU/peak-RAM optimization. Preserve independent GGUF numeric parity, Windows and POSIX fallbacks, and the full compatibility suite. No SaaS-specific gateway or multi-tenant work is in scope.

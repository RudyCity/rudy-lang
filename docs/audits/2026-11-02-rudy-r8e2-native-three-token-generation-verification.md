# Rudy Lang R8-E2 — 3-Step Native Autoregressive Token-ID Generation

Date: 2026-11-02 (Asia/Jakarta). Workspace: G:\project\rudy-lang, master.
**Scope PASS:** First-party token-ID autoregressive greedy decode for a bounded 3-token functional smoke test. **Production/chat release NO-GO.**

## Implementation

- Added include/rudy/ai/native/lfm3_generate.h and src/ai/native/lfm3_generate.c. Accept a nonempty list of integer prompt token IDs, a fresh initialized LFM3 session, max_new_tokens <= 32 and an explicit output capacity.
- Prefill the input IDs via 24-layer native model forward. For each generated step, scan all 128000 real tied Q6_K LM-head candidate scores via first-party native greedy top1, append selected token ID, and feed it back through all 24 layers to update 13 ShortConv state buffers and 11 attention KV caches. Supports optional EOS early stop, inclusive of EOS.
- Checks vocabulary bounds, combined prompt + max_new versus global KV cache capacity, reentrancy, null pointers, output capacity. Publishes output IDs/logits/count only on success. Computation failure clears session caches, leaving output arguments untouched. This is for raw token IDs, **not** a ChatML text-generation API. The state must be fresh and sequence-owned.
- Added tests/test_suite_native_lfm3_generate.c; registered in CMakeLists.txt, tests/test_runner.c and tests/test_suites.h.
- No runtime llama.cpp dependency introduced.

## Real model test evidence

Command: ./build/Release/rudy_test.exe testNativeLFM3GenerateSuite

MSVC Release target successfully compiled and linked. This suite returned **Exit Code 0** (command cmd_1793579760328_epalp) and **1/1 PASS**, duration **35.275s**.

Input prompt token ID 0 using original read-only LFM3-1.7B Q4_K_M GGUF (1,099,627,808 bytes). The prompt token0 is a synthetic test token, **not a natural-language chat prompt**.

Expected first greedy token ID 0, F32 score 14.623275756835938 from independent NumPy + gguf.quants 24-layer forward and 128000-row oracle (R8-E1). Actual native first generated token ID 0, score 14.623278: **PASS**.

Cache-continuation 3-token smoke:
- output[0] token 0, logit 14.623278;
- output[1] token 0, logit 16.764448;
- output[2] token 0, logit 17.939051.
- 13 ShortConv slots and 11 attention KV caches validated at four consumed positions (one prompt + three generated tokens), including layer2 global and layer4 SWA.
- The 2nd and 3rd token **do not have an independent full-model PyTorch or NumPy multi-token output oracle**. They are functional tests with finite scored outputs and correct cache cardinality. No release or quality claim from repeated token 0 output.

Verified safety checks: max_new >32 rejects without writing outputs, insufficient result buffer rejects, reentry on already used session rejects without modifying session or output count.

## Remaining R8-E3 and production work

- Real ChatML template, LFM3 tokenizer encode/decode, special thinking boundaries, EOS and 1/8/32-token prompt tests.
- End-to-end multi-token full-model numerical/token-ID parity against independent implementation (ideally official LiquidAI PyTorch checkpoint trace) rather than only single-token and isolated two-token block oracles.
- Repeatable warm/cold p50/p95 CPU/RAM/VRAM benchmarks, memory quotas, OOM injection, late-layer transactional rollback, concurrent session isolation and full codebase regression.
- Model readiness status must not be escalated to GENERATION_READY until independently certified chat-generation parity. No push, worktree, reset or cleanup of unrelated user files.

Previous commits: a2384f3 real 24-layer token forward; 22fce87 independent 128000-row greedy top1. This R8-E2 change is a separate scoped follow-on.

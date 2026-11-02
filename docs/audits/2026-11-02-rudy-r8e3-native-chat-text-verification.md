# Rudy Lang R8-E3 — Native LFM3 Chat/Text Verification

Date: 2026-11-02 (Asia/Jakarta). Workspace: G:/project/rudy-lang; branch master.

## Decision
**PASS (scoped):** ChatML subset, official-HF tokenizer prompt-ID parity, one-, eight- and 32-token real-model chat text inference.
**Production NO-GO:** Full official model multi-token parity, speed, complete Jinja features and robustness are not certified.

## Native implementation
- include/rudy/ai/native/lfm3_chat.h and src/ai/native/lfm3_chat.c implement bounded chat prompt tokenization, decoded UTF-8 output and a generation bridge to the verified 24-layer model plus 128k-vocabulary greedy sampling.
- For optional one system message and one user message, the real LiquidAI chat structural BOS, im_start, im_end, newlines, assistant prefix, and thinking markers are inserted as verified structural IDs; user/system contents are encoded as ordinary BPE with parse_special=false. Literal malicious ChatML markers in user text cannot add structural controls.
- Strict 4096 bytes per input message, <=512 prompt tokens, <=32 generated token IDs, <=16 KiB output UTF-8. Strict UTF-8, NUL, invalid ID, model-tokenizer binding and capacities are checked. No partial output published on failure; session reset attempted after failure once processing began.
- Does not claim support for tools, assistant history, multimodal message types, full Jinja, nor reasoning-text filtering.

## Independent tokenizer oracle
- tools/ai/lfm3_chat_prompt_hf_oracle.py runs HuggingFace tokenizers.Tokenizer.from_file on the locally cached official LiquidAI/LFM3-1.7B tokenizer.json; it does not call Rudy native code.
- Three exact matching ID vectors from actual GGUF prompt structure: user Hi / thinking disabled, system plus Halo! / thinking enabled, and Indonesian arithmetic / thinking disabled.
- Saved evidence: docs/audits/2026-11-02-rudy-r8e3-chat-hf-prompt-oracle.json and tests/fixtures/lfm3_chat_hf_prompt_vectors.inc.

## Actual test results
- Focused MSVC Release build and testNativeLFM3ChatSuite: exit 0. Three HuggingFace prompt vectors matched exactly. User-injected ChatML markers remained ordinary BPE. Truncated UTF-8, embedded NUL, oversized input, invalid token, insufficient buffer fail closed.
- Real GGUF prompt Hi, max_new_tokens=1: Hello (ID 35808, logit 21.922083), output 5 bytes, 65.74 seconds; exit 0 saved to build/lfm3_r8e3_chat_e2e.exit.
- Real GGUF prompt Hi, max_new_tokens=8: Hello! How can I help you today (31 bytes), 85.43 seconds; exit 0 saved to build/lfm3_r8e3_chat_8.exit.
- Real GGUF prompt Hi, max_new_tokens=32: Hello! How can I help you today? followed by incomplete JSON-style output ending inside a quoted value, 108 bytes. 198.50 seconds; exit 0 saved to build/lfm3_r8e3_chat_32.exit. This is NOT a polished response; generation was truncated at fixed token budget.
- The above long E2E tests preceded final strict UTF-8-output validation hardening; focused post-hardening chat and LFM3/BitNet tokenizer suite both returned exit 0, command cmd_1793584318987_d9usn. Repeated long tests after hardening are still a separate gate.
- Previous 24-layer forward and 128k scorer have independent GGUF+NumPy single-token parity, but multi-token sequence alignment with official model PyTorch logits is still pending.
- Post-commit targeted regression: testNativeLFM3Suite PASS (16.54 s; real Q4_K/Q6_K, attention and FFN), testNativeLFM3ForwardSuite PASS (4.04 s; 24-layer independent NumPy oracle), testNativeLFM3SamplingSuite PASS (1.37 s; full 128k argmax parity), testNativeLFM3GenerateSuite PASS (46.49 s; 3-step state), with combined command exit code 0.

## Open release blockers
- Compare full multi-token model logits and generated token IDs with trusted external reference, run complete 231-suite regression (focused native regressions passed), instrument CPU/RSS, measure warmed and cold p50/p95 latency, test memory exhaustion, fault rollback and parallel session isolation.
- Current CPU scalar latency is slow; 1/8/32-token end-to-end wall times above are not controlled token/s measurements.
- Keep generation capability in trial/development state; do not set production-ready.
- No new worktree, no push, no changes to unrelated Python 3.15.2 code.
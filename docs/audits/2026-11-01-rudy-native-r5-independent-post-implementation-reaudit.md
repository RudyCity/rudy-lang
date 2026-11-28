# Rudy Native R5 — Independent Post-Implementation Reaudit

Date: 2026-11-01 (Asia/Jakarta)
Repository: `<REPO>`
Audited implementation commit: `1f8aa61 feat(native-ai): implement Phase R5 native greedy generation runtime`
Method: direct independent source inspection via @s009; not the implementing Agy agent. Read source and tests, compared claimed behavior with actual guards. Prior Agy report records one targeted suite PASS; **this audit did not independently rerun the suite**. While reviewing, another independent compiler commit advanced master to `6d82132`; avoid overwriting unrelated changes.
Decision: **FUNCTIONAL MILESTONE ACCEPTED AS LIMITED EVIDENCE; SECURITY/PRODUCTION NO-GO. REMEDIATE BEFORE R8 EXECUTION.**

## Evidence and strengths
- Real C11 greedy generation implementation and deterministic argmax exist: `src/ai/native/generation.c`; tests present in `tests/test_native_bitnet_generation.c`.
- Real BitNet GGUF 3-token greedy test at `tests/test_native_bitnet_generation.c:87-97` reports token IDs `[1, 41041, 1169]`. This is a narrow oracle regression, **not** broad output-quality or whole-runtime release certification.
- High-level bounded text and streaming callbacks have basic positive tests; KV ownership and model borrowing are attempted.
- R5 Agy verification reports 1/1 targeted native suite PASS; no evidence provided for full **224/224 post-R5** regression, no independent sanitizer gate on the new code.
- No LFM3 native adapter is evidenced in this R5 commit.

## P0-G1: Unbounded max_new_tokens integer overflow and allocation contract
`src/ai/native/generation.c:250-273` calculates `size_t total_seq = prompt_count + max_new_tokens` before checking overflow; then allocates `malloc(max_new_tokens * sizeof(int32_t))` even though decoded tokens are bounded by available context (<= 4096). Both addition and multiplication can wrap for adversarial `size_t` inputs. `generate_impl` treats advertised `output_capacity = max_new_tokens` as trusted while the actual allocation may have wrapped, enabling writes beyond allocated storage if the wrapped malloc succeeds. This is an externally reachable API boundary and must fail closed.
**Fix:** Reject `max_new_tokens > RUDY_BITNET_CONTEXT_LENGTH` or safely clamp before all calculations, and compute allocated output capacity from bounded effective token count, with checked multiplication. Test `SIZE_MAX`, `SIZE_MAX/sizeof(int32_t)+1`, and context-bound values with all allocations instrumented. Reject out-of-range before prompt/context allocation.

## P1-G2: Silent output truncation reported as successful generation
`src/ai/native/generation.c:201-214` drops chunks if `ctx->written + piece_len >= ctx->out_capacity`, but `rudy_bitnet_generate_text` at lines 298-312 returns `ok` from generation unmodified. The external callback may be called even when internal text accumulation silently discards text. Consequently the caller can receive `true` plus a clipped/empty answer while `generated_count` claims success. This is dangerous in transactional and AI-CS response generation.
**Fix:** Propagate an explicit truncation/error flag, treat insufficient buffer as failure, set a deterministic error indicator/cleared text and ensure never falsely return a complete output. Consider validating or bounding callback delivery with the same status semantics. Add tests with output capacities 1/2 and boundary-exact, including multi-byte UTF-8 chunks.

## P1-G3: Streaming detokenizer failures are silently ignored
`src/ai/native/generation.c:116-124,137-146`: a false return from `rudy_native_streaming_detokenizer_feed` or `_flush` is treated like no output, not an error; `ok` remains true. In turn, caller may receive incomplete output after token generation.
**Fix:** Fail closed; distinguish generation-token validity from detokenization failure, explicitly define callback/rollback transaction guarantees. Test forced invalid token metadata and malformed UTF-8/incomplete flush (as supported by tokenizer contract).

## P1-G4: Callback emission precedes final transaction success
`src/ai/native/generation.c:98-162` invokes `on_token` before later decode steps can fail; rollback to `start_len` does not retract previously streamed text. This can violate the implied transactional integrity for external side effects. This may be an accepted streaming semantic ONLY if clearly documented as non-rollbackable, with abort notification/status and consumer discipline.
**Fix:** Document the external streaming contract and add failure injection after first emitted token proving callers observe abort. If stronger atomic messaging is required, buffer until success instead of emitting early.

## P2-G5: Missing post-R5 whole-suite + resilience evidence
`docs/audits/2026-11-01-rudy-native-r5-incremental-generation-verification.md:104-160` explicitly reports **1 of 224 registered suites** executed; report's 100% applies to that one suite. Need full 224/224 post-fix, build, leak/sanitizer on new generator, 10+ diverse prompts and bounded-failure test matrix. Existing positive test checks 3 generated tokens only.
A minor outdated message at `tests/test_suite_native_inference.c:3037` says R0-R4 only despite R5 assertions.

## Mandatory remediation sequence
1. Address P0-G1 memory bounds and P1-G2/G3 output integrity with targeted fail-closed negative tests; document G4 contract.
2. Build `rudy_test` Windows Release; run targeted native test and full suite; record actual exit codes. No fabricated parity or coverage.
3. Reaudit changes independently with source diff and sanitizer evidence if possible. No R8 LFM3 execution until critical R5 gates resolve.
4. Preserve all unrelated modified/untracked repository files, including `src/stdlib/builtin_stdlib_io.c` and current compiler work. Work only on `master`, no new worktree, no push.

Scope-specific suggested files: `include/rudy/ai/native/generation.h`, `src/ai/native/generation.c`, `tests/test_native_bitnet_generation.c`, `tests/test_suite_native_inference.c`, remediation audit.

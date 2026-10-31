# Rudy R5 Independent Post-Remediation Re-Audit — 2026-11-01

Workspace: G:\project\rudy-lang, master. Baseline: R5 implementation 1f8aa61, remediation 09d68e1. Independent direct source inspection, not Agy. No workspace branch/worktree changes made.

## Decision

**P0-G1 original arithmetic overflow: fixed** by bounding max_new_tokens before arithmetic and allocating effective_tokens.
**P1-G2 silent text truncation: fixed** by aborting and returning false on insufficient capacity, clearing output.
**P1-G3 detokenizer failure propagation: fixed** by checking feed and flush boolean returns.
**P1-G4 callback abort: implemented; note explicitly non-rollbackable externally emitted text**; caller must honor final transaction status and dispose/mark aborted chunks.
**P2-G5 regression scope: recorded PASS** in Agy's 2026-11-01-rudy-native-r5-remediation-verification.md: 222/222 + native 1/1 + version 1/1, for combined 224/224. This independent code review did not rerun those binaries and therefore does not certify runtime sanitizer behavior of R5.

## Residual release-blocking finding P0-G6: rollback zeroes untrusted capacity

At `src/ai/native/generation.c:166-168` the `rollback` handler runs `memset(output_tokens, 0, output_capacity * sizeof(int32_t))`. The public API receives `output_capacity` from caller, and validates only that it is >= actual bounded `limit`. Nothing prevents `output_capacity = SIZE_MAX`, causing unsigned multiplication wrap and/or an enormous out-of-bounds write on any error path (including token callback returning false). A caller may own only the bounded output array while advertising an excessive capacity, which must not expand the clearing region past the number of tokens the generator could write. This risks heap corruption. **Do not declare R5 security complete until resolved**.

**Remediation:** clear only the validated `limit` number of generated-output slots, with `limit <= 4096` and `output_capacity >= limit` already established before rollback. Guard `limit > 0`. Add a deterministic negative test supplying a small token array plus very large advertised capacity (e.g. SIZE_MAX), callback abort to force rollback, and nearby canaries; verify only <=limit slots are touched. Avoid this test before the fix. Also change `text_accum_callback` capacity arithmetic from addition to subtraction (`piece_len >= out_capacity - written`) to avoid latent overflow in a theoretically large output buffer; guard written > capacity.

## Other considerations
- Final whole-runtime sanitizer tests and long-running concurrency/fuzzing of this new R5 generation code are not independently established.
- R5 is deterministic BitNet greedy on CPU, not native LFM3.
- R8 LFM3 code may begin as isolated architecture inventory after **P0-G6 fix + targeted regression PASS**, but production GO remains subject to safety evidence.
- Preserve unrelated dirty/untracked files and other concurrent expression-language commits; no worktree, no reset/clean, no push.

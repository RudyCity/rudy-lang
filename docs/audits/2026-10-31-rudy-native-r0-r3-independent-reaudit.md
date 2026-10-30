# Rudy Native Inference Runtime — Independent Re-Audit R0–R3

**Date:** 2026-10-31 (Asia/Jakarta)
**Workspace:** `G:\project\rudy-lang`, branch `master`
**Audited commit:** `2159c37` (R3)
**Scope:** Independent source review of committed R3 scalar operators; R0–R2 smoke/regression cross-check; direct inspection of official BitNet fork reference and R4 architecture contract. No source changes.

## Executive decision

**R3 build and registered regression tests: PASS. R3 BitNet architecture-correctness / defensive API certification: NOT YET CERTIFIED (remediation required).** These are different gates. Passing existing tests does not prove an architecture-specific operator is correct when the test embeds the same mistaken reference convention.

### Reproduced testing

- Executed: `cmake --build build --config Release && ./build/Release/rudy_test.exe`
- Exit code: `0`; **224/224 suites passed**, 0 failed, **49.33 s** on independent re-run.
- Persistent command evidence: `cmd_1793400189034_yut3d` (SuperAgent command log).
- CMakeLists.txt lines 467–475 remove `NDEBUG` from Release compiler flags; therefore test `assert()` checks are intended to execute.
- Model-specific test shows actual GGUF registry and I2_S test pass in this run. Some unrelated optional tests report SKIP; 224/224 counts registered *suites*, not every optional subcase.
- User's existing dirty `src/stdlib/builtin_stdlib_io.c` and untracked `docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md` were not edited.

## Findings, highest severity first

### P0-01 — BitNet NeoX RoPE mismatch (confirmed)

- `src/ai/native/cpu/scalar.c:462–493`: `rudy_native_scalar_rope` rotates adjacent elements `(i, i+1)`: `(0,1), (2,3), ...`.
- The actual BitNet architecture uses **`LLAMA_ROPE_TYPE_NEOX`** (split-half pairing): see `G:\project\cika\build\bitnet_b158_2b4t\bitnet.cpp\3rdparty\llama.cpp\src\llama-model.cpp` architecture switch and `docs/audits/2026-10-31-rudy-native-r4-bitnet-forward-contract.md:242–243`. For head dimension 128, the reference pairs are `(0,64), (1,65), ... (63,127)`.
- `tests/test_suite_native_inference.c:815–824` checks the adjacent-pair formula and therefore can pass while native BitNet logits diverge. L2 norm conservation does not distinguish the two modes.
- **Remediation:** Make RoPE variant explicit or implement BitNet NeoX, test both Q and K independently at multiple positions against an **independent offline official-oracle tensor**. Assert nontrivial dimensions so adjacent and split-half cannot accidentally agree; include intermediate Q/K parity. Block R4 until fixed.

### P0-02 — Generic I2_S row functions omit actual model-wide scale (confirmed incorrect if consumed as real weights)

- `src/ai/native/tensor.c:508–510` returns `rudy_native_scalar_dequantize_row_i2_s(..., scale=1.0f)`.
- `src/ai/native/tensor.c:609–610` returns `rudy_native_scalar_row_dot_i2_s(..., scale=1.0f)`.
- Official I2_S matrices have a separate, non-unit FP32 tensor-wide scale at the packed-weight tail; e.g., `blk.0.attn_k.weight` measured `1.794056` in `tests/test_suite_native_inference.c:620–635`. The explicit-scale scalar overloads account for it, but the generic dispatch API has no scale parameter.
- **Impact:** Code using these generic operators to read real I2_S weights will silently produce incorrect dequantized values, dot products and ultimately logits.
- **Remediation:** Require a validated tensor view including scale, or make generic I2_S conversion fail closed until the scale is provided; add tests comparing *both* generic and explicit-scale real GGUF paths. R4 may not use the unscaled generic dispatch as if it were correct.

### P1-01 — I2_S pointer/buffer bounds & integer overflow gaps

- `src/ai/native/cpu/scalar.c:159–166`: `get_scale` reads `base + ceil(total_elements/128)*32` without a buffer length; `total_elements + 127` and multiplication are unchecked for overflow.
- `src/ai/native/cpu/scalar.c:185–196,242–253`: each partial 128-element block reads all 32 input bytes, even if the caller supplied only the minimally packed bytes for e.g. 5 elements. Existing tail tests pass a pointer into a large real GGUF mapped buffer (`tests/test_suite_native_inference.c:692–704`), so they cannot establish safe behavior for an undersized buffer.
- `src/ai/native/cpu/scalar.c:208,273,296,340,360,409`: shape products, row strides and allocation arithmetic accept unchecked large dimensions.
- **Remediation:** Pass `span_bytes`/validated `RudyNativeTensorView` into public packed operations, check strides and total storage with overflow-safe arithmetic, validate the scale-tail location, and add truncated-buffer tests under ASan/guard pages or page-heap where supported.

### P1-02 — Softmax non-finite and fully masked behavior is not fail-closed

- `src/ai/native/cpu/scalar.c:502–529`: all `-Inf` input returns **uniform 1/N** distribution (`tests/test_suite_native_inference.c:880–885` requires this), potentially putting positive probability on masked positions.
- Input `+Inf` makes `Inf - Inf -> NaN` and output NaN while function returns `true`; NaN input is not rejected.
- **Remediation:** Define an explicit policy for fully masked input (usually return error or all-zero/no-attention), reject NaNs/inconsistent infinities with no success indication, and test `+Inf`, `NaN`, partially masked vectors, and every-position-masked causal attention.

### P1-03 — Additional numeric validation and portability gaps

- `src/ai/native/cpu/scalar.c:301–326`: I8_S quantization does not reject non-finite source values; `roundf` followed by an unchecked narrowing cast to `int` can be invalid for large/non-finite values. `int32_t act_sum` can overflow for unbounded `n`.
- `src/ai/native/cpu/scalar.c:418–444`: RMSNorm checks computed sum but not `eps=NaN` or non-finite normalization weights.
- `src/ai/native/cpu/scalar.c:658–669`: argmax does not reject NaN logits and returns an `int32_t` index for an unbounded `uint64_t` count.
- **Remediation:** Explicit finite/input-range checks, maximum dimensions, checked accumulation types and negative/adversarial regression cases.

### P2-01 — Certification scope language is broader than actual evidence

- `docs/audits/2026-10-31-rudy-native-r3-scalar-kernel-certification.md` says all 10 kernels are certified as complete mathematical parity and strict memory safety; review findings above contradict those blanket claims.
- No evidenced R4 single-layer intermediate parity, complete forward logits parity, or native generation parity; these belong to subsequent gates.
- R2 exact tokenizer ID parity is documented for **19 BitNet corpus cases**. LFM3 official bytes are absent in the R8 readiness audit, so **LFM3 tokenizer parity remains untested**. R0/LFM3 baselines remain incomplete on that architecture.
- **Remediation:** Mark R3 as **unit/regression verified, BitNet numerical/fail-closed gate pending remediation**. Separate BitNet scope from LFM3 scope in master-plan progress.

### P2-02 — Shared workspace / remaining artifacts

- At re-audit start, HEAD `2159c37`; 3 completed R4/R5/R6 preparation audits exist untracked. Keep them untouched until separately reviewed/staged.
- `git worktree list` shows an existing detached worktree at `.kilo/worktrees/spangle-hoverfly`; no new worktree was created for this audit. Do not clean it without an ownership check.

## Required re-certification order

1. **P0:** Implement NeoX split-half RoPE and a genuinely independent oracle fixture, including Q/K and nonzero positions.
2. **P0:** Integrate I2_S tensor-wide scale into generic dequant/row-dot or explicitly reject unscaled operation.
3. **P1:** Add real bounds in scale/tail and dimension APIs; repair fully masked/NaN/+Inf softmax and I8_S validation.
4. Build Release and rerun all 224 suites plus the new targeted adversarial/parity tests.
5. Validate against original BitNet intermediate tensors from one reference layer before certifying R4.
6. Publish revised independent findings and update existing R3 certification status; only then reopen R3 as fully BitNet-ready.

## Audit boundary

This document is an **independent source-and-test re-audit**, not a claim of proof for every possible shape, malicious input, or hardware backend. No source remediation was authorized in this audit and no push was performed.

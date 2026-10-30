# Rudy Native Runtime — R3 BitNet Correctness & Safety Remediation Verification

**Date:** 2026-10-31 (Asia/Jakarta)
**Repository:** `G:\project\rudy-lang` · branch `master` · baseline commit `2159c37`
**Sources:** `docs/audits/2026-10-31-rudy-native-r0-r3-independent-reaudit.md`, Phase R3 audit, Phase R4 contract, and the reference BitNet fork in local Cika workspace.
**Decision:** **R3 scalar operators repaired and regression verified; full BitNet forward/logit-generation parity is NOT yet certified (R4/R5 remain gated).**

## Corrections implemented

1. **P0-01 NeoX RoPE:** `rudy_native_scalar_rope` now rotates split-half pairs `(i, i+head_dim/2)` for Q and K instead of interleaved adjacent elements. Verified against independent analytical equations using distinct Q/K vectors, with positions 0, 1, 7, 31, 20 Q heads, 5 KV heads, and dim 128. The test explicitly rejects the adjacent-pair mapping. Verified architecture designation `LLAMA_ROPE_TYPE_NEOX` in local official BitNet-reference fork. R4 intermediate tensor oracle parity still required before BitNet forward certification.
2. **P0-02 Real I2_S scale:** `rudy_native_dequantize_row_f32` and `rudy_native_row_dot_f32` cannot infer the global model-wide I2_S scale from a row pointer alone; the I2_S branches now **fail closed**, rather than silently use `1.0`. Correct callers must use scale-aware, validated APIs. Real GGUF `blk.0.attn_k.weight` scale ~`1.794056` tested.
3. **P1 bounded I2_S path:** Added `rudy_native_scalar_i2_s_get_scale_checked`, `rudy_native_scalar_dequantize_row_i2_s_checked`, `rudy_native_scalar_row_dot_i2_s_checked`, and `rudy_native_scalar_matvec_i2_s_checked`. All require explicit byte spans and/or element capacities, reject truncated tensor scale tails and packed rows, invalid scale, invalid output capacities, and integer-overflow shapes. Tested on actual mapped GGUF plus adversarial short/oversized inputs. Tensor-view row arithmetic and quant row-size computations were hardened against overflows.
4. **P1 softmax:** Rejects NaNs and positive infinity. Partially masked negative-infinity positions get exactly zero probability. Fully masked softmax zeroes output and returns `false` (not uniform). GQA now propagates softmax failure.
5. **P1 numerical guards:** Non-finite `I8_S` source inputs rejected, rounding uses clamped values before integer casts, activation-sum bounds checked. RMSNorm rejects invalid epsilon and non-finite normalization weights. Argmax rejects NaN logits and an index count exceeding `INT32_MAX`. Several shape and stride overflow checks added.
6. **Compiler diagnostic cleanup:** Test infinity values now use a runtime IEEE-754 bit representation instead of MSVC constant-expression overflow macros; Release targeted build rebuilt without `C4756` warning.

## Validation evidence

- `cmake --build build --config Release`: **exit code 0**, all required Rudy targets built, no warnings shown on final verification.
- `./build/Release/rudy_test.exe testNativeInferenceSuite`: **1/1 targeted suite PASS** following both P0 and P1 fixes.
- `./build/Release/rudy_test.exe`: **224/224 registered suites PASS**, 0 failed, **47.34 s** after latest edits.
- Full regression console transcript (local, ignored build artifact): `build/r3_remediation_full_test.log`.
- Console command verification: `cmd_1793404478061_x22k6`. Command used `&&` to propagate Release build and test failure.
- New checks include I2_S true mapped scale, short scale tail/row bytes, impossible tensor dimensions, partial and fully masked softmax, NaN/+Inf, non-finite RMSNorm weights, and NaN/huge-count argmax.

## Explicit remaining limitations

- The **legacy unsized** `rudy_native_scalar_i2_s_get_scale`, `rudy_native_scalar_dequantize_row_i2_s`, `rudy_native_scalar_row_dot_i2_s` and explicit-scale functions still take raw pointers without buffer lengths. They are for **already validated/trusted mapped spans only**. All inputs crossing an untrusted GGUF boundary must first be validated, and should use the new checked APIs. The legacy signatures do not themselves prove memory safety for arbitrary pointers.
- The split-half RoPE test uses independently authored analytical equations and model architecture metadata, **not** a saved first-layer official-oracle Q/K tensor dump; this stricter R4 intermediate-layer gate is still outstanding.
- `RUDY_NATIVE_CAP_FORWARD_READY` / `GENERATION_READY` must not be set merely because scalar R3 operator unit tests pass; real model graph, logits parity, KV cache and generation remain R4/R5 work.
- No claim of exhaustive fuzzing, ASan/guard-page coverage, LFM3 correctness, whole-model accuracy, or production certification.

## Git and workspace safety

No new worktree or branch created; no broad reset/clean and no push. Protected preexisting changes remain untouched:
- `src/stdlib/builtin_stdlib_io.c` (modified, not staged)
- `docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md` (untracked, not staged)
- Untracked preparation reports for R4, R5, R6 (not staged)
- Existing detached `.kilo/worktrees/spangle-hoverfly` was not modified.

**Next certification gate:** R4 first-layer intermediate tensor numeric comparison against official BitNet oracle, then whole-model greedy logits parity; R5 native generation parity thereafter.

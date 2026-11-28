# Rudy Lang R8-E17 — Bounded Attention Softmax Scratch and 32-Token GGUF Certification

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>`, branch `master`, direct in-place changes only.
State: **targeted correctness PASS; speedup and production certification NOT PROVEN**.
Default inference storage: FP32. Paged FP16 remains explicitly opt-in.

## Implemented

- `src/ai/native/lfm3_attention.c`: attention softmax score scratch uses a fixed local `double[257]` for causal histories <=256 cached tokens, covering every 256-token sliding-window query and short global contexts. For global contexts requiring >257 scores, retain checked heap allocation and conditional release. No changes to score order, stable softmax exponentiation, denominator accumulation, attention state publication, or rollback.
- The compile-only toggle `RUDY_LFM3_ATTN_FORCE_HEAP_SCORES` retains the legacy heap path for controlled A/B regression; not a runtime user setting. The new fixed stack scratch costs approximately 2 KiB per attention-step call regardless of context; global histories beyond 256 still allocate dynamically, avoiding unbounded stack growth.
- `tests/test_suite_native_lfm3_forward.c`: experimental `RUDY_LFM3_FP16_32_REQUIRED=1` selects 32-token native GGUF FP32-vs-paged-FP16 comparison, while ordinary CI keeps its eight-token regression. The longer mode compares all 2048 final normalized output components per token, checks full-vocabulary top-1 on baseline tokens 0–7 and checkpoints 15, 23, 31, and retains budget/rollback/reset tests.
- `tools/ai/lfm3_attention_scratch_ab_benchmark.c`: reproducible 25,000-iteration short-global and short-SWA benchmark, separately compiling the old forced-heap and default stack mode, with Linux linker `--wrap=malloc/free` to verify actual calls. Both variants preserve an identical numerical checksum.

## Real GGUF numerical regression

Windows MSVC Release build and real LFM3-1.7B Q4_K_M GGUF `testNativeLFM3ForwardSuite` **PASS** with `RUDY_LFM3_FP16_32_REQUIRED=1`, 32 full 24-layer causal steps, all final vectors checked vs the native FP32 path.

- **Worst observed absolute FP32-vs-paged-FP16 difference across 32 normalized hidden outputs: 0.142930448**. This is a measured maximum for one specific input sequence, not a proven tolerance across arbitrary prompts or BF16 oracles. Test threshold was 0.25.
- Every evaluated full-vocabulary argmax checkpoint agrees: first 8 tokens `[0,33305,0,0,4,4,64019,7]` plus token positions 15→11, 23→19 and 31→30. **11/11 selected checkpoints** matched. This is not the same as checking all 32 token top-1 predictions.
- Example max-absolute differences at t=15 `0.0609541`, t=23 `0.0885327`, t=31 `0.05083394`. The maximum across all 32 positions was larger at some other point (0.142930448). Quantization error accumulation is nonzero and must be assessed on diverse, natural prompts.
- The existing FP32 1/2/3-token independent NumPy full-model oracle remains PASS; this test does **not** establish an independent PyTorch/BF16 oracle for all 32 positions.
- A 256K **logical** cache session still proves only its *first actual token*, not 256K-token inference.
- Native `testNativeLFM3GenerateSuite` and `testNativeLFM3ChatSuite` passed after the R8-E17 changes.

## Sanitizer, boundary and allocation verification

- Ubuntu/WSL GCC `-Wall -Wextra -Werror` + AddressSanitizer/UndefinedBehaviorSanitizer attention checks PASS in both default stack and forced-heap builds, including global 48 + 260 token tests crossing the stack/heap 257-score boundary, SWA 258 tokens, RoPE reference, SWA rollover, rollback and reset.
- Linux `-O2` A/B: 25,000 reset-and-attend calls per mode, using linker wrappers; **legacy forced heap = exactly 25,000 malloc + 25,000 free** per trial, optimized stack = **0 malloc + 0 free** during the same loop. All checksums equal.
- Development-host timing is very small and noisy: representative A/B CPU totals for 25K global calls were old 6.715 ms vs new 6.527 ms, SWA old 7.893 ms vs new 7.617 ms, but earlier repetitions showed reversals. Therefore **no defensible model throughput/speedup claim** from this microbenchmark. The verified win is elimination of allocation calls, not a proven wall-time reduction.
- `git diff --check` PASS for the modified C files.

## Production and next gates

1. For a quality decision, implement an independent **official LiquidAI/PyTorch BF16 oracle** at 8/32+ positions and evaluate diverse chat prompts, tool calls, longer histories, and Q4/Q6/Q8 formats; compare logits, argmax decisions and drift. This run used token IDs 0..31 as a deterministic test sequence.
2. Quantify the complete native model decode/prefill p50/p95, throughput and **peak process RSS** on the actual Instabox 4-vCPU / 8-GiB instance; CPU-only microkernel timing is not production evidence.
3. Improve long-context attention algorithm (consider safe online-softmax and streaming/blockwise scratch only with a separate numerical parity/rollback gate), avoid excessive O(context) temporary memory and repeat KV traversal.
4. Implement fault injection, allocation denial, cross-page rollback, multi-session fairness; full 232-suite independent regression before enabling paged FP16 as default.
5. No new worktree, no mass staging/reset/stash, and no commit/push for this task. Work in Python compatibility and other concurrent commits was not included.

## Reproduce

- Build: `cmake --build build/lfm3_f0_profile --config Release --target rudy_test -- /m:1 /v:minimal`.
- Long mode (Windows cmd example): `set RUDY_LFM3_FP16_32_REQUIRED=1 && build\lfm3_f0_profile\Release\rudy_test.exe testNativeLFM3ForwardSuite`.
- Ordinary mode: `build\lfm3_f0_profile\Release\rudy_test.exe testNativeLFM3ForwardSuite`.
- Additional generation and chat: `rudy_test.exe testNativeLFM3GenerateSuite`, `rudy_test.exe testNativeLFM3ChatSuite`.
- Build both attention benchmark variants under GCC as documented in `tools/ai/lfm3_attention_scratch_ab_benchmark.c`; old mode requires `-DRUDY_LFM3_ATTN_FORCE_HEAP_SCORES` and allocation counting requires `-Wl,--wrap=malloc -Wl,--wrap=free`.

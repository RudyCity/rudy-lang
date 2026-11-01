# Rudy Lang R8-D0 — First-Party Q4_K / Q6_K Scalar Kernel Verification

Date: 2026-11-01 Asia/Jakarta
Workspace: `G:\project\rudy-lang`, branch `master`, no worktree created.
**Verdict: bounded isolated scalar reference kernel PASS; production/integration gate pending.**

## Implemented
- `include/rudy/ai/native/cpu/lfm3_qk.h`
- `src/ai/native/cpu/lfm3_qk.c`
- `tests/test_suite_native_lfm3_qk.c`
- `tests/fixtures/lfm3_qk_real_vectors.inc`
- `tools/ai/lfm3_qk_emit_c_vectors.py`
- `tools/ai/lfm3_qk_smoke/CMakeLists.txt` (isolated build; **does not alter root CMake, BitNet runtime or Python compiler**).

Dedicated first-party scalar C11 functions:
- `rudy_lfm3_qk_dequantize_checked`: explicit source bytes, destination capacity and elements, block alignment and quant type, preliminary non-finite scale checks, rejects truncated/unsupported input.
- `rudy_lfm3_qk_row_dot_checked`: bounded 256-value scratch buffer, no whole-model dequantization, finite activation checks, deterministic double accumulator.
- Q4_K blocks: 144 bytes / 256 values; Q6_K: 210 bytes / 256 values. Half-float little-endian decoding is explicit; no production dependency on llama.cpp or Python.

## Source of independent ground truth
`tools/ai/lfm3_qk_real_model_oracle.py` extracted five 256-value quant blocks from the original read-only GGUF `G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf` and computed expected exact IEEE 754 F32 bytes via independent installed Python `gguf.quants.dequantize`.
- Two Q4_K samples: `blk.0.shortconv.in_proj.weight` (blocks 0,4).
- Three Q6_K samples: `blk.0.ffn_down.weight` block 0, `token_embd.weight` row 0 block 0 and row 1 block 3.
- Exact packed bytes and F32 reference bits embedded in a tiny generated test fixture; GGUF itself was neither copied, modified nor committed.

## Actual run evidence
1. `python tools/ai/lfm3_qk_real_model_oracle.py` — exit **0**, five samples.
2. `python tools/ai/lfm3_qk_emit_c_vectors.py` — exit **0**, emitted five C fixtures.
3. `cmake -S tools/ai/lfm3_qk_smoke -B build/lfm3_qk_smoke -G "Visual Studio 17 2022" -A x64 && cmake --build build/lfm3_qk_smoke --config Release` — exit **0**, MSVC 19.44 x64.
4. `./build/lfm3_qk_smoke/Release/rudy_lfm3_qk_test.exe` — exit **0**, command `cmd_1793521524979_90092`:
   - five Q4_K/Q6_K **256-float samples with maximum F32 absolute difference exactly 0** against gguf reference;
   - dot product discrepancies: 0, 5.55e-17, 5.96e-09, 3.17e-09, 1.49e-08 (within tolerance);
   - negative checks for truncated source bytes, undersized destination, nonmultiple-of-256 elements, unknown quant type, huge-element overflow, corrupted FP16 +Inf;
   - multiblock (512 values) repeat/cross-boundary consistency.
5. `ctest --test-dir build/lfm3_qk_smoke -C Release --output-on-failure` — exit **0**, 1/1 PASS, command `cmd_1793521540143_tvgcg`.

## Explicit limitations
- **Not yet integrated** with `rudy_native_tensor_view_row`, `rudy_native_dequantize_row_f32`, or LFM3 ShortConv/FFN/attention execution. The standalone CMake test deliberately leaves those production paths unchanged while the R8-C GGUF loader security job is running.
- Five sampled blocks are not exhaustive fuzzing or all-layer numerical parity. The functions accept non-overlapping source/destination as a documented contract; alias defenses and other adversarial pointer tests are still required for production.
- No GPU/AVX2 optimization; scalar correctness baseline only.
- No native LFM3 full forward, logits, or generation; capability remains tensor-bound.
- R8-C independent security remediation must pass first. No release-ready claims.

## Next staged gate
Independently review these operator implementations; add bounded GGUF tensor row-view integration, run per-layer activation oracle and negative tests; then R8-D1 real ShortConv width 7 with exact LiquidAI reference operation order. Maintain separate scoped commits and avoid touching concurrent Python 3.15.2 changes.

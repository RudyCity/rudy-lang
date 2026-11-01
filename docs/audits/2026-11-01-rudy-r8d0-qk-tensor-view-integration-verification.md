# Rudy Lang R8-D0 — Checked GGUF Tensor View Integration Verification

Date: 2026-11-01 (Asia/Jakarta)
Project: `G:\project\rudy-lang`, branch `master`, worktree-free in-place changes.
Scope: **Q4_K/Q6_K GGUF tensor rows, native embedding lookup, tied output logits.** No LFM3 hybrid layer forward or generation is claimed.

## Baseline and security dependency
- Earlier native Q4_K/Q6_K isolated scalar kernel committed as `d18755b`, with five real GGUF test oracle fixtures from independent `gguf.quants.dequantize`.
- R8-C security remediation committed as `a990a5e`; job `clj_1793520908282_c8a4f690` outcome ARTIFACTS_VERIFIED, exit 0. The 10 tokenizer subtests and 14 malformed GGUF cases were rerun in this implementation and pass.
- Concurrent Python 3.15.2 work and unrelated dirty/untracked files were deliberately left unchanged.

## Integrated code paths
- `CMakeLists.txt`: add `src/ai/native/cpu/lfm3_qk.c` to the existing Rudy source target.
- `src/ai/native/tensor.c`: recognize GGML Q4_K 144-byte / 256-element and Q6_K 210-byte / 256-element row layout, reject partial K blocks, use bounds checked row-pointer calculation, expose `rudy_native_tensor_view_dequantize_row_f32` and `rudy_native_tensor_view_row_dot_f32` that take capacity from callers.
- `include/rudy/ai/native/tensor.h`: declare the checked tensor-view APIs. Raw unsized quantization API remains unavailable for Q4_K/Q6_K: this is intentional to avoid untrusted-source out-of-bounds reads.
- `src/ai/native/model.c`: dispatch Q4_K/Q6_K `rudy_native_lookup_embedding` and `rudy_native_compute_logit` through the checked APIs without changing existing BitNet quantization pathways.
- `src/ai/native/cpu/lfm3_qk.c`: produce IEEE 754 infinity/NaN float patterns via bit casts instead of an overflowing MSVC constant expression, removing MSVC warning C4756.
- `tests/test_suite_native_lfm3.c`: integrate actual mapped model tests for Q4_K and Q6_K tensor rows; compare packed bytes and all 256 dequantized floats of five blocks with precomputed independent reference; validate bounded row-dot, read LFM3 token embedding 0, and compute tied LM-head candidate 0 logit. Check insufficient output/activation capacity, out-of-bounds rows and truncated views.

## Real-model source and numerical reference
Read-only GGUF: `G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf`, 1,099,627,808 bytes (previously verified SHA-256 `3793E1E6E2266919D6E015287221B41100175A98EDDABA92E111AED3B05C93C4`). No model copy was created or committed. Independent packed and dequantized fixtures are stored in `tests/fixtures/lfm3_qk_real_vectors.inc` and generated from the Python GGUF reference.

## Actual commands and outcomes
1. `cmake --build build --config Release --target rudy_test` — **exit 0**, MSVC Release build and link. Build of isolated QK standalone test likewise **exit 0** after warning fix. Command `cmd_1793531103777_uoh2n`.
2. `ctest --test-dir build/lfm3_qk_smoke -C Release --output-on-failure` — **exit 0**, 1/1 Q4_K/Q6_K standalone oracle test PASS. Command `cmd_1793531140392_n55an`.
3. `./build/Release/rudy_test.exe testNativeLFM3Suite` — **exit 0**, 1/1 suite PASS, 12.29 seconds, including new real GGUF tensor-view integration test. 5 sampled 256-value blocks, Q4_K/Q6_K, bounded row-dot, embedding and tied LM-head logits PASS. Command `cmd_1793531145097_s8tkg`.
4. `./build/Release/rudy_test.exe testNativeLFM3TokenizerSuite` — **exit 0**, 1/1 suite PASS (10 subtests), 3.36 seconds. 18/18 official LFM3 exact reference token-ID vectors, 19/19 BitNet exact token-ID vectors, GGUF adversarial parser and long BPE tests PASS. Command `cmd_1793531160471_1e0tg`.

**Exact scope result: PASS.** Numerical fixture tolerance for 256-block GGUF comparisons was `1e-5*(1+abs(expected))`; tied logit/dot comparison `1e-4*(1+abs(expected))`. These are externally derived values, not self-comparisons.

## Remaining gates — not a full LFM3 forward or production certification
- Actual ShortConv 7-tap state machine and gated convolution, attention Q/K norm, partial vs full RoPE, GQA, 256-token SWA cache, FFN, 24-layer forward and 1/32-token generation still unimplemented.
- Independent full BitNet 30-layer runtime suite and entire 226-suite regression **were not rerun as part of this patch**; targeted BitNet 19-token oracle regression passed. Run long suite before full R8-D release certification.
- Wider adversarial GGUF fuzzing, quantized pointer overlap defenses, sanitizer/ASAN and OOM injection still required for production GO. Q4_K/Q6_K functionality currently provides a validated scalar CPU reference path, not optimized production inference.
- Model capability status remains `RUDY_NATIVE_CAP_TENSOR_BOUND`; do **not** upgrade to FORWARD_READY or GENERATION_READY based on this gate alone.

## Source control policy
Stage and commit only `CMakeLists.txt`, `include/rudy/ai/native/tensor.h`, `src/ai/native/tensor.c`, `src/ai/native/model.c`, `src/ai/native/cpu/lfm3_qk.c`, `tests/test_suite_native_lfm3.c`, and this report. No new worktree/branch/reset/clean/stash or push.

# Rudy Lang R8-D2B — Real GGUF LFM3 Global + SWA Attention Parity

Date: 2026-11-02 (Asia/Jakarta)
Project: `G:\project\rudy-lang`, branch `master`; in-place scoped native changes, no worktree created, no push.

## Decision

**PASS for real-GGUF 2-token attention-block parity in global layer 2 and sliding-window layer 4**. **NOT** full 24-layer model forward, generation, production readiness or universal cache parity. This extends the standalone operator-core R8-D2A from commit `9f279fe`.

## Model and mathematical contract

Read-only model: `G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf` (1,099,627,808 bytes; 287 tensors; previously certified SHA-256 `3793E1E6E2266919D6E015287221B41100175A98EDDABA92E111AED3B05C93C4`).

LFM3 attention block:
1. Pre-attention RMSNorm with actual `blk.N.attn_norm.weight`.
2. Checked GGUF Q4_K and Q6_K Q, K, V and 16-head raw gate matvec projections.
3. Per-head Q/K RMSNorm with `attn_q_norm.weight` / `attn_k_norm.weight`.
4. Causal 16-head query / 4-head KV GQA: for layer 2 **partial global RoPE** with theta 1,000,000; for layer 4 **full SWA RoPE** with theta 10,000 and bounded 256-token ring.
5. Stable softmax, per-head sigmoid gate, GGUF `attn_output.weight` projection.
6. Sandwich post-attention RMSNorm and residual addition.
7. Transactionally restore the latest KV cache slot and sequence counters if output projection or norm fails. User-provided `hidden_out` is not modified unless the whole operation succeeds.

Official architectural description: https://www.liquid.ai/blog/lfm3 . The reference is a **separate Python NumPy reconstruction using gguf.quants**, not a traced checkpoint PyTorch activation dump; therefore stage-scoped GGUF parity must not be conflated with full official-model parity.

## Code

- `include/rudy/ai/native/lfm3_attention_model.h`: model-integrated bounded attention block step API.
- `src/ai/native/lfm3_attention_model.c`: checked quantized tensor projection, QK norm, causal attention step, sandwich norm and rollback.
- `src/ai/native/lfm3_attention.c`: resolve MSVC overflow warning from `-INFINITY` constant with `-DBL_MAX`; numerical tests retained.
- `CMakeLists.txt`: add native attention core and model source files to existing target. Staging **must exclude** unrelated uncommitted `src/core/bigint.c` line.
- `tests/test_suite_native_lfm3.c`: 2048-F32 real-model output comparison for both tokens 0/1 at **global layer 2 and SWA layer 4**. Verify invalid layer, corrupted output tensor and KV rollback, correct subsequent decode.
- `tools/ai/lfm3_attention_real_gguf_oracle.py`: independent single-token reference.
- `tools/ai/lfm3_attention_real_two_token_oracle.py`: independently reconstructs causal 2-token Q/K RMSNorm, partial/full RoPE, GQA, sigmoid gate and output projection for layer 2 and layer 4, using GGUF quantized weights and NumPy.
- `tools/ai/lfm3_attention_emit_real_c_vectors.py`, `tools/ai/lfm3_attention_emit_two_token_c.py`, `tools/ai/lfm3_attention_emit_swa_c.py`: generate deterministic exact reference F32 bit fixtures.
- `tests/fixtures/lfm3_attention_real_layer2_reference.inc`, `...layer2_token1_reference.inc`, `...layer4_swa_reference.inc`: frozen 2×2×2048 F32 reference bits from external Python engine.
- `docs/audits/2026-11-02-rudy-r8d2b-real-gguf-attention-layer2-oracle.json`, `...layer2-two-token-oracle.json`, `...layer4-two-token-oracle.json`: external GGUF+NumPy reference evidence.

## Verified test results

| Command / gate | Outcome |
|---|---|
| `python tools/ai/lfm3_attention_real_gguf_oracle.py` | exit 0; layer 2 real token0 reference |
| `python tools/ai/lfm3_attention_real_two_token_oracle.py --layer 2` | exit 0; SHA256 of step0 residual `334ef089c5fa4bdcfc7277bb676a297c75a21afa693989d154ced2f7c803e4a8`; step1 `943ae5b183aeeebfdfe11dd2b01c79a86f2bd84e1c944c71bc837ec1fac522d7` |
| `python tools/ai/lfm3_attention_real_two_token_oracle.py --layer 4` | exit 0; SHA256 token0 `cbccf1ca7e66278e8f6ef9e3861aff228ed9c70574e45a6036a5bd48b2c91ea1`; token1 `afbcccdf6e3e58d8b72ab5e8207a4acdc263d824a434d042ff36d08c2678dd4e` |
| `cmake --build build --config Release --target rudy_test` | exit 0 (MSVC Release, `cmd_1793568958369_b98x9`) |
| `./build/Release/rudy_test.exe testNativeLFM3Suite` | exit 0; layer 2 token0 max_abs 9.31323e-09, token1 max_abs 7.45058e-09; layer 4 SWA token0 max_abs 1.49012e-08, token1 max_abs 7.45058e-09; all **8192 F32 values** within `2e-4*(1+abs(ref))`, command `cmd_1793568958369_b98x9` |
| `ctest --test-dir build/lfm3_attention_smoke -C Release --output-on-failure` | exit 0; standalone GQA, partial/full RoPE, ring wrap 255/256/257; command `cmd_1793569016121_je7eg` |
| `./build/Release/rudy_test.exe testNativeLFM3ShortConvSuite` | exit 0, standalone real-model ShortConv regression |
| `./build/Release/rudy_test.exe testNativeLFM3TokenizerSuite` | exit 0, 18/18 LFM3 ID vectors, 19/19 BitNet ID vectors, 14 adversarial GGUF fixtures |

One failed intermediate test was traced to feeding token 0 embedding at time step 1 while the independent reference correctly used token ID 1; after correcting the test input, the full native implementation passed. No tolerance was weakened to bypass a model discrepancy.

## Boundaries and next stages

- Supports verified model configurations and real layer2/4 forward for a **single attention block**, not the whole 24-layer transformer. FFN remains R8-D3.
- 256-window eviction tested by deterministic synthetic 16/4/128 core; real GGUF SWA multi-token parity tested for 2 tokens, not yet >256-token real-model reference.
- Must still compare all attention layers and full-model logits to **official PyTorch reference**, complete memory quotas and rollback stress, run full BitNet forward suite and entire 227-suite regression before production GO.
- No capability escalation to FORWARD_READY or GENERATION_READY; no native full model text generation yet.

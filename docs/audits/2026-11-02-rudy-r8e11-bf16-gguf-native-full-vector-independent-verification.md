# Rudy Lang R8-E11 — Three-Way Real 21-Token Full-Vector Inference Audit

Date: 2026-11-02 (Asia/Jakarta)
Workspace: G:/project/rudy-lang, master
Certification: **PASS** on independent Q4_K_M GGUF NumPy versus native C mathematical parity for real 21-token Indonesian arithmetic prefix and ALL 24 × 2,048 hidden-state components, with verified original BF16 reference. **Not a production GO.**

## Evidence integrity and model sources

Three genuinely different execution paths:
1. **Official BF16** LiquidAI/LFM3-1.7B `Lfm3ForCausalLM`, genuine safetensors SHA256 `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`, original upstream Transformers model, PyTorch 2.6.0 CUDA, original Jinja-derived 21 input token IDs.
2. **Independent GGUF NumPy** uses original `G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf` (1,099,627,808 bytes), `gguf.quants.dequantize`, NumPy F64 dot accumulation, separate causal ShortConv, global/sliding GQA attention, RoPE and SwiGLU, with layer-major streaming of all 21 tokens. Never invokes Rudy code or official BF16 model operators.
3. **First-party Rudy native** C implementation operating real quantized GGUF. A research-only direct operator replay uses the existing model tensor descriptors and state APIs without touching the production forward code or kernel. The replay's final 2,048-dimensional hidden output was checked against `rudy_lfm3_forward_token` output: **maximum F32 component difference 0**.

Prompt: `math_id`, user "Berapa hasil 12 dikali 7?", no system, thinking disabled. Source of token IDs: actual upstream Jinja2/HF tokenizer, verified same 21 IDs in both official and native JSON records. All full-vector files are **24 x 2,048 little-endian F32 = 196,608 bytes**, kept exclusively under Git-ignored `build/`.

## Independent-oracle self-validation gate

Before using the new layer-major prefill oracle for the 21-token diagnosis, the script was run on the **existing independent R8-E6 sequence [0,1,2]**. All 24 recorded final-token layer norms matched the previously frozen token-major NumPy oracle, with **max absolute layer-L2 delta ~4.7065e-7**. This guards against a new vectorized NumPy transcription error.

## 21-token 49,152-component parity result

- Independent NumPy GGUF vs native Rudy GGUF: **24/24 layers, 49,152/49,152 components PASS** within `2e-4*(1+abs(reference))`.
- Maximum absolute component difference: **5.662441253662109e-7**.
- Minimum layerwise cosine similarity: **0.9999999999998073** (effectively exact).
- Native forward-vs-native operator replay last 2,048-element output max component delta: **0**.
- Independent NumPy candidate logits on same prompt (from final normalized hidden state and tied GGUF embedding): ID 873 `16.6290340423584`, ID 24359 `16.373703002929688`, EOS 124900 `6.132213592529297`.
- Independent GGUF reference minus native scores for these candidates: `[-1.8576416e-6, -1.8970703e-6, +9.525293e-7]`. Thus native and independent GGUF both rank 873 above 24359.
- Official BF16 ranks ID 24359 (17.5) above 873 (16.5), while Q4_K_M GGUF independently and natively ranks 873 (16.6290) above 24359 (16.3737).
- BF16-vs-GGUF NumPy **minimum per-layer cosine ~0.9319250**, **max per-layer RMSE ~0.07579173**; that scale of true quantization/precision divergence far exceeds the <=5.67e-7 NumPy GGUF-vs-native maximum component discrepancy.

**Conclusion for THIS input prefix**: The 1st generated token rank reversal is explained by the difference between official BF16 weights/arithmetic and Q4_K_M GGUF weights/arithmetic, not by detectable native Rudy implementation drift. This substantially narrows the error source. It does not prove precise attribution of every component to weight quantization alone (official BF16 vs F32 accumulations also differ), and does not certify all prompts, full vocabulary rankings or quality.

## Reproducible scripts, commands and outputs

- `tools/ai/lfm3_r8e11_independent_numpy_prefill.py --case probe3` checks independently frozen three-token reference before the 21-token run; the 21-token run outputs `docs/audits/2026-11-02-rudy-r8e11-math-independent-gguf-numpy.json` and ignored `build/lfm3_r8e11_math_gguf_numpy_24x2048.f32`.
- `tools/ai/lfm3_official_bf16_parity.py --case math_id --tokens 1 --layer-trace --layer-vectors-file build/lfm3_r8e11_math_bf16_24x2048.f32` outputs `docs/audits/2026-11-02-rudy-r8e11-math-official-bf16-vectors.json`.
- Native `RUDY_LFM3_OFFICIAL_TRACE_CASE=math_id RUDY_LFM3_OFFICIAL_TRACE_TOKENS=1 RUDY_LFM3_OFFICIAL_TRACE_DIAGNOSE=1 RUDY_LFM3_OFFICIAL_TRACE_VECTORS_FILE=build/lfm3_r8e11_math_native_24x2048.f32` with `testNativeLFM3OfficialTraceSuite` writes small JSON to ignored build/ and 24x2048 raw activation arrays. The native MSVC Release isolated build and test **both returned exit code 0**; test's operator replay and forward values are bit-for-bit identical.
- `tools/ai/lfm3_r8e11_three_way_vector_compare.py` validates original checkpoint signature, prompt ID prefix hash, original per-layer output L2 norms and GGUF vector hash. It computes per-layer cosine, RMSE and full-component tolerance. `docs/audits/2026-11-02-rudy-r8e11-three-way-24x2048-vector-comparison.json` contains the independent numerical proof.

## Full 232-suite regression

An **earlier isolated MSVC Release R8-E10 build** completed the entire Rudy test battery. `build/lfm3_r8e10_full232.exit` contains **0**, and `build/lfm3_r8e10_full232.log` finishes with **232 registered / 232 executed / 232 passed / 0 failed**, total duration 1,046.52 seconds. This includes substantial BitNet full-model and LFM3 native tests. The R8-E11 source for the new optional vector trace was compiled in a **separate, later** isolated build `build/lfm3_r8e11_isolated/Release/rudy_test.exe`; its focused real native trace suite completed exit 0, including max 2,048-component difference **0** between direct operator replay and native forward. The independent GGUF NumPy 21-token oracle and triage comparison also exited 0. **Do not imply that the whole 232-suite battery was rerun on the newer R8-E11 binary; the two evidence gates are separate.**

## Release boundaries and next experiments

- No production inference kernel or GGUF weights changed; no token-score bias, no post-hoc output manipulation.
- Quantization/precision was proven the relevant source of the observed math prompt rank flip; this does not guarantee BF16 outputs on Q4_K_M. A **higher-precision GGUF quant** (Q6_K, Q8_0), if commercially licensed / available, should be tested against the same genuine official BF16 model, with controlled file sizes, memory budgets and multiple prompts. Retain Rudy Q4 native exact GGUF parity tests for regressions.
- Actual Instabox 4-vCPU/8-GiB p50/p95, full long-prompt SWA wrap, multi-tenant fairness, full 232-suite and LFM Open License v1.0 commercialization constraints still apply.
- No new worktree, no unrelated Python 3.15.2 edits/reset/stash, no push. Stage only these R8-E11 files.

*Notes:* This audit derives evidence from executed original upstream BF16, independent GGUF NumPy and first-party C tests. It does not purport to test official quantization tool internals or user-visible answer quality.

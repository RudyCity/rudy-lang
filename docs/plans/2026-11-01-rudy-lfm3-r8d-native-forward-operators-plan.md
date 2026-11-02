# Rudy Lang LFM3 R8-D — First-Party Native Forward Operator Implementation Plan

**Date:** 2026-11-01 (Asia/Jakarta)
**Workspace:** `G:\project\rudy-lang` on `master`; **in-place only, no worktree, no reset/stash/clean, no push without request**.
**Dependencies:** R8-B completed and tested; R8-C tokenizer exact 18-vector parity verified with independent cached official HF tokenizer `tokenizer.json` (SHA256 `7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701`); **R8-C tokenizer GGUF parser security audit outstanding until remediation verified**. Do not declare R8-D model forward ready before closing security issues.

## 1. Measured model truth, not hypothetical LFM topology

Read-only source: `G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf`, **1,099,627,808 bytes**, SHA256 `3793E1E6E2266919D6E015287221B41100175A98EDDABA92E111AED3B05C93C4`.
- 24 layers, 287 bound tensors: 13 ShortConv at `0,1,3,5,7,9,11,13,15,17,19,21,23`; 11 attention at `2,4,...,22`, 5 SWA at `4,8,12,16,20` with **window 256**; six global at `2,6,10,14,18,22`.
- Embedding 2048, FFN 7680, attention 16 query heads / 4 KV heads, head_dim=128, ShortConv cache width **7** and in-projection **6144** (3×2048).
- RoPE global base **1,000,000**, SWA base **10,000**, tensor`rope_freqs.weight` present. Attention has Q/K norm and head-gate, FFN has gate/up/down. Do **not** accidentally substitute BitNet's NeoX RoPE, ReLU-square, I2_S, or 30-layer graph.
- Quantization inventory **Q4_K=136**, **Q6_K=18**, **F32=133**. Existing `rudy_native_tensor_view_row` and `rudy_native_dequantize_row_f32` currently support Q4_0/Q5_0/Q8_0/I2_S, **not Q4_K/Q6_K**, so a dedicated R8-D kernel gate is mandatory.

## 2. Independent numerical reference fixtures now available

`tools/ai/lfm3_qk_real_model_oracle.py` reads bounded packed 256-element blocks from the real GGUF and applies `gguf.quants.dequantize` (independent reference), generating `docs/audits/2026-11-01-rudy-r8d-qk-real-gguf-oracle.json`.
- **Q4_K**: 256 values per **144-byte** block; first and fifth block of `blk.0.shortconv.in_proj.weight`.
- **Q6_K**: 256 values per **210-byte** block; first block of `blk.0.ffn_down.weight`; first block of `token_embd.weight` row 0 and fourth block of row 1.
- Each fixture contains packed input bytes, IEEE F32 little-endian reference outputs, SHA-256 of expected result and deterministic dot reference. Do not substitute invented toy numbers; verify exact output with reasonable explicit float tolerances and diagnose differences.
- Python oracle test already ran successfully with 5 samples on this machine. Production code must **not** depend on Python / gguf at runtime.

## 3. Incremental implementation and gates

### R8-D0: Q4_K/Q6_K scalar bounded dequantization and row-dot
**Implementation status (2026-11-02): scoped PASS.** Isolated kernels `d18755b`, bounded GGUF integration `2f95a6f`, 5 real packed Q4_K/Q6_K blocks and native embedding/tied-logit tests passed.
Implement in new or existing **first-party native C** scalar/tensor code. Use bytes from validated `RudyNativeTensorView` with explicit `src_bytes`, `dst_capacity` and `elements`; never perform unchecked output indexing or unaligned casts. Avoid whole-model dequantization; stream one row/block at a time. Reject unsupported quant types, invalid 256-block alignment, overflow and truncated packed input.
- Tests: all 5 real packed blocks vs independent GGUF F32 oracle arrays, row-dot vs deterministic Python oracle, bounds negatives including src_bytes=143/209, output_capacity=255, elements=255, overflow and corrupt views.
- Acceptance: complete numerical parity of sampled quantized data; unchanged BitNet inference/tokenizer suite. Separate scoped commit, doc and independent reaudit.

### R8-D1: Single ShortConv block, actual GatedConv math
**Implementation status (2026-11-02): scoped PASS.** Commit `5571354` implements width-7 gated ShortConv with state for 13 layers, verified real layer0 parity and BitNet regression as recorded in `docs/audits/2026-11-01-rudy-r8d1-shortconv-real-gguf-verification.md`.
Match upstream LiquidAI model graph to exact tensor names from GGUF and verified reference tracing. Resolve which 6144 in-proj partitions correspond to B/C/gate and exact activation, convolution 7-tap causal ordering, RMS norms/residuals, post-FFW norms and initialization semantics before implementing. Do not guess from shape.
- 13 ShortConv layer states hold seven 2048-element activation slots each; sequence-scoped, bounded, per-request ownership with rollback on failure.
- Tests: controlled synthetic convolution + gate, first real layer position 0,1,7 and step vs prefill parity against a trusted reference activation dump; no silent fake pass.

### R8-D2: 16×(Q), 4×(KV) attention and SWA/global dual state
**Implementation status (2026-11-02): core and two real attention block cases PASS; full 11-attention-layer certification pending.** `9f279fe` implements sequence-scoped native GQA, head gating, partial/full RoPE, bounded SWA ring and numerical Python oracle checks through token 257. `3742fae` binds actual GGUF Q/K/V, QK normalization, head gate, output projection, sandwich norm and residual; external GGUF+NumPy output parity for two tokens of global layer2 and SWA layer4 (8192 F32 values) passed. See `docs/audits/2026-11-02-rudy-r8d2b-real-gguf-global-swa-attention-verification.md`. No full-model forward or generation is claimed.
Use actual attention Q/K rmsnorm (128); full RoPE for SWA but partial RoPE on the highest-frequency half in GLOBAL attention (the other half remains unrotated); 4-group GQA; SIGMOID per-head gate; Q/K/V and output projections, causal mask. Official upstream LFM3 architecture sources: https://www.liquid.ai/blog/lfm3 and https://huggingface.co/blog/LiquidAI/lfm3 . Validate tensor row orientation from immutable GGUF registry; do not assume PyTorch layout.
- Separate five SWA ring buffers of width 256 from six global KV buffers; strict per-sequence memory quota, overflow checks, no unbounded 262144-token allocation. Guard rollback, reset, concurrent streams, prefill/decode consistency.
- Tests: synthetic Q/K parity, RoPE even/odd layout agreement, sliding-boundary positions 255/256/257, GQA and attention output parity vs reference.

### R8-D3: FFN and block composition
**Implementation status (2026-11-02): single-token 24-layer native forward + independent GGUF/NumPy oracle PASS.** FFN isolated gate committed `6582e71`. New first-party 24-layer composer executes 13 ShortConv + 11 attention + 24 FFN blocks, final output_norm and tied candidate logits for real token0; 24 per-layer L2 norms and final token0/EOS logits match a separately generated NumPy GGUF reference. See `docs/audits/2026-11-02-rudy-r8d3-full24-native-forward-verification.md`. This does not certify multi-token decoding, full-vocab top1, official PyTorch parity, or production performance; those remain gated.
Apply correct LFM3 SwiGLU (not BitNet ReLU²), RMS/pre-post norms and residual paths for all 24 layers, in correct order; checked quantized FFN gate/up/down row matvec.
- Tests: single real FFN block and first conv/attention block numerical parity, then all-layer smoke with finite-value checks and memory bounds.

### R8-D4 / R8-E: Full real GGUF forward, 1/32-token generation
**R8-E4B AVX2 QK kernel (2026-11-02): scoped PASS, production NO-GO.** x86 Windows runtime AVX2 dispatch preserves the independently verified scalar Q4_K/Q6_K fallback; an isolated /arch:AVX2 helper vectorizes FP64 dot accumulation on 256 dequantized F32 values with NaN/Inf rejection. Real GGUF 250k-iteration Q4_K kernel microbenchmark was ~2.26x faster, Q6_K ~1.8-2.0x; 8-token chat on 4 workers 31.719s forced scalar vs 20.813s AVX2, exit 0. 32 tokens 47.156s AVX2 vs previous R8-E4A 86.594s; Windows RSS ~1106 MiB, not a container quota measurement. Full forward/attention/FFN/tokenizer/greedy/3-token generation targeted suites and real QK AVX2+scalar negative tests PASS. See docs/audits/2026-11-02-rudy-r8e4b-avx2-qk-optimization-verification.md. Reusable session worker pool trial was slower and reverted without commit; official model multi-token parity, 4-vCPU Instabox p95 and production release remain NO-GO.
**R8-E4A CPU throughput (2026-11-02): development gate PASS, production NO-GO.** First-party parallel read-only Q4_K/Q6_K GGUF matvec for ShortConv, attention, FFN and separate 128k tied-head sampling; Windows bounded default 4 workers (optional explicit 1/2/4/8), scalar fallback otherwise. One real-model 24-layer warm forward 4.476s serial vs 1.774s with 4 workers (2.52x), 1.434s with 8 workers. Chat 8 tokens 85.43s previous vs 36.86s optimized, chat 32 tokens 198.50s vs 86.594s; same outputs, direct exit0; measured chat peak RSS about 1106 MiB on 8C/16T Windows host. All targeted native/BitNet-tokenizer oracles PASS. See docs/audits/2026-11-02-rudy-r8e4a-parallel-cpu-lfm3-verification.md. True 4-vCPU Instabox p95, official multi-token PyTorch parity, persistent worker pool, full regression and release approval remain outstanding.
**Implementation status (2026-11-02): R8-E1 full-vocabulary greedy scorer PASS for independently verified single-token model output.** All 128,000 tied Q6_K GGUF LM head rows are scored by first-party Rudy C, and top1 token ID 0/logit 14.6232758 matches the separate streamed GGUF+NumPy oracle. See `docs/audits/2026-11-02-rudy-r8e1-full-vocab-greedy-verification.md`. Autoregressive multi-token generation, official PyTorch next-token parity, performance and production readiness remain NO-GO.
**Implementation status (2026-11-02): R8-E3 native chat-text bridge PASS for a bounded system/user message subset.** Chat tokens are assembled from verified control IDs and ordinary BPE for untrusted contents, with 3/3 exact official-HF tokenizer prompt-ID vectors. Real GGUF prompt "Hi" generated 1, 8 and 32 tokens with exit code 0 (output 1 token: "Hello"; 8: "Hello! How can I help you today"; 32: starts with a greeting but truncated mid-JSON at output cap). See docs/audits/2026-11-02-rudy-r8e3-native-chat-text-verification.md. Full-model official PyTorch multi-token parity, complete Jinja features and production performance remain NO-GO.
**Implementation status (2026-11-02): R8-E2 bounded native token-ID decode 3-step functional smoke PASS, release NO-GO.** `docs/audits/2026-11-02-rudy-r8e2-native-three-token-generation-verification.md` records real GGUF 24-layer autoregressive decoding with cache continuation over 3 generated token IDs. The first greedy token matches independent NumPy; later tokens are not yet independently certified. ChatML, tokenizer, official full-model multi-token parity and performance certification still pending.
Only after stage gates, build full inference entry point with explicit capability status `FORWARD_READY` then `GENERATION_READY` **only if actually verified**. Compare real input prompt embeddings, per-layer activations, final logits/top-k, deterministic greedy token IDs and text against independent oracle. Benchmarks: prefilling tokens/s, decode tokens/s, peak RSS, mapped model size, latency, 4vCPU/8GB CPU feasibility, and no `llama.dll` import in runtime binary.

## 4. Operating and release constraints

- One writer per native file group. The concurrent Python 3.15.2 compiler work and dirty `src/stdlib/builtin_stdlib_io.c` must remain unchanged. The existing unrelated `.kilo/worktrees/spangle-hoverfly` must not be touched or used for this project.
- Tests with `assert` must run with `NDEBUG` disabled (existing CMake contract). Compile MSVC x64 Release and run `rudy_test.exe testNativeLFM3TokenizerSuite`, `testNativeLFM3Suite`, dedicated operator suites, then `testNativeInferenceSuite` and whole 226+ suite at appropriate cert gate.
- Vendor/reference libraries are allowed **only to generate test oracle evidence**; native production must use Rudy's own kernels, loader and scheduler.
- Must not declare parity by comparing a function to itself. Security tests include malformed GGUF, arithmetic overflow, allocation failure and rollback without leaks.
- Document tests, exact exit codes, commit hash, and independent review in `docs/audits`. If any gate fails, keep verdict **NO-GO**, do not silently downgrade acceptance criteria.

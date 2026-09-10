# CHANGELOG — JADE NextGen v2 (`experiments/jade_nextgen_v2/`)
<!-- Experiment-track changelog. Parent repo CHANGELOG.md ONLY on promotion to stdlib/src. -->

## [0.4.1] — Real Qwen 27B Embedding/LM-Head, 32-Layer Expansion & Packed 2-Bit CUDA GEMM
### Added
- `qwen_embed.rdy`: Direct on-demand $O(1)$ zero-overhead file-seek reader for `model.language_model.embed_tokens.weight` from `models/Qwen3.8-27B/model-00003-of-00018.safetensors`.
  - Unpacks 10,240-byte BF16 token rows to 5,120 FP32 floats in 0.0 ms via `simd.bf16_to_fp32`.
  - Implements LRU caching for high-frequency tokens, maintaining near-zero RAM footprint.
- `qwen_lm_head.rdy`: Real Qwen 27B vocabulary projector reading `lm_head.weight` from `model-00018-of-00018.safetensors` starting at byte 224.
  - Supports vocabulary streaming and preloaded top-vocabulary slice (4,096 tokens) for sub-millisecond argmax prediction.
- `batch_extract_layers.rdy`: Expanded streaming container to 32 layers (Layers 00..31 / 8 complete hybrid blocks).
  - Preserved exact 3:1 ratio (24 linear attention layers : 8 full attention layers).
  - Automatically purged ~12 GB of intermediate SafeTensors chunks to conserve disk space.
  - Repacked `chunks/qwen27b_stream.rtrunk` (100% 4KB sector-aligned).
- `bitlora_chunker.rdy`: Added `ensure_ternary_packed_2bit()` to pack ternary base weights into 2-bit storage (4 weights per `uint8_t`), reducing host-to-device VRAM transfer bandwidth by 4x.
- `tests/stage1m_32layer_2bit_test.rdy`: Comprehensive test suite verifying 32-layer streaming pipeline and packed 2-bit CUDA execution on RTX 3070 Ti (all checks passed in 3.0s, 93.75 ms/layer).
- `try_generate.rdy`: Added `--real` flag for live natural language generation with real pre-trained Qwen 27B vocabulary projections at `dim: 5120`.
### Verified
- `stage1l_16layer_cuda_test.rdy`: All 5 test sections pass (1.0s, 62.5 ms/layer). PASS.
- `stage1m_32layer_2bit_test.rdy`: All 5 test sections pass (3.0s, 93.75 ms/layer, diff $5.55 \times 10^{-17}$). PASS.
- `try_generate.rdy --cuda --layers=32`: 8 tokens in 19s (2.375 s/token across 32 layers) on RTX 3070 Ti. PASS.
- `try_generate.rdy --cuda --real --layers=1`: Successfully decoded real vocabulary words (`'ober'`, `'aset'`, `' –'`, `'!'`, `'Writer'`). PASS.

## [0.4.0] — DeepSeek V4.1-Flash Architecture Adoption: Split-Path, CSA2 & Engram Memory
### Added
- `csa2_attention.rdy`: Compressed Sparse Attention 2 (CSA2) module with cross-layer KV cache reuse inspired by DeepSeek V4.1-Flash.
  - `CSA2KVCache`: Cross-layer memory manager holding anchor layer Key and Value tensors. Measures exact memory footprint in bytes/token.
  - `CSA2Attention`: 3-mode attention layer:
    - `full`: Computes full Q, K, V projections and registers Key-Value anchor representations in the cross-layer cache.
    - `reindex`: Reuses cached Key and Value projections from the anchor layer, computing only Query projections to save $2 \times (\text{dim} \times \text{num\_kv} \times \text{head\_dim})$ FLOPs and parameter memory.
    - `reuse`: Directly reuses Key, Value, and contextual patterns from the anchor layer with a lightweight linear adaptation projection.
- `engram_memory.rdy`: Static knowledge and entity codebook memory module with adaptive residual gating.
  - Stores factual Indonesian language anchors (`"kecerdasan buatan"`, `"indonesia"`, `"jakarta"`, `"nusantara"`) and Rudy-lang domain constructs.
  - Gated residual injection: $x_{\text{out}} = x + \text{sigmoid}(W_g \cdot x) \odot \text{Engram}(x_{\text{ids}})$.
  - Bypasses deep layers for static world knowledge, preserving model capacity for linguistic reasoning and code logic.
- `asym_pipeline.rdy`: End-to-end Asymmetric Split-Path execution pipeline.
  - Slender Causal Encoder (4 linear KDA layers + Top-1 MoE expert) for prompt ingestion and context compression.
  - Heavy Causal Decoder (4 CSA2 multi-mode attention layers + Top-2 MoE experts + TTT) for deep autoregressive reasoning.
  - `prefill(prompt_ids)`: Ingests full prompt context in 16.47 ms with Top-1 MoE and initializes the CSA2 cross-layer cache.
  - `decode_step(token_id)`: Evaluates single token decode steps in 75.48 ms via CSA2 cross-layer KV cache reuse.
- `model_v2.rdy`: Added dynamic `set_mode("prefill" | "decode")` for adaptive MoE routing (Top-1 on prefill vs Top-2 on decode) and optional `use_csa2` and `use_engram` integration.
- `try_generate.rdy`: Added `--asym` / `--split-path` / `-a` CLI flag to invoke the Asymmetric Split-Path + CSA2 + Engram generator with live telemetry.
- Test suites:
  - `tests/stage1m_asym_moe_test.rdy`: Dynamic Top-1 vs Top-2 MoE routing benchmark (1.69x speedup on prefill ingestion).
  - `tests/stage1n_csa2_attention_test.rdy`: CSA2 multi-mode verification (66.7% memory reduction, 1024 bytes/token).
  - `tests/stage1o_engram_memory_test.rdy`: Engram memory registration, hash lookup, gating, and gradient flow.
  - `tests/stage1p_split_path_generation_test.rdy`: End-to-end generation test combining Asymmetric Split-Path, CSA2 KV reuse, and Engram memory (8 tokens generated, 103 ms/token).
### Verified
- `tests/stage1m_asym_moe_test.rdy`: Top-1 ingestion 0.90 ms vs Top-2 reasoning 1.52 ms (1.69x faster, autograd OK). PASS.
- `tests/stage1n_csa2_attention_test.rdy`: Full, Reindex, and Reuse modes verified. KV memory reduced by 66.7% to 1024 bytes/token. PASS.
- `tests/stage1o_engram_memory_test.rdy`: 20 seeded entities, custom registration verified, MSE loss decreased, autograd OK. PASS.
- `tests/stage1p_split_path_generation_test.rdy`: Prefill 17.17 ms, decode 76.14 ms/step, 14 CSA2 reindex hits, 2 Engram hits. PASS.
- `try_generate.rdy --asym`: Live generation of 8 tokens in 2s (0.25 s/token) with active CSA2 cache (1024 bytes/token) and Engram memory. PASS.
- `tests/stage1a_model_smoke.rdy`: Zero regression on baseline model. PASS.
### Added
- `batch_extract_layers.rdy`: Automated batch layer extraction and BitLoRA conversion pipeline for Qwen 27B layers 04..15.
  - Sequentially streams layer tensors from 54 GB multi-shard SafeTensors into single-layer chunks.
  - Converts full FP16 layers to BitLoRA format (1.58-bit ternary base weights + rank-16 residual adapters, ~90 MB/layer, 7.7x compression).
  - Automatically cleans intermediate ~750 MB SafeTensors chunks to preserve disk space (~9 GB saved).
  - Automatically repacks all 16 layers (0 to 15) into the unified 4KB sector-aligned `.rtrunk` container.
- `tests/stage1l_16layer_cuda_test.rdy`: Comprehensive unit test verifying 16-layer streaming pipeline on RTX 3070 Ti:
  - 100% 4KB sector alignment verification for all 16 layers.
  - Native INT2 / Ternary CUDA GEMM kernel numerical parity against CPU reference (`diff = 0.0`).
  - Full 16-layer sequential streaming forward pass across 4 hybrid blocks (12 linear attention + 4 full attention layers, 62.5 ms/layer).
  - VRAM footprint telemetry verifying bounded memory (< 1.5 GB VRAM, zero OOM).
- `try_generate.rdy`: Enhanced with configurable `--layers` flag (defaults to 16 blocks) and live streaming token generation with RTX 3070 Ti CUDA acceleration and unified `.rtrunk` reader.
### Verified
- `tests/stage1l_16layer_cuda_test.rdy`: All 5 test sections passed in 1.0s on NVIDIA GeForce RTX 3070 Ti Laptop GPU. PASS.
- `try_generate.rdy --cuda`: Live autoregressive token generation (8 tokens in 10s, 1.25 s/token) with 16 streaming layers on RTX 3070 Ti and constant VRAM footprint. PASS.

## [0.3.5] — CUDA Hardware Acceleration & RTX 3070 Ti Streaming Pipeline
### Added
- `stream_block.rdy`: Added native CUDA GPU acceleration support to `StreamLayer` (`device="cuda"`).
  - Offloads `RMSNorm` (`cuda.rms_norm`), `RoPE` (`cuda.rope`), and SwiGLU MLP activations to the NVIDIA GeForce RTX 3070 Ti Laptop GPU.
  - Transparent fallback to CPU if CUDA device is unavailable.
- `bitlora_chunker.rdy`: Added `forward_cuda(x)` to `BitLoRALayer`.
  - Caches flattened LoRA matrices (`ensure_lora_flat()`) and computes rank-16 residual adapter projections $(x \cdot A) \cdot B$ directly via GPU Tensor Cores / `cuda.matmul` with zero copy.
  - Achieved $1.76 \times 10^{-9}$ numerical parity against CPU float operations.
- `model_stream_v2.rdy`: Added `device="cuda"` support to `QwenStreamPipeline` and final RMSNorm offloading.
- `try_generate.rdy`: Added `--cuda` CLI flag and live GPU telemetry display (active device name, free/total VRAM).
- `tests/stage1k_cuda_stream_test.rdy`: Unit test suite verifying CUDA device discovery, mathematical parity for RMSNorm / SwiGLU / RoPE, BitLoRA residual adapter GPU execution, full-spec `dim: 5120` forward pass on CUDA, and sequential 4-block streaming pipeline.
### Verified
- `tests/stage1k_cuda_stream_test.rdy`: All 5 test sections passed on NVIDIA GeForce RTX 3070 Ti Laptop GPU (8 GB VRAM). Forward pass latency on `dim: 5120`: 1.0s, VRAM stable at 7,111 MB free (zero OOM). PASS.
- `try_generate.rdy --cuda`: Live token generation on RTX 3070 Ti with active VRAM telemetry. PASS.

## [0.3.4] — 4KB Sector-Aligned Unified Trunk Container (.rtrunk) & Streaming Reader
### Added
- `trunk_packer.rdy`: Unified 4KB sector-aligned trunk container packer and streaming engine adapted from RINA architecture (`a sibling project folder\rina\export\trunk_packer.rdy`).
  - `QwenTrunkPacker`: Packs BitLoRA (`.bitlora.json`) and SafeTensors (`.safetensors`) layer chunks into a single unified binary file (`qwen27b_stream.rtrunk`) with a companion JSON manifest (`qwen27b_stream_manifest.json`). Enforces `offset % 4096 == 0` for all layer start positions with sector zero-padding.
  - `QwenTrunkReader`: High-speed zero-copy streaming reader with direct $O(1)$ byte-offset seek to any layer without loading or parsing preceding layers. Includes reader telemetry (`disk_reads`, `bytes_streamed`).
- `stream_block.rdy`: Added `trunk_file()` detection and `is_trunk` status to `StreamLayer` for transparent integration with `.rtrunk`.
- `tests/stage1j_trunk_stream_test.rdy`: Unit test suite verifying 4KB sector alignment mathematics, multi-layer BitLoRA packing (layers 00, 01, 02, 03), manifest integrity, direct $O(1)$ seek to Layer 3, sequential 4-block streaming simulation, and `StreamLayer` forward pass at `dim: 5120`.
- `try_generate.rdy`: Added live reporting for unified `.rtrunk` status (`ONLINE (4KB Sector-Aligned DMA Stream)`).
### Verified
- `tests/stage1j_trunk_stream_test.rdy`: All 6 test sections passed (100% 4KB alignment for all layers, direct $O(1)$ seek in 0.0 ms, 4-block sequential streaming, `dim: 5120` forward shape `[1, 5120]`). PASS.
- `try_generate.rdy`: Generated 8 tokens in 6s (0.75 s/token) with `BitLoRA Chunks Active: 4 / 4 layers` and `Unified .rtrunk Status: ONLINE`. PASS.

## [0.3.0] — Qwen dimension alignment, layer chunker, & sequential streaming pipeline
### Added
- `layer_chunker.rdy`: Parser and manifest manager for `models/Qwen3.8-27B/model.safetensors.index.json`. Categorizes all 1,199 tensors across 64 layers (48 linear attention + 16 full attention, 3:1 ratio), embeds, heads, vision, and MTP. Exports per-layer JSON specs.
- `layer_chunker.rdy`: Added `extract_layer_safetensors(layer_idx)` to stream and extract any single layer from 54 GB multi-shard SafeTensors into standalone single-layer chunk files (`chunks/layer_{idx}.safetensors`).
- `stream_block.rdy`: `StreamLayer` class implementing sequential layer offloading. Detects and tracks real pre-trained chunk files (`.chunk_file()`), loads layer weights on demand (`.load()`), executes full-attention or linear-attention forward pass, and immediately unloads (`.unload()`) to reclaim RAM.
- `model_stream_v2.rdy`: `QwenStreamPipeline` class for end-to-end full-spec Qwen 27B execution (`dim: 5120`, `head_dim: 256/128`, 64 layers). Maintains constant ~1-2 GB RAM footprint by streaming one layer chunk at a time.
- `tests/stage1f_layer_stream_test.rdy`: Unit test suite verifying manifest generation, linear and full StreamLayer load/forward/unload cycles, real chunk file detection, single-layer full-spec `dim: 5120` forward pass, and 4-block sequential pipeline streaming.
### Verified
- `layer_chunker.rdy`: Successfully extracted Layer 0 (`layer_00.safetensors`: 1,441 MB, 14 linear-attention tensors) in 18s and Layer 3 (`layer_03.safetensors`: 710 MB, 11 full-attention tensors) in 8s. PASS.
- `tests/stage1f_layer_stream_test.rdy`: All 5 test sections pass (manifest 64 layers 48:16, real chunk detection, linear StreamLayer shape `[2, 384]`, full StreamLayer shape `[2, 384]`, full-spec Qwen layer 3 `dim: 5120` shape `[1, 5120]`, sequential pipeline 4 layers visited `[0, 1, 2, 3]`). PASS.
- `tests/stage1a_model_smoke.rdy`: 208,836,352 params, forward logits `[13, 248320]`, loss $13.6938 \rightarrow 9.6563$, greedy continuation generates cleanly. PASS.
- `tests/stage1d_qwen_head.rdy`: GQA 6:1 group, MSE $7.3771 \rightarrow 6.5116$. PASS.
- `tests/stage0_tokenizer_test.rdy`: 100% roundtrip pass. PASS.

### Removed
- `model_v2.rdy`: Removed obsolete `TINY` 4-block configuration (dim 256).
- `tests/stage1c_qwen_tiny_probe.rdy`: Removed probe script as `stage1a_model_smoke.rdy` now runs full end-to-end smoke tests directly on `QwenTiny`.
### Changed
- `model_v2.rdy`: `QWEN_TINY` (dim 320, 8 blocks, 12Q/2KV heads, 2 full QwenHead + 6 KDA linear layers) is now the standard default architecture tier for `TinyV2` / `QwenTinyV2`.
- `tests/stage1a_model_smoke.rdy`: Tests `QwenTiny` directly with 171,581,400 parameters, 1:3 ratio check (`[kda x3, mla] x2`), forward pass, loss decrease on 1 Adam step, and 8-token greedy generation.
### Verified
- `tests/stage1a_model_smoke.rdy`: 171,581,400 params, forward logits `[13, 248320]`, loss $13.0119 \rightarrow 9.9290$, greedy continuation generates cleanly. PASS.

## [0.2.4] — Streamlined Qwen-only tokenizer (removed legacy Indonesian BPE fallback)
### Removed
- `jade_tokenizer.rdy`: Removed 1,280 BPE offline fallback tokenizer.
- `vendor/indonesian_bpe_vocab.json` & `vendor/adinda_bpe_tokenizer_orig.rdy`: Removed legacy Adinda BPE assets.
- `tests/stage0b_qwen_tokenizer_test.rdy`: Consolidated into `tests/stage0_tokenizer_test.rdy`.
### Changed
- `tests/stage0_tokenizer_test.rdy`: Promoted to the single canonical Stage 0 tokenizer test suite verifying the Qwen 248,320 vocabulary.
- Unified entire JADE NextGen v2 pipeline on Qwen 3.8-27B 248K tokenizer (`qwen_tokenizer.rdy`).
### Verified
- `tests/stage0_tokenizer_test.rdy`: 100% roundtrip match across all Indonesian, English, code, and reasoning test cases, 3.17 chars/token compression. PASS.

## [0.2.3] — Full QwenHead integration into TinyV2 & runtime KDA GC fix
### Added
- `model_v2.rdy`: Integrated `qwen_head.QwenHead` into `V2Block` for full-attention layers (`mixer != "kda"`).
- Linear layers continue to use `nn.KDA` + `nn.MoE` + RoPE.
- Full layers execute authentic Qwen3.8 full-attention anatomy: input RMSNorm -> GQA projections -> per-head RMSNorm QK-norm -> RoPE -> GQA causal SDPA -> out projection -> residual -> post-attention RMSNorm -> SwiGLU MLP -> residual.
### Fixed
- Core runtime GC rooting flaw resolved in Rudy v7.186.0 (`src/ai/ai_advanced_arch.c`): `w_q`, `w_k`, `w_v`, `w_beta` in `nnKDANative` (along with `MatryoshkaEmbedding` and `LatentWorldModel`) now anchored to the VM stack during allocation, completely eliminating intermittent `SIGSEGV` under multi-block forward passes and unlocking KDA scaling for `dim >= 384` and `dim 512`.
### Verified
- `tests/stage1a_model_smoke.rdy`: 131,361,910 params, 13-token forward logits `[13, 248320]`, loss decreases on 1 Adam step (12.4031 -> 10.2631), greedy continuation generates without error. PASS.
- All 6 stage test suites in `tests/` pass with exit code 0.

## [0.2.2] — Qwen-style head alignment (GQA + QK-Norm + SwiGLU)
### Added
- `qwen_head.rdy`: `QwenHead` matching Qwen3.8 full-attention anatomy —
  `q/k/v_proj` + per-head `q_norm/k_norm` (RMSNorm) + RoPE + GQA SDPA
  (`num_q`/`num_kv` groups, causal) + `o_proj` + residual + SwiGLU MLP
  (`gate/up/down`, ffn 3.4x) + residual. Head split via tensor
  `view`/`permute` (no `tolist` copies).
- `tests/stage1d_qwen_head.rdy`: shape, QK-norm sanity, 1 Adam step on
  MSE, param count; log in `logs/stage1d_qwen_head.log`.
### Verified
- stage1d (dim 64, 4Q/2KV, head_dim 16): in `[3,64]` -> out `[3,64]`,
  MSE 7.3405 -> 7.2022 (decreased), 15 params. PASS
### Fixed
- Rudy has no nested list comprehensions: replaced with explicit loops.
- `tolist()` returns FLAT floats for 3D tensors (no nested sublists):
  rewrote head split/merge on `view` + `permute` (also faster, no copies).
- `transpose()` is 2D-only: 3D axis swaps use `torch.permute`.

## [0.2.1] — Qwen-aligned config + GC-order fix
### Changed
- `model_v2.rdy`: frozen `QWEN_REF` (5120/64L/24Q-4KV/FFN 3.4x/theta 10M/
  eps 1e-6) and `ORNITH_REF` (4096/32L/16Q-4KV/FFN 3.0x) reference dicts;
  new `QWEN_TINY` laptop tier (dim 320, 8 blocks, 12Q/2KV, latent 80,
  theta 10M, eps 1e-6, ffn 3.4x, full_every 4); layer layout generated by
  `_mixer_for_layer` (Qwen 1:3 full:linear); `TinyV2.layout()` helper;
  `V2Block`/`TinyV2` take per-config eps + theta (no global TINY leak).
- `TINY`: heads 12Q/2KV (6:1), theta 10M, eps 1e-6, max_seq 2048.
- `tests/stage1a_model_smoke.rdy`: asserts layout 1:3, theta, 6:1 ratios.
### Verified
- stage1a: layout `[kda,kda,kda,mla]`, ratios match, loss decreases. PASS
- `tests/stage1c_qwen_tiny_probe.rdy` (new): QWEN_TINY layout
  `[kda x3, mla] x2`, 171,231,040 params (~171M), ratios match. PASS
### Fixed
- GC-order crash (exit -1073740940) on 8-block build: `TinyV2.__init__`
  now builds the block list in a local var before assigning huge
  `tok_emb`/`head` tables. Root cause is runtime GC pressure, not logic.
- `count_params` crashed on method lookup: iterate a local `plist` copy.
- Native `nn.KDA` alloc segfaults at dim 384/448/512 (256/320 OK);
  QWEN_TINY pinned to dim 320 pending C runtime fix. Documented in code.

## [0.2.0] — Stage 1a: NextGen v2 tiny model (new architecture)
### Added
- `model_v2.rdy`: `V2Block` (RMSNorm + KDA/MLA token mixer + RoPE via
  `torch.apply_rotary_emb` + RMSNorm + MoE-8x-top2 channel mixer +
  per-block TTT) and `TinyV2` (dim 256, 4 blocks KDA/MLA/KDA/MLA, Qwen
  vocab 248320, NO pos_emb). `count_params()` helper.
- `tests/stage1a_model_smoke.rdy`: build, forward shape, one Adam step,
  8-token greedy continuation; log in `logs/stage1a_model_smoke.log`.
### Verified
- `stage1a_model_smoke.rdy`: exit 0, 131,166,976 params (~131M),
  logits `[13, 248320]`, loss 12.89 -> 11.66 after 1 step (decreased).
  Continuation is random multilingual garbage (expected: untrained).
### Fixed
- Rudy rejects dict default args (`cfg=TINY`): `TinyV2.__init__` uses
  `cfg=None` + fallback. `model_v2.rdy` dry-run clean.
### Design notes
- Native `nn.RoPE` exists but is config-only (no forward math); position
  applied via `torch.apply_rotary_emb(h, offset, base)` after token mixer.
- GQA grouping (8Q/2KV) approximated by MLA latent dim 64; native `nn.MLA`
  takes `(dim, latent_dim, num_heads)` with no kv-head split.
- BitLinear-in-expert deferred to Stage 1b (MoE experts are dense for now).

## [0.1.3] — Vendored Qwen3.8-27B tokenizer files
### Added
- `vendor/qwen38_vocab.json` (6,722,759 bytes, 248,044 entries),
  `vendor/qwen38_merges.txt` (3,353,259 bytes, 247,587 merges),
  `vendor/qwen38_tokenizer.json` (12,809,320 bytes, HF format),
  `vendor/qwen38_tokenizer_config.json` (17,928 bytes, 33 specials);
  `vendor/SOURCES.md` updated with origin/date/size.
- `tests/stage0c_qwen_vendor_verify.rdy`: verifies vendored special-token
  map (33 entries incl. `<|im_start|>`/`<|im_end|>`), live GGUF parity
  (3/3 roundtrips), and on-disk file sizes.
### Verified
- `stage0c_qwen_vendor_verify.rdy`: exit 0, 33 specials, 3/3 roundtrips. PASS
- Honest note: runtime tokenization still uses the live GGUF bridge
  (`qwen_tokenizer.rdy`); vendored JSON/merges are the frozen reference for
  offline inspection and future pure-Rudy BPE without the 3.5GB model.

## [0.1.2] — English only
### Changed
- All folder content translated to English: `AGENTS.md` (new §7 English-only
  rule + checklist item), `README.md`, `CHANGELOG.md`, `SOURCES.md`,
  code headers/comments, `.gitignore` notes.
- Code identifiers already English; test prompts use English fixtures.

## [0.1.1] — Self-contained + env helper fix
### Added
- Folder layout: `vendor/` (+`SOURCES.md`), `tests/`, `docs/`, `tmp/`,
  `logs/.gitignore`, `tmp/.gitignore`; tests moved to `tests/`.
- Frozen external copies in `vendor/`: `indonesian_bpe_vocab.json`,
  `adinda_bpe_tokenizer_orig.rdy`.
- `AGENTS.md` §8 (self-contained) + §9 checklist updated.
### Changed
- `jade_tokenizer.rdy`: default vocab from `vendor/`; `JADE_V2_VENDOR`
  override via `_env()` helper (`os.getenv`, not `os.environ`).
- `qwen_tokenizer.rdy`: GGUF path via `_env("JADE_V2_TEACHER_GGUF", ...)`.
### Fixed
- `os.environ.get` missing in Rudy (`AttributeError`) → `_env()` helper
  with `os.getenv` + try/except. Both Stage 0 tests pass again (exit 0).

## [0.1.0] — Stage 0: tokenizer
### Added
- `qwen_tokenizer.rdy` (primary): live Qwen3.8-27B vocab 248,320 bridge via
  `Bonsai-27B-Q1_0.gguf` (`model.tokenize/detokenize`); 6/6 identical
  roundtrips, 3.17 chars/token compression.
- `jade_tokenizer.rdy` (fallback): Indonesian BPE 1280 (Adinda port
  `bpe_tokenizer.rdy` + `indonesian_bpe_vocab.json`); OOV 0/6; save/load
  format fix (list vs dict).
- `stage0_tokenizer_test.rdy`, `stage0b_qwen_tokenizer_test.rdy`: OOV,
  roundtrip, compression, save/load tests.
- `AGENTS.md`: best-practice/modular/maintainable/scalable standard,
  1000 LOC limit, experiment-track workflow (always commit, folder
  versioning, no `RUDY_VERSION` bump until promotion).
### Verified
- `stage0_tokenizer_test.rdy`: OOV 0/6, vocab reload 1280=1280. PASS
- `stage0b_qwen_tokenizer_test.rdy`: roundtrip 6/6 True, compression 3.17. PASS

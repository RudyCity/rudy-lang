# JADE NextGen v2 — new architecture experiment (Adinda + Qwen powered)
# Stage 0: Qwen3.8-27B tokenizer 248,320 (live Bonsai GGUF) — DONE
#   qwen_tokenizer.rdy (unified Qwen3.8-27B 248,320 vocab bridge)
# Stage 1a: QwenTiny model (dim 384, head_dim 64, 6:1 GQA, 8 blocks, RoPE, MoE-8x, TTT) — DONE
#   model_v2.rdy | tests/stage1a_model_smoke.rdy (208.8M params, loss decreases)
# Stage 1d: QwenHead modular GQA + QK-Norm + SwiGLU — DONE
#   qwen_head.rdy | tests/stage1d_qwen_head.rdy
# Stage 1e: Full QwenHead integration into QwenTiny (1:3 full:linear) — DONE
#   model_v2.rdy | tests/stage1a_model_smoke.rdy (208.8M params, loss decreases)
# Stage 1f: Layer chunking & sequential streaming pipeline for full-spec Qwen 27B — DONE
#   layer_chunker.rdy | stream_block.rdy | model_stream_v2.rdy | tests/stage1f_layer_stream_test.rdy
# Stage 1g: End-to-end streaming autoregressive text generation with SIMD argmax — DONE
#   model_stream_v2.rdy | tests/stage1g_streaming_generation_test.rdy
# Stage 1h: BitLoRA residual quantization (BitNet b1.58 + Low-Rank Adapter from RINA) — DONE
#   bitlora_chunker.rdy | tests/stage1h_bitlora_stream_test.rdy
# Stage 1i: Batch BitLoRA layer chunk conversion & active streaming generation — DONE
#   convert_layer_to_bitlora.rdy | try_generate.rdy (layer 00: 11.9x, layer 03: 7.7x)
# Stage 1j: 4KB sector-aligned unified .rtrunk container & streaming reader — DONE
#   trunk_packer.rdy | tests/stage1j_trunk_stream_test.rdy (O(1) seek, zero-copy hop)
# Stage 1k: CUDA hardware acceleration & RTX 3070 Ti streaming — DONE
#   stream_block.rdy | model_stream_v2.rdy | tests/stage1k_cuda_stream_test.rdy
# Stage 1l: 16-layer BitLoRA batch pipeline & native CUDA ternary GEMM — DONE
#   batch_extract_layers.rdy | tests/stage1l_16layer_cuda_test.rdy (16 layers, 4 blocks, 3:1 ratio)
# Stage 1m: Dynamic asymmetric MoE routing (top-1 prefill vs top-2 decode) — DONE
#   model_v2.rdy | tests/stage1m_asym_moe_test.rdy (1.69x faster prefill)
# Stage 1n: CSA2 multi-mode attention & cross-layer KV cache reuse — DONE
#   csa2_attention.rdy | tests/stage1n_csa2_attention_test.rdy (66.7% memory reduction, 1024 B/token)
# Stage 1o: Engram static knowledge memory & Indonesian entity codebook — DONE
#   engram_memory.rdy | tests/stage1o_engram_memory_test.rdy (gated residual injection)
# Stage 1p: End-to-end Asymmetric Split-Path execution pipeline — DONE
#   asym_pipeline.rdy | try_generate.rdy --asym | tests/stage1p_split_path_generation_test.rdy
# Stage 1q: Real Qwen 27B Embedding/Head, 32-layer streaming trunk & packed 2-bit CUDA GEMM — DONE
#   qwen_embed.rdy | qwen_lm_head.rdy | tests/stage1m_32layer_2bit_test.rdy (32 layers, 8 blocks, 4x bandwidth reduction)
# Stage 1b: knowledge pretraining (wikipedia + culturax) — IN PROGRESS
# Stage 2: coding pretraining (adinda_coding_corpus + code_alpaca) — TODO
# Stage 3: SFT + distill (jade_teacher + bonsai Q&A) — TODO
#
# Data: data\data\ (jade_teacher 262, code 100K+, wikipedia parquet)
# Vocab: vendor/qwen38_* (frozen copies of models\Qwen3.8-27B\)
# Runtime: models\Bonsai-27B-Q1_0.gguf (same 248,320 vocab)
#
# QwenTiny: dim 384, 8 blocks [6 KDA+RoPE+MoE | 2 QwenHead-GQA-QKNorm-SwiGLU] +
# per-block TTT, Qwen vocab 248320, no pos_emb.
# QwenStreamPipeline: full 5120-dim, 64-layer sequential offloading in ~1-2 GB constant RAM.

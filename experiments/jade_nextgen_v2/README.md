# JADE NextGen v2 — Eksperimen arsitektur baru (Adinda + Qwen powered)
# Tahap 0: Tokenizer Qwen3.8-27B 248.320 (via Bonsai GGUF live) — SELESAI
#   qwen_tokenizer.rdy (utama) | jade_tokenizer.rdy (fallback offline JADE BPE 1280)
# Tahap 1: Pretraining pengetahuan (wikipedia + culturax) — TODO
# Tahap 2: Pretraining coding (adinda_coding_corpus + code_alpaca) — TODO
# Tahap 3: SFT + distill (jade_teacher + bonsai Q&A) — TODO
#
# Sumber data: data\data\ (jade_teacher 262, code 100K+, wikipedia parquet,
#   adinda_tokenizer, industry_benchmarks MMLU/GSM8K/HumanEval, eval_100)
# Sumber vocab: models\Qwen3.8-27B\ (vocab.json 248.044 + merges 247.587 + 33 special)
#   Runtime: models\Bonsai-27B-Q1_0.gguf (vocab identik 248.320)
#
# Desain v2 (tier tiny): dim 256, 4 blok [KDA+RoPE | MLA-GQA+RoPE] +
#   [MoE-8x-top2-BitLinear] + TTT-per-blok, vocab Qwen 248320, tanpa pos_emb.

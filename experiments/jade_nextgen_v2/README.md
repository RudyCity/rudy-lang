# JADE NextGen v2 — new architecture experiment (Adinda + Qwen powered)
# Stage 0: Qwen3.8-27B tokenizer 248,320 (via live Bonsai GGUF) — DONE
#   qwen_tokenizer.rdy (primary) | jade_tokenizer.rdy (offline JADE BPE 1280 fallback)
# Stage 1: knowledge pretraining (wikipedia + culturax) — TODO
# Stage 2: coding pretraining (adinda_coding_corpus + code_alpaca) — TODO
# Stage 3: SFT + distill (jade_teacher + bonsai Q&A) — TODO
#
# Data: data\data\ (jade_teacher 262, code 100K+, wikipedia parquet,
#   adinda_tokenizer, industry_benchmarks MMLU/GSM8K/HumanEval, eval_100)
# Vocab: models\Qwen3.8-27B\ (vocab.json 248,044 + merges 247,587 + 33 specials)
#   Runtime: models\Bonsai-27B-Q1_0.gguf (identical 248,320 vocab)
#
# v2 design (tier tiny): dim 256, 4 blocks [KDA+RoPE | MLA-GQA+RoPE] +
#   [MoE-8x-top2-BitLinear] + per-block TTT, Qwen vocab 248320, no pos_emb.

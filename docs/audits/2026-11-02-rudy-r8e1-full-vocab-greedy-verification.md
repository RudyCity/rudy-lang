# Rudy Lang R8-E1 — Full-Vocabulary Greedy Top-1 GGUF Verification

Date: 2026-11-02 (Asia/Jakarta). Project: G:\project\rudy-lang, master.

## Result

**R8-E1 full-vocabulary deterministic greedy scoring PASS, stage scoped.**
**NO-GO for full text generation** until real prompt prefill, token-by-token multi-step model state, end-to-end output token ID parity against official model and performance certification.

First-party implementation: include/rudy/ai/native/lfm3_sampling.h and src/ai/native/lfm3_sampling.c. It walks **all 128,000** real Q6_K tied LM-head GGUF rows using the existing checked Rudy native row-dot API. It checks the 2048-F32 normalized hidden-state input, enforces the validated model descriptor, rejects invalid outputs and non-finite logits, and commits the greedy argmax output only after every candidate is processed. Exact logit ties select the smallest token ID.

## Independent numerical oracle

The GGUF NumPy 24-layer reference was rerun with a newly added final_normed_f32_le_hex field under docs/audits/2026-11-02-rudy-r8d3-full24-token0-independent-oracle.json; source is tools/ai/lfm3_full24_token0_reference.py, which reconstructs 24 layers from GGUF without Rudy native code. Rerun exit 0 in build/lfm3_r8e1_full_reference.exit.

tools/ai/lfm3_full_vocab_top1_oracle.py independently scans the real GGUF tied embedding weights with gguf.quants.dequantize, **256 rows at a time**, and computes all 128,000 scores against that independently computed normalized vector. It avoids whole-vocabulary materialization and did not call Rudy native.

Results:
- Independent GGUF+NumPy oracle: best token ID **0**, score **14.623275756835938** F32. Next strongest candidates: token8 13.8655233, token7 12.1515770, token207 11.3687000, token6 11.2074480.
- Native C testNativeLFM3SamplingSuite: best token ID **0**, score **14.623276** (rounded); 128000/128000 scanned; exact top-ID and numeric tolerance parity.
- Input to both models is test token ID 0, **not a natural language prompt**; it is not evidence of next-token generation matching LiquidAI chat models.
- tools/ai/lfm3_full_vocab_emit_c.py emits the independent final-normalized vector as exact F32 bit patterns in tests/fixtures/lfm3_full24_top1_reference.inc; test includes fail-closed NULL and NaN checks.
- MSVC Release build and testNativeLFM3SamplingSuite completed, Exit Code **0**. Native suite **1/1 PASS** in 1.289 seconds for warm-run, including model load and scoring. Command cmd_1793579514401_aolni.

## Remaining gates

- R8-E2 needs authentic user prompt tokenizer/prefill, cached autoregressive 1/8/32-token generation, EOS stop handling and decoded output, verified token IDs vs independently computed reference.
- All 24-layer model forward is currently certified for **one input token** (R8-D3). A 2+ token final-logit end-to-end independent reference and cache rollback at late-layer failures remain outstanding.
- Full-Vocabulary scoring is scalar CPU; warm-run time must not be extrapolated to stable tok/s, p95 latency or Instabox deployment feasibility. No llama.cpp dependency was introduced.
- Full BitNet inference and 229-suite regression remain unrun for this scoped addition. No model capability escalation or production release.
- Original model file read only, no worktree created, no unrelated Python 3.15.2 code modified, no git push.

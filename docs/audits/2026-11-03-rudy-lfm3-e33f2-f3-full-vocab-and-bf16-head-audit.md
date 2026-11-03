# Rudy Lang — E33-F2 full-vocabulary & E33-F3 tied-head ablation audit

**Date:** 2026-11-03 (Asia/Jakarta)  
**Workspace:** `G:\project\rudy-lang`  
**Verdict:** **E33-F2 diagnostic complete (scoped), E33-F3 experimental precision candidate rejected, E33-F original FAIL, production NO-GO**.

## Reproducibility and source of truth

The following first-party native Rudy components were created as **standalone research runners**, outside production source paths:

- `tools/ai/e33f_full_vocab_runner/main.c` + `CMakeLists.txt` — native GGUF same-prefix forward with 128,000 F32 logits per case.
- `tools/ai/lfm3_e33f2_native_export.py` — selects the official token IDs, pins GGUF SHA, verifies runner exit and exact byte counts, preserves native binary identity.
- `tools/ai/lfm3_e33f2_bf16_export.py` — offline LiquidAI BF16 oracle (PyTorch/Transformers only for independent comparison); exports original BF16 output logits plus auxiliary FP32 head matmul **using the BF16 model weights and activations**. This auxiliary result is **not original FP32-pretrained oracle**.
- `tools/ai/lfm3_e33f2_compare.py` — verified full-vocabulary KL/TV/max-absolute error and exact tie-sensitive top-1 diagnostics.
- `tools/ai/e33f3_head_precision/main.c` — native C experimental one-factor tied LM-head replacement; native hidden states frozen, BF16 original tied head extracted from pinned checkpoint, FP32 accumulation.
- `tools/ai/lfm3_e33f3_head_ablation.py` — paired evaluation without writing to or changing production inference paths.

Pinned model SHA-256: BF16 `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`; GGUF Q6_K `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`; GGUF Q8_0 `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6`.

Raw ~128,000-vocabulary vectors and original BF16 head (~500 MiB) are held **only in `build/`**, not copied into Git. Original model weights remain unchanged. Sources, binary hashes and each raw vector's SHA are in per-run manifests.

## E33-F2: full-vocabulary results, 6 selected cases

The exact same oracle token ID sequence is fed to Q6 and Q8 native Rudy. We exported full first-step logits for four known sensitivity cases (`id_refund`, `id_cancel`, `en_shipping`, `en_payment`) plus controls (`id_stock`, `en_stock`).

| Metric (mean over 6) | Q6_K | Q8_0 |
|---|---:|---:|
| Top-1 agreement with *reported Torch topk* BF16 | **3/6** | **3/6** |
| KL(BF16‖native), nats | **0.067078** | **0.007379** |
| Total variation distance | **0.108677** | **0.044906** |
| Max absolute logit error (mean of case maximums) | **1.493968** | **0.479140** |

Q8 improves **whole-vocabulary distribution similarity** substantially on the selected cases. It **does not improve top-1 accuracy** on these cases or the original 12-case E33-F gate.

**Important BF16 tie resolution:** In `en_payment`, original BF16 output has exactly equal maximum logits for IDs `49` and `1798` at stored BF16 precision. Original PyTorch `topk` reports `1798` first while NumPy `argmax` returns `49` (the first index). The full-vocab comparator was changed to **retain original PyTorch topk as the official comparison rule**, explicitly list exact maximum ties, and report a separate *tie-aware sensitivity* without erasing or rescoring the E33-F mismatch. The BF16-weight FP32-head auxiliary output has a positive preference for `49`, showing output-head rounding/tie behavior is a real consideration, not evidence of a runtime kernel bug.

Evidence: `docs/audits/2026-11-03-rudy-lfm3-e33f2-full-vocab-comparison.json`; raw vector SHA manifests under `build/e33f_full_vocab_evidence/`. **This is a six-case diagnostic**; 12-case E33-F gate remains **Q6 9/12 FAIL, Q8 9/12 FAIL (min 10/12)**.

## E33-F3: original BF16 tied-head replacement ablation

The native Rudy Q6 or Q8 prefill and normalized final hidden state is **frozen**. Only the quantized output-head weights are replaced with the original BF16 tied head in a separately built C ablation path. Output shape is 128k; extra original head weight bytes are **524,288,000 (500 MiB)** excluding runtime costs.

| Metric | Q6 baseline | Q6 BF16-head | Q8 baseline | Q8 BF16-head |
|---|---:|---:|---:|---:|
| Top-1 agreement with official BF16 | 3/6 | **3/6** | 3/6 | **3/6** |
| Mean KL(BF16‖candidate), nats | 0.067078 | **0.068652** | 0.007379 | **0.007385** |
| Mean TV distance | 0.108677 | **0.109832** | 0.044906 | **0.044969** |

**Decision: REJECT this candidate for default and release promotion.** Added BF16 head neither repairs a single top-1 mismatch nor improves aggregate KL/TV in this development-selected cohort. The research C timings are separate postprocessing measurements, **not** production TTFT or target host throughput; memory/performance acceptance is not satisfied.

Evidence: `docs/audits/2026-11-03-rudy-lfm3-e33f3-bf16-tied-head-precision-ablation.json` and `build/e33f3_head_evidence/`.

## E35 corpus expansion checkpoint

`tools/ai/lfm3_e35_500_synthetic_corpus.py` generated:

- **500** deterministic synthetic prompts: **250 Indonesian / 250 English**.
- 10 categories × 50 cases each.
- **400 development / 100 holdout**; template family intersection **0**; exact overlap with existing E35 pilot and corrected v2 holdout **0**.
- **Human gold = false** on all 500 cases.
- Exact dataset SHA-256: `c95bce0d5dc78393792470a0d27e8273c050edb467b5b3a86cb7365492ab6927`.

The new v3 corpus is synthetically templated and is **not** a claim of independent naturalistic quality. The earlier 100 Q6 case pilot and corrected 20-case v2 holdout remain separately scored. Any later score on v3 must be labeled as new scope; the original E33-F failure cannot be edited away.

Datasets and metadata: `docs/audits/e35_quality_500/e35-v3-500-synthetic.jsonl` and `manifest.json`.

## Release and quality boundary

**Production NO-GO.** Original Q6/Q8 12-case top-1 threshold unchanged. E33-F2 did not check every long teacher-forced token (only first step); E33-F3 used six development-selected cases; E35 v3 still needs blind independent human adjudication and full corpus native scoring. E32 deadline/admission, E34 real 4 vCPU/8 GiB host measurements, E36/E37 multitenant KV isolation, and E38 clean-source same-binary release regressions are not closed by this audit.

No production sampler, original model weights, or other workspaces were modified.

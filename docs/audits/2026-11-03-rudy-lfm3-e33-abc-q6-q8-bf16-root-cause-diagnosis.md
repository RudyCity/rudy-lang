# Rudy Lang R8-E33 A–C — Q6/Q8 vs Official BF16 Root-Cause Diagnosis

**Date:** 2026-11-03  
**Workspace:** `<REPO>`  
**Status:** **E33-A/B/C SCOPED PASS / E33 overall NO-GO**

## Scope

This audit diagnoses the two real first-token divergences carried forward from R8-E30:

- `id_refund`: official BF16 `79635`, native Q6 `962`.
- `en_shipping`: official BF16 `20315`, native Q6/Q8 `92022`.

All application inference remains first-party Rudy native GGUF. PyTorch/BF16 is an offline oracle only.

## E33-A — provenance and identical-prefix gate

Pinned identities:

- Q6_K GGUF SHA-256: `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`
- Q8_0 GGUF SHA-256: `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6`
- official BF16 checkpoint SHA-256: `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`
- official 12-case BF16 oracle SHA-256: `bb6070a9dcf6fc0c25ab48c79969332f2941889f36b0809bb583b2ac2f0b9adf`

The fresh current-source diagnostic binary was SHA-256:

`35738b7c3c0f033f6ff5f68c2139c94259d396ffa3b348e9969aacadbeb45a36`

For both divergence cases, Q6 and Q8 native prompt token IDs were required to match the official BF16 prompt IDs byte-for-byte before any logit comparison was accepted. They matched.

**E33-A scoped verdict: PASS.**

## E33-B — top-k, margins and layer diagnostics

Evidence:

`docs/audits/2026-11-03-rudy-lfm3-e33-two-divergence-current-source-diagnostic.json`

### id_refund

Official BF16 top-5:

1. 79635 — 14.875
2. 9427 — 14.500
3. 962 — 14.375
4. 21865 — 13.750
5. 25 — 12.6875

Q6 top-5 contains the **same five token IDs**, but ranking is perturbed:

1. 962 — 14.6050634
2. 79635 — 14.5892849
3. 9427 — 14.4004622
4. 21865 — 14.1636448
5. 25 — 12.4759598

Q6 top1 margin is only **0.0157785**, so the BF16/Q6 first-token difference is a near-tie rank flip, not a missing semantic candidate.

Q8 restores the official BF16 first-token and exact top-5 ordering:

1. 79635 — 14.8352709
2. 9427 — 14.5155420
3. 962 — 14.5075788
4. 21865 — 13.6947193
5. 25 — 12.8829784

Q8 top1 margin is **0.3197289**, close to the BF16 margin **0.375**.

**Interpretation:** strongly precision-sensitive quantization rank flip. Q8 resolves this case.

### en_shipping

Official BF16 top-5:

1. 20315 — 15.8125
2. 2882 — 15.7500
3. 92022 — 15.5000
4. 3582 — 15.1875
5. 49 — 15.0000

The official BF16 top1/top2 margin is only **0.0625**.

Q6:

1. 92022 — 16.4759407
2. 2596 — 15.7407675
3. 20315 — 15.1053638
4. 3582 — 14.9822874
5. 49 — 14.7648220

Q8 improves the distribution substantially but still does not restore BF16 top1:

1. 92022 — 15.8470268
2. 2882 — 15.8137226
3. 20315 — 15.6441526
4. 49 — 15.2134380
5. 2596 — 15.1517582

Q8 top1/top2 margin is only **0.0333042**. The BF16 top1 remains in native Q8 top-3, only about **0.2028742** below native top1.

Q6↔Q8 layer L2 drift peaks around middle/late layers rather than showing an abrupt single-layer failure:
- `id_refund` max relative Q6/Q8 L2 delta: **1.681%**, layer 13.
- `en_shipping` max relative Q6/Q8 L2 delta: **2.496%**, layer 14.

**E33-B scoped verdict: PASS as diagnosis.** The remaining divergence is measurable and borderline; no hard-coded token correction is permitted.

## E33-C — independent GGUF NumPy vs Rudy native

Evidence:

`docs/audits/2026-11-03-rudy-lfm3-e33-independent-q6-q8-numpy-native-parity.json`

The R8-E11 independent NumPy GGUF oracle was extended backward-compatibly to accept arbitrary prompt IDs and candidate probe IDs. It does not call Rudy C kernels.

For all four combinations:

- `id_refund × Q6_K`
- `id_refund × Q8_0`
- `en_shipping × Q6_K`
- `en_shipping × Q8_0`

the independent NumPy oracle and Rudy native matched all **24 × 2048 last-prompt-token layer components** within the predeclared R8-E11 tolerance:

`abs(native - numpy) <= 2e-4 * (1 + abs(numpy))`

Results:

| Case | Quant | All 24 layers | Min cosine | Max RMSE | Max abs component error | Max probed-logit error |
|---|---|---|---:|---:|---:|---:|
| id_refund | Q6_K | PASS | 0.9999999999997975 | 1.397e-7 | 5.811e-7 | 2.910e-6 |
| id_refund | Q8_0 | PASS | 0.9999999999988572 | 3.818e-7 | 1.386e-6 | 8.601e-6 |
| en_shipping | Q6_K | PASS | 0.9999999999993597 | 2.816e-7 | 1.252e-6 | 6.669e-6 |
| en_shipping | Q8_0 | PASS | 0.9999999999972546 | 5.894e-7 | 2.056e-6 | 1.145e-5 |

This is strong scoped evidence that Rudy is executing the **quantized GGUF math correctly** on both divergence prompts. The observed BF16-vs-Q6/Q8 rank differences are therefore explained by quantized-model numerical differences on this scope, not by a detected Rudy native forward-kernel error.

No production logic was added to bias logits toward the BF16 oracle.

**E33-C scoped verdict: PASS.**

## Regression after diagnostic tooling

The research-only trace fixture was extended to support:

- `id_refund`
- `en_shipping`
- top-5 diagnostic logits
- arbitrary diagnostic probe token IDs
- existing 24-layer vector export

Shipping inference code was not modified for these diagnostics.

Current-source native LFM3 tail suites 224–232 were rerun after the fixture/tool changes:

**9/9 PASS**

Evidence:

`docs/audits/2026-11-03-rudy-lfm3-e33-current-source-tail9-after-diagnostics.json`

Python diagnostic tools compile successfully and scoped `git diff --check` passes.

## Remaining E33 work

E33 overall remains **NO-GO** because A–C are only the numeric/root-cause portion.

Still required:

1. **E33-D:** 32/128/256-step evaluation with same-prefix teacher forcing after divergence.
2. **E33-E:** full-answer quality evaluation over independent ID/EN corpus, including relevance, factuality, instructions, safety/refusal, EOS, Unicode, and multi-turn.
3. **E33-F:** predeclared distribution/tolerance gates over a holdout corpus: top1/top5 agreement, KL/distribution metrics, max abs/relative logit error, FP32/FP16 tolerances.
4. Official BF16 per-layer vectors for these two customer prompts should be rerun when >=4.5 GiB GPU VRAM is safely available. At this checkpoint only ~1.7 GiB was free, so no unrelated GPU process was terminated.

**Final A–C disposition:** no Rudy kernel defect detected on the two known divergences; quantization sensitivity is the supported root cause.

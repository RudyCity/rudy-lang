# Rudy Lang R8-E33 D — Long Teacher-Forced Q6/Q8 vs Official BF16

**Date:** 2026-11-03  
**Workspace:** `<REPO>`  
**Status:** **E33-D PASS on two known divergence cases / E33 overall NO-GO**

## Scope

This audit extends the R8-E33 A–C root-cause work to long same-prefix teacher-forced evaluation. It does not compare free-running autoregressive logits after contexts diverge.

Pinned model identities:

- official BF16 SHA-256: `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`
- Q6_K SHA-256: `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`
- Q8_0 SHA-256: `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6`
- immutable Rudy test snapshot SHA-256: `9de4a539a29596964ac91062439a787f548467f58e78d507cd346d024e75a018`

The BF16 sequence is generated first. Native Rudy then replays exactly the same teacher IDs step-by-step.

## 256-step results

| Case | Quant | Top1 matches | Match rate | Mismatch count |
|---|---|---:|---:|---:|
| id_refund | Q6_K | 245 / 256 | 95.703% | 11 |
| id_refund | Q8_0 | 251 / 256 | 98.047% | 5 |
| en_shipping | Q6_K | 251 / 256 | 98.047% | 5 |
| en_shipping | Q8_0 | 252 / 256 | 98.438% | 4 |

Q8 gain over Q6:

- `id_refund`: **+2.344 percentage points**
- `en_shipping`: **+0.391 percentage points**

Q6 mismatch positions:

- `id_refund`: `[0, 27, 29, 36, 45, 50, 112, 115, 132, 182, 210]`
- `en_shipping`: `[0, 38, 88, 168, 232]`

Q8 mismatch positions:

- `id_refund`: `[7, 39, 50, 115, 173]`
- `en_shipping`: `[0, 53, 95, 109]`

The teacher sequence matched the official BF16 sequence exactly in every run.

Primary summary:

`docs/audits/2026-11-03-rudy-lfm3-e33-q6-q8-teacher-forced-256-summary.json`

## en_shipping Q6 progression

The same-prefix Q6 result improves as the trace grows because the isolated mismatches are sparse rather than continuously compounding:

- 32 steps: 31/32 = **96.875%**
- 128 steps: 125/128 = **97.656%**
- 256 steps: 251/256 = **98.047%**

This supports the diagnosis that the first-token disagreement is a local rank flip under quantization, not evidence of broad native-forward corruption.

## Official BF16 layer traces

With sufficient local GPU VRAM available, fresh official BF16 last-prompt-token layer traces were captured for both known divergence prompts.

Compared to BF16 layer L2 norms:

### id_refund

- Q6 max relative layer drift: **1.905%** at layer 13
- Q8 max relative layer drift: **0.473%** at layer 23
- Q6 mean relative layer drift: **0.690%**
- Q8 mean relative layer drift: **0.231%**
- Q8 is closer to BF16 on **22/24 layers**

### en_shipping

- Q6 max relative layer drift: **2.812%** at layer 14
- Q8 max relative layer drift: **0.645%** at layer 10
- Q6 mean relative layer drift: **0.915%**
- Q8 mean relative layer drift: **0.236%**
- Q8 is closer to BF16 on **20/24 layers**

Evidence:

- `docs/audits/2026-11-03-rudy-lfm3-e33-bf16-id-refund-layertrace.json`
- `docs/audits/2026-11-03-rudy-lfm3-e33-bf16-en-shipping-layertrace.json`
- `docs/audits/2026-11-03-rudy-lfm3-e33-bf16-q6-q8-layer-drift.json`

## Interpretation

The evidence now supports all of the following simultaneously:

1. The Rudy native quantized forward path matches an independent GGUF NumPy oracle to tight tolerance on both divergence cases.
2. BF16-vs-native differences are smooth quantization drift rather than an abrupt single-layer runtime failure.
3. Q8 substantially reduces BF16 layer drift.
4. Q8 improves long same-prefix top1 agreement, especially on `id_refund`.
5. Q8 still does **not** guarantee BF16-identical argmax at every near-tied step, particularly `en_shipping`.

Therefore no token-specific correction, logit bias, or hard-coded BF16 routing is justified.

## Remaining E33 gates

E33 A–D are now substantially closed for the two known divergence prompts. E33 overall remains **NO-GO** until:

- E33-E evaluates full-answer quality on an independent balanced ID/EN corpus;
- E33-F predeclares and applies distribution/tolerance gates on holdout data, including top1/top5 agreement and distribution error metrics;
- E35 supplies the broader quality corpus needed to avoid overfitting decisions to these two borderline cases.


# Rudy Lang R8-E33-D — Long Same-Prefix Teacher-Forced Quality Diagnosis

**Date:** 2026-11-03  
**Workspace:** `<REPO>`  
**Status:** **E33-D PASS / E33 overall NO-GO**

## Purpose

Close the long-horizon same-prefix diagnosis gap for the two known BF16-vs-native divergence prompts without comparing logits after autoregressive contexts have already diverged.

Offline reference: official LiquidAI/LFM3-1.7B BF16 checkpoint.  
Application inference: first-party Rudy native GGUF Q6_K only.

## Method

For each case, the official BF16 model generates a deterministic teacher sequence. Rudy then replays the exact same teacher IDs and evaluates its own top-1 (and for the 32-step diagnostic, top-5) at every identical prefix.

This avoids invalid post-divergence autoregressive comparisons.

Pinned Q6_K SHA-256:

`54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`

Pinned official BF16 checkpoint SHA-256:

`135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`

## Results

| Case | Steps | Top-1 matches | Agreement | Mismatch steps |
|---|---:|---:|---:|---|
| id_refund | 32 | 29/32 | 90.625% | 3 total |
| id_refund | 128 | 120/128 | 93.750% | 0, 27, 29, 36, 45, 50, 112, 115 |
| id_refund | 256 | 245/256 | 95.703% | 0, 27, 29, 36, 45, 50, 112, 115, 132, 182, 210 |
| en_shipping | 32 | 31/32 | 96.875% | 0 |
| en_shipping | 128 | 125/128 | 97.656% | 0, 38, 88 |
| en_shipping | 256 | 251/256 | 98.047% | 0, 38, 88, 168, 232 |

The known first-token divergence remains visible at step 0 in both cases, but when the contexts are forced back to the exact official BF16 prefix, Q6 agreement is high and improves over longer horizons. This supports the E33-A/B/C conclusion that the observed first-token differences are quantization-sensitive rank flips rather than a persistent native Rudy forward-kernel defect.

### 32-step top-5 detail

For `id_refund`, the 32-step full top-5 diagnostic produced:

- top-1 agreement: **29/32**
- exact top-5 ordering: **11/32**
- mean top-5 overlap: **4.656/5**

The top-5 set therefore remains highly similar even when ordering changes.

## Diagnostic runtime improvements implemented

E33-D exposed two test-fixture limitations:

1. teacher arrays supported 256 IDs but the research session context was only 64 tokens;
2. diagnostic top-5 scanned all 128k vocabulary rows serially.

Remediation:

- research-only official-trace fixture context increased to 512 tokens; production runtime defaults are unchanged;
- added deterministic `rudy_lfm3_top5_workers(...)` for full-vocabulary top-5;
- worker shards publish only after all succeed;
- exact score ties prefer lower token ID;
- invalid worker input is failure-atomic;
- teacher trace can disable full top-5 with `RUDY_LFM3_OFFICIAL_TRACE_TEACHER_TOP5=0` for long E33-D top-1 runs.

Regression validation:

- serial vs 2/4/8 worker top-5: **exact IDs and scores**
- invalid worker count: caller outputs unchanged
- `testNativeLFM3SamplingSuite`: **PASS**
- native LFM3 suites 224–232 after changes: **9/9 PASS**

Evidence:

- `docs/audits/2026-11-03-rudy-lfm3-e33d-tail9-after-top5.json`
- `docs/audits/2026-11-03-rudy-lfm3-e33-teacher-id-refund-q6-vs-bf16-32.json`
- `docs/audits/2026-11-03-rudy-lfm3-e33-teacher-id-refund-q6-vs-bf16-128-top1.json`
- `docs/audits/2026-11-03-rudy-lfm3-e33-teacher-id-refund-q6-vs-bf16-256-top1.json`
- `docs/audits/2026-11-03-rudy-lfm3-e33-teacher-en-shipping-q6-vs-bf16-32-top1.json`
- `docs/audits/2026-11-03-rudy-lfm3-e33-teacher-en-shipping-q6-vs-bf16-128-top1.json`
- `docs/audits/2026-11-03-rudy-lfm3-e33-teacher-en-shipping-q6-vs-bf16-256-top1.json`

## Verdict

**E33-D PASS.**

Long same-prefix evidence does not support a systemic Rudy native forward defect in the two known divergence cases. It supports quantization-sensitive local rank perturbations.

E33 overall remains **NO-GO** pending:

- E33-E: independent ID/EN full-answer quality corpus;
- E33-F: predeclared distribution/tolerance gates over a broader holdout corpus.

No token-specific correction, logit bias, or production hardcoding was added.

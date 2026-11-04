# Rudy Lang R8-E33-F — 12-Case Distribution Gate

**Date:** 2026-11-03
**Workspace:** `G:\project\rudy-lang`
**Status:** **E33-F FAIL / production NO-GO**

## Gate declared before native results

The following thresholds were fixed before inspecting the current-source native outputs:

- prompt-token identity: **12/12 required**
- BF16/native top-1 match: **>=10/12 required**
- official BF16 top-1 must appear in native top-5: **12/12 required**
- mean BF16/native top-5 set overlap: **>=4.0/5**
- native execution failures: **0**

The threshold is not relaxed after seeing results.

## Q6_K result

Evidence: `docs/audits/2026-11-03-rudy-lfm3-e33f-12case-distribution-gate.json`

- prompt exact: **12/12 PASS**
- top-1: **9/12 = 75% FAIL** against required >=10/12
- BF16 top-1 in native top-5: **12/12 PASS**
- mean top-5 overlap: **4.583/5 PASS**
- native failures: **0 PASS**

Q6 mismatches:

1. `id_refund`: BF16 79635 vs Q6 962. Native top-5 contains the exact same five IDs; native top1 margin is only ~0.01578.
2. `en_shipping`: BF16 20315 vs Q6 92022. BF16 top1 remains in native top-5.
3. `en_payment`: BF16 1798 vs Q6 49. Official BF16 top two are tied at the recorded BF16 precision (margin 0.0). Q6 top-5 contains the same five-item semantic candidate set, reordered; native top1 margin ~0.03133.

## Q8_0 result

Evidence: `docs/audits/2026-11-03-rudy-lfm3-e33f-12case-q8-distribution-gate.json`

- prompt exact: **12/12 PASS**
- top-1: **9/12 = 75% FAIL**
- BF16 top-1 in native top-5: **12/12 PASS**
- mean top-5 overlap: **4.75/5 PASS**
- native failures: **0 PASS**

Q8 mismatches:

1. `id_cancel`: BF16 56 vs Q8 79635; BF16 margin only 0.0625 and native margin ~0.08128.
2. `en_shipping`: BF16 20315 vs Q8 92022; native margin only ~0.03330.
3. `en_payment`: BF16 1798 vs Q8 49; BF16 recorded tie remains a rank reversal, Q8 margin ~0.32363.

Q8 fixes the Q6 `id_refund` rank flip exactly, but introduces `id_cancel`. Therefore a blanket Q6 -> Q8 precision switch does not satisfy the predeclared distribution gate.

## Interpretation

The strict top-1 gate fails for both Q6 and Q8. However:

- tokenizer/prompt identity is exact for all 12 prompts;
- official BF16 top-1 is retained inside native top-5 for all 12 prompts;
- top-5 set retention is high for both quantizations;
- there are no native runtime failures;
- E33-A/B/C independent NumPy evidence found no native forward-kernel discrepancy;
- E33-D same-prefix long teacher forcing reached 95.70% and 98.05% top-1 agreement at 256 steps on the two previously known divergence cases.

The evidence supports **local quantization-sensitive ranking perturbations**, especially around close/tied logits. It does not justify token-specific correction, logit bias, prompt-specific routing, or lowering the gate threshold.

## Decision

**E33-F FAIL remains binding.**

Q8 is not automatically promoted as a quality fix. E33-E full-answer evaluation is required next to determine whether these first-token distribution failures materially reduce task-level response quality.

Production remains **NO-GO** until the quality policy is resolved.

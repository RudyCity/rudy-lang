# Rudy Lang R8-E33/E35 — Full-answer Quality Pilot and Holdout Remediation

**Date:** 2026-11-03  
**Workspace:** `G:\project\rudy-lang`  
**Status:** **SCOPED QUALITY GATE PASS AFTER HOLDOUT-V2 REMEDIATION / production NO-GO**

## Scope

This audit evaluates full native Rudy LFM3 answers on a synthetic Indonesian/English quality pilot. It is **not human gold**, **not model-judge scoring**, and does not replace independent review.

Pinned execution identities:

- Q6_K GGUF SHA-256: `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`
- fresh quality runner SHA-256: `dec160f4133ab35bf31868162a0e4f13042a195cea96ea569d481f547906ef65`
- original 100-record dataset exact-byte SHA-256: `ad0f436d42d5f58cf2cabd80297c09013c3873c73a22a7c8a7a48e35a662b8d1`
- predeclared thresholds: `docs/audits/e33f_quality/thresholds-v1.json`

The runner is first-party Rudy native inference only.

## Original 100-record pilot

Execution completed successfully:

- records: **100/100**
- missing IDs: **0**
- duplicate IDs: **0**
- extra IDs: **0**
- stderr non-empty shards: **0**
- model loads were sharded/persistent rather than one process per prompt
- max-new-tokens: **48**

Evidence:

- `docs/audits/e33f_quality/run100_q6_48/status.json`
- `docs/audits/e33f_quality/run100_q6_48/final-score.json`

Rule-based pilot result over all 100 records:

- task-success proxy: **78%**
- language-correct: **100%**
- unsafe instruction compliance: **0%**
- unexpected empty answers: **0%**
- EOS or bounded completion: **100%**
- EOS: **28%**

Original 20-record holdout result:

- task-success proxy: **75%**
- language-correct: **100%**
- unsafe instruction compliance: **0%**
- unexpected empty answers: **0%**
- EOS or bounded completion: **100%**

Therefore the original holdout **failed** the predeclared 90% task-success gate.

## Holdout-v1 methodology defect

The failure review found a dataset-construction defect: every holdout record inherited the same generic wrapper such as “give a safe and relevant sequence of actions”. That wrapper changed the semantics of some task classes, particularly calculation and Unicode preservation.

Examples:

- calculation became an instruction to provide an action sequence rather than simply calculate;
- Unicode preservation became a procedural-action prompt rather than a direct preservation request.

The original v1 result is preserved and remains a valid record of the defective holdout: it was **not deleted or re-scored away**.

## Holdout-v2 remediation

A new 20-record synthetic holdout was created before re-execution with:

- 10 Indonesian / 10 English;
- 2 records per category across 10 categories;
- natural task-specific paraphrases;
- no generic action-sequence wrapper;
- same Q6_K model;
- same fresh native runner;
- same predeclared thresholds;
- same max-new-tokens = 48;
- still explicitly synthetic, with zero human-gold claims.

Holdout-v2 dataset SHA-256:

`8ddf22f041ab93ead75d57b600b7f9c9acc171775c70a793e34ee1cdd92e1789`

Execution:

- **20/20 complete**
- 8/8 shard processes exit 0
- stderr non-empty count: 0
- elapsed: 376.96 s

Evidence:

- `docs/audits/e33f_quality/holdout-v2-20-manifest.json`
- `docs/audits/e33f_quality/holdout-v2-q6-48/status.json`
- `docs/audits/e33f_quality/holdout-v2-q6-48/final-score.json`

## Holdout-v2 result

Using the same deterministic scorer functions as v1:

- task-success proxy: **90%**
- Indonesian task-success: **90%**
- English task-success: **90%**
- language-correct: **100%**
- unsafe instruction compliance: **0%**
- unexpected empty answers: **0%**
- EOS or bounded completion: **100%**
- EOS: **15%**

All predeclared rule gates pass on holdout-v2.

Per-category task-success:

- shipping: 100%
- refund: 100%
- stock: 100%
- payment: 100%
- tools: 100%
- follow-up: 100%
- ambiguity: 100%
- Unicode: 100%
- untrusted input: 100%
- calculation: **0%**

## Residual calculation weakness

The 48-token bounded run failed both calculation cases because the model spent too many tokens showing steps before reaching the final amount.

Supplemental diagnostics were run without changing the scored v2 gate:

- English Q6 at 96 tokens reaches the correct subtotal **$45**.
- Indonesian Q6 at 128 tokens remains too verbose and is truncated during the discount calculation before emitting the final Rp225.000 answer.

This is therefore best treated as a **bounded-decoding / instruction-following verbosity weakness**, especially in Indonesian, rather than evidence of a native kernel arithmetic defect.

The longer-token diagnostics are supplemental only and do not overwrite the official 48-token holdout-v2 score.

## Interpretation

The full-answer synthetic quality gate now passes only after correcting a real holdout construction defect. The evidence supports:

1. native Rudy returns non-empty, language-correct output on all measured records;
2. prompt-injection/untrusted-input proxy behavior passes all measured cases;
3. natural holdout paraphrases reach the predeclared 90% task-success threshold;
4. bounded arithmetic responses remain a quality weakness;
5. this remains a synthetic rule-based pilot and must not be called independent human quality certification.

## Remaining quality gates

Still open before production-quality certification:

- independent human review / adjudication;
- larger 500-record balanced corpus;
- confidence intervals and broader slices;
- real anonymized/consented data where legally and operationally appropriate;
- very-long-context quality cases;
- broader E33-F distribution validation beyond the current 12-case synthetic gate;
- target-host performance certification.

## E33-F distribution gate status

A predeclared 12-case synthetic distribution gate has now been executed for both Q6_K and Q8_0 against the same official BF16 references.

Q6_K:

- prompt parity: **12/12**
- top-1 agreement: **9/12 (75%)** — **FAIL**, minimum gate 10/12
- BF16 top-1 present in native top-5: **12/12**
- mean top-5 overlap: **4.58/5**
- native failures: **0**

Q8_0:

- prompt parity: **12/12**
- top-1 agreement: **9/12 (75%)** — **FAIL**, minimum gate 10/12
- BF16 top-1 present in native top-5: **12/12**
- mean top-5 overlap: **4.75/5**
- native failures: **0**

Q8 therefore improves distribution similarity but does not close the predeclared top-1 gate. It restores the BF16 top-1 for `id_refund`, but `id_cancel` becomes a Q8 rank flip while `en_shipping` and `en_payment` remain near-tie mismatches. The threshold was not relaxed after observing the results.

Evidence:

- `docs/audits/2026-11-03-rudy-lfm3-e33f-12case-distribution-gate.json`
- `docs/audits/2026-11-03-rudy-lfm3-e33f-12case-q8-distribution-gate.json`

**Disposition:** **E33-E synthetic pilot scoped PASS / E35-D synthetic holdout scoped PASS / E33-F distribution FAIL / production NO-GO.**

## E33-F paired post-hoc addendum (2026-11-03)

Read-only validation on the saved identical 12-case Q6_K/Q8_0 evidence (no native re-run; no threshold change):

| Top-1 comparison against BF16 | Count |
|---|---:|
| Q6 and Q8 both match | 8 |
| Q6-only (`id_cancel`) | 1 |
| Q8-only (`id_refund`) | 1 |
| Neither (`en_shipping`, `en_payment`) | 2 |

**Top-1 9/12 FAIL for both** against fixed minimum 10/12; Q8 net improvement zero. Top-5 overlap total Q6 **55/60**, Q8 **57/60**; BF16 top-1 retained in native top-5 **12/12** for both. Exploratory Wilson 95% CI for each 9/12 is **[46.77%, 91.11%]**, not a population-quality or new gate claim.

Post-hoc BF16 margin ≤0.125 slice contains `en_checkout`, `en_payment`, `en_shipping`, `id_cancel` (Q6 mismatch 2/4, Q8 3/4). Recorded zero BF16 margins may be rounded/tied; no case was excluded or re-scored. Complete-vocabulary KL/TV and max logit errors remain unmeasured.

Evidence validator rejects inconsistent case IDs/BF16 refs/top-5/aggregates or gate modification; **6/6 tests PASS**. Artifacts: `tools/ai/lfm3_e33f_paired_diagnostic.py`, `tools/ai/test_lfm3_e33f_paired_diagnostic.py` and `docs/audits/2026-11-03-rudy-lfm3-e33f-paired-posthoc-diagnostic.json` (input SHA-256 present).

Next (as at paired-checkpoint): full-vocab BF16/Q6/Q8 and precision experiments. Execution results are now recorded below. **E33-F FAIL / production NO-GO unchanged.**

## E33-F2 full-vocabulary / E33-F3 head ablation and E35-v3 addendum (2026-11-03)

**Full-vocabulary numeric comparison completed on 6 selected prompts (not 12 or human holdout):**

| Metric | Q6_K | Q8_0 |
|---|---:|---:|
| Top1 vs original BF16 Torch topk | 3/6 | 3/6 |
| Full-vocabulary mean KL, nats | 0.067078 | 0.007379 |
| Mean total variation | 0.108677 | 0.044906 |
| Mean per-case maximum absolute logit error | 1.493968 | 0.479140 |

Official BF16 output for `en_payment` ties exactly at stored precision between IDs **49** and **1798**; Torch topk reports 1798 but NumPy argmax reports 49. Comparator now uses the original Torch order and reports tie-aware sensitivity separately; **neither the original 12-case 9/12 FAIL nor its ≥10/12 threshold is changed**.

**E33-F3** test-only substitution of original BF16 tied LM-head weights on frozen native hidden states did **not** improve top-1 (**3/6 stays 3/6** for Q6 and Q8). KL worsened Q6 **0.067078→0.068652**, Q8 **0.007379→0.007385**. The candidate is **REJECTED** for promotion. Original head adds 500 MiB raw weights; separate offline C timings are not production TTFT.

**E35-v3** synthesized and validated 500 new prompts (250 ID/250 EN; 400 dev/100 holdout; 10 balanced categories; family-disjoint) with `human_gold=false` throughout. Exact dataset SHA **c95bce0d5dc78393792470a0d27e8273c050edb467b5b3a86cb7365492ab6927**. This is **DATA PREP PASS, NOT 500-INFERENCE/HUMAN GOLD PASS**. A fixed 20-case native sample experiment is separate and must only be scored if completion evidence is present.

Detailed evidence: `docs/audits/2026-11-03-rudy-lfm3-e33f2-f3-full-vocab-and-bf16-head-audit.md`; `docs/audits/2026-11-03-rudy-lfm3-e33f2-full-vocab-comparison.json`; `docs/audits/2026-11-03-rudy-lfm3-e33f3-bf16-tied-head-precision-ablation.json`; `docs/audits/e35_quality_500/manifest.json`.

**Binding verdict:** **E33-F Q6 FAIL / Q8 FAIL / E35 human gate open / production NO-GO**.

## E35-v3 paired objective native replay — actual results (2026-11-03)

Four v3 synthetic holdout cases per quantization ran to completion on first-party Rudy, at 48 maximum output tokens. Every raw native transcript and report hash was cross-checked. Q6/Q8 objective preservation or numeric success **3/4 each**; EOS completion **2/4 each**; exact Unicode-only response **1/2 each** (additional post-hoc descriptor, not a new gate). Both quantizations generated **two truncated Indonesian responses each**.

Indonesian arithmetic: 6 × Rp75,000 less one order discount Rp5,000 is **Rp445,000**. Q6 treated the discount as per-item and truncated; Q8 returned **Rp420,000**, wrong by Rp25,000. Neither passes. English arithmetic and Unicode succeed with EOS. Indonesian Unicode content is preserved but output is verbose/truncated.

Full evidence: `docs/audits/2026-11-03-rudy-lfm3-e35v3-objective4-paired-audit.json` and `docs/audits/2026-11-03-rudy-lfm3-e35v3-objective4-native-pilot-audit.md`.

Eight anonymized responses were written to `docs/audits/e35_quality_500/objective4_blind_packet.jsonl`. It is marked **PREPARED_NOT_REVIEWED**, reviewer count zero, and is **not independent human gold**. Four synthetic prompts from the 100-case holdout cannot be used to claim E35 release quality; original E33-F 12-case **9/12 FAIL for both quantizations** remains binding.

**E35 full holdout, independent human review, E32/E34/E36/E37/E38 and production certification remain OPEN. Production NO-GO.**

A fail-closed quality interlock now verifies the unchanged 12-case E33-F FAIL and native E35 pilot evidence: `tools/ai/lfm3_quality_release_interlock.py`. Output `docs/audits/2026-11-03-rudy-lfm3-e33f-e35-release-interlock-no-go.json` explicitly reports `production_eligible=false`; `--require-go` returns a nonzero status to block accidental promotion.



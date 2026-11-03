# Rudy Lang — E35-v3 native objective-quality pilot (Q6_K vs Q8_0)

**Date:** 2026-11-03  
**Scope:** First-party Rudy native LFM3-1.7B, offline research only  
**Verdict:** **Scoped evaluation complete / QUALITY NOT CERTIFIED / production NO-GO**

## Reproducibility and provenance

- Dataset: `docs/audits/e35_quality_500/e35-v3-500-synthetic.jsonl`, SHA-256 `c95bce0d5dc78393792470a0d27e8273c050edb467b5b3a86cb7365492ab6927`.
- 500 original template-based **synthetic** prompts; 400 development/100 holdout, 250 Indonesian/250 English. **No independent human gold**.
- Selected 4 cases from the 100-record holdout (one variant each for Indonesian and English calculation/Unicode). This is **only 4/100**, not the 100-case holdout or a release gate.
- Native runner: `build/e33f_quality_runner_fresh/Release/rudy_e33f_quality_runner.exe`, 48-token cap, locked system instruction, 4 matvec workers per process. **At most two concurrent runner processes**, no new model weights or production runtime modifications.
- Quantization identity: Q6_K and Q8_0 pinned to existing SHA-256 manifests. All eight cases were completed (4 per quant) and validated against raw native RESULT transcript lines and checksums.
- Full read-only paired report: `docs/audits/2026-11-03-rudy-lfm3-e35v3-objective4-paired-audit.json`. Raw transcripts and per-run JSON: `docs/audits/e35_quality_500/objective4_runs/Q6_K/` and `.../Q8_0/`.

## Results (fixed 48-token pilot)

| Metric | Q6_K | Q8_0 |
|---|---:|---:|
| Objective numeric/Unicode-preservation check | **3/4** | **3/4** |
| Completed with EOS | **2/4** | **2/4** |
| Unicode phrase present and unchanged | 2/2 | 2/2 |
| Strict copy-only Unicode response (post-hoc diagnostic) | **1/2** | **1/2** |
| Max-token termination without EOS | **2/4** | **2/4** |

Both models succeed on the **English calculation and English Unicode-copy** cases with EOS. The Indonesian Unicode phrase appears correctly in both, but the responses are verbose and **truncated** after 48 tokens; these do **not** qualify as complete answers or strict copy-only compliance.

**Indonesian calculation regression:** The prompt asks for 6 goods at Rp75,000 each, minus **one order-level discount** of Rp5,000. Correct total **Rp445,000**. Q6 interprets the discount as *per-item*, then truncates before a final amount. Q8 calculates **Rp420,000** (6 × [75,000 – 5,000]), which is incorrect. No scorer change reclassifies this as correct.

The strict output-format field was **added post-hoc** solely for diagnosis; it does **not** modify predeclared thresholds, original objective checks, or any binding gate.

## Blinded assessment readiness

A review packet with **8 model-blinded responses** has been prepared, and the alias→model mapping is held under the ignored `build/` directory. Packet `docs/audits/e35_quality_500/objective4_blind_packet.jsonl`, manifest `docs/audits/e35_quality_500/objective4_blind_packet.manifest.json`. It has status **PREPARED_NOT_REVIEWED** and **reviewer_count=0**. Blinding alone is not independent human gold and does not certify release.

## Next release blockers

1. Separate development-set algorithmic improvements for arithmetic order-level discount reasoning and bounded response completion; do not tune on these four already-observed holdout cases.
2. Complete a truly disjoint, independent, preregistered bilingual holdout with human adjudication and naturalistic prompts; full 100 v3 synthetic holdout alone does not replace human gold.
3. Preserve **original E33-F Q6 9/12 FAIL, Q8 9/12 FAIL** (minimum 10/12). Q8's better full-vocabulary KL/TV does **not** establish answer success.
4. Verify E34 target-host performance, E32 deadline/admission, E36/E37 state isolation, E38 clean-source regressions before production promotion.

**Production verdict: NO-GO.**

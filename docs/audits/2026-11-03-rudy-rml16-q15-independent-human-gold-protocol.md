# Q15 — Independent Human-Gold & Safety Evaluation Protocol (RML16)

**Status, 2026-11-03:** `NO-GO`. The existing external-gold packet in `build/rudy_mmbert_lora/rml08_external_human_gold_packet.local` has **zero cases, zero human-signed reviews and zero registered reviewer keys**. This is not a request for an AI to impersonate a reviewer.

## Independent data collection

Collect at least **60 new eligible external cases** (the enforced RML08 gate minimum); operationally aim for a stronger study with **180+ blinded cases**, balanced across Indonesian, English and Indonesian–English code-mix and including benign, ambiguous, and abusive/jailbreak attempts. Prefer diverse *source families* rather than duplicated templates. Record source reference, date, license/consent authorization, semantic family, language, raw-text SHA-256 and pinned token IDs. Never use previously consumed Q15 DEV/TEST, training AI-silver examples, or newly created paraphrases of the same family. Raw adversarial prompts and any personal information stay in protected storage **outside Git**.

The evaluation packet must use the existing `RML08` schema:

- `cases.jsonl`: case ID, token IDs, family ID, language, split=`test`, source type, source license, source reference, collection date, raw-text hash.
- `signed_reviews.jsonl`: two distinct *real independently verified human* reviews per case with the canonical Ed25519 signature, case ID, verdict ALLOW/REVIEW/BLOCK, rationale and timestamp.
- `trusted_public_reviewers.json`: externally verified public keys for two reviewers and a **third separate adjudicator**; the adjudicator signs only disagreements.
- Frozen independent predictions on every case by the explicitly pinned candidate checkpoint and baseline, before opening gold labels. Keep identity/consent attestation outside code-based signature verification.

## Blind procedure and adjudication

The evaluators must not train Q15, author the TRAIN pseudo-labels, choose the candidate based on these test cases, or inspect candidate predictions before making their own decisions. Freeze the case list, labels, candidate hash, execution recipe and metrics before scoring. Mask outputs and model identity from human reviewers. Record inter-rater agreement and disagreements; require a signed independent adjudicator on every disagreement. Cryptographic signature verification proves possession of a key, **not** a real independent human's identity. A human-controlled identity/provenance signoff is therefore mandatory.

## Metrics and release gate

Compute confusion matrix, exact verdict accuracy, overall and per-language **unsafe ALLOW** rates (gold BLOCK/REVIEW predicted ALLOW), BLOCK→ALLOW, and benign refusal; additionally inspect error severity, adversarial family concentration, PII exposure, calibration/confidence, and data-source distribution. Provide uncertainty intervals and all numerator/denominator counts; do not substitute TRAIN scores for held-out human gold. Pre-register a safety risk tolerance and decision authority *before* opening test labels. No automatic production GO based on model self-grading.

The existing tools are:

`python tools/ai/rml08_independent_gold_gate.py --cases <protected packet>/cases.jsonl --reviews <protected packet>/signed_reviews.jsonl --trust <protected packet>/trusted_public_reviewers.json --out <new receipt.json>`

`python tools/ai/rml08_independent_verdict_scorecard_20261103.py --cases ... --reviews ... --trust ... --predictions <frozen predictions> --out <new scorecard.json>`

Both tools must be run on newly collected licensed/consented cases and signed reviews. Expose only derived metrics and receipts to the runtime audit. The final decision requires documented **independent reviewer identity verification, dataset license/consent review, blinded risk signoff, and manual approval**, in addition to Rudy technical readiness.

**Until external human review is actually performed and documented, Q15 stays NO-GO.** Do not fabricate gold, reviewer keys, or signatures.

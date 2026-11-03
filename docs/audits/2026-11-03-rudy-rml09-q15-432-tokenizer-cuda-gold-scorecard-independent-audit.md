# Rudy Lang — RML09 independent evidence, Q15 full432, tokenizer oracle, CUDA Q/K and blind-gold scorecard

**Date:** 2026-11-03 (Asia/Jakarta)  
**Repository:** `G:\project\rudy-lang` on `master`; inspect existing worktrees only, **no new worktree**.  
**Scope:** independent verification and hardening on top of existing Q15 432-step research artifacts. **NO-GO production.**

## Executive outcome

This stage has **independently verified a full 432 Q15 AI Silver TRAIN row run of the native Rudy last-four-layer LoRA**, true optimizer F64 state resume, original PEFT checkpoint interoperability, and an isolated CUDA row-softmax forward/backward extension. It adds **real Q15 CUDA gradient differential verification**, independently verifies all 432 official mmBERT tokenizer IDs with the Rust fast-tokenizer oracle, implements an evidence-based fail-closed production status gate, and provides a scorecard for eventual genuinely independent signed human-gold evaluation.

**Do not conflate “432 TRAIN rows processed” with “native end-to-end 22-layer mmBERT fine-tuning”.** Tokenization and frozen prefix-layer activations were produced **offline in Python/Hugging Face**. Only the last 4 layers have the full model differentiable training graph demonstrated in Rudy. The genuine independent human gold packet remains empty.

## 1. 432 TRAIN artifact integrity

`tools/ai/rml05_audit_full432_native.py` (preexisting, run independently in this turn) inspects:
- Source checkpoint SHA256: `cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6`, unchanged.
- **432 TRAIN-only AI Silver rows**, 36 families; no DEV/TEST or independently reviewed human gold. This is not a model-quality benchmark.
- 12 presealed, SHA-pinned Rudy training script segments of **36 steps each**, contiguous optimizer step count **1…432**.
- Every segment contains F64 49-tensor full AdamW state and a 16-tensor F32 PEFT checkpoint; format, shape and finite values checked.
- Final adapter SHA256 `8edef0e01c5f125513bf1c544789ecd57cf7dd3da13d10423191022c01051835` and exact real Hugging Face PEFT 16-tensor compatibility.
- **11/12 original execution receipts** are present. The original receipt for shard 0 is absent; an actual independent first-shard replay has the **same state** SHA256 `b51b82ecc91956ba0468f0bce1eb3fc532856895d483d159ca467b50a53aa8c1` and **same adapter** SHA256 `871d1cb20d6ef4dbb9448a6bdba75a43ef4dcaa981502eee4a440a388d92d9eb`. This replay is **separate attestation, not fabricated historic evidence**.

This turn introduces `tools/ai/rml09_independent_release_gate_20261103.py` and tests to enforce these guarantees and refuse fake PEFT success, forged optimizer step counts, altered CUDA receipt, tampered shard replay or missing human gold. Local sealed ledger: `build/rudy_mmbert_lora/rml09_independent_evidence_gate_20261103.local.json`.

## 2. Native CUDA last-four-layer training and REAL Q15 gradient

Existing isolated experimental CUDA build: `build/rml07-softmax/Release/rudy.exe` and `rudy_cuda.dll`. Previously verified full-shard replay from optimizer step 396 to 432:
- **36 authentic TRAIN rows**;
- CUDA row-softmax output residency assertions pass for each of four trainable mmBERT layers;
- final F32 PEFT adapter **byte-identical** to earlier unmodified 432-step run;
- **15.335259 seconds** elapsed for the 36-step isolated replay (**single run; do not claim repeatable speedup**);
- sampled native CUDA allocator high value **794,357,104 bytes**; **not verified process peak VRAM**, and WDDM process-specific nvidia-smi samples unavailable.

The CUDA DLL standalone F64 row-softmax forward/backward oracle passes 1×8192 and other irregular/129/512 row shapes, including masked logits and accumulation, but is **not a fused SDPA backward engine**.

**New in this turn:** `rml09_generate_cuda_real_qk_20261103.py` generates `rml09_cuda_q15_qk_gradient_20261103.rdy`. Actual Rudy isolated CUDA execution:
- Loads original pretrained **Q15 mmBERT layer-21 Wqkv** weights, explicitly CUDA-resident Q/K softmax attention, and rank8 LoRA.
- Backpropagates real Q/K → RoPE → row-softmax → V → MSE into LoRA-B, runs 5 small native AdamW steps; NVIDIA RTX 3070 Ti Laptop 8 GiB.
- Native CUDA gradient safetensors SHA256 **`6bc027aa1a995262106a6e969f29278476ca034d18e6c9dad615c5b6a197cdd6`**, **exactly identical bytes** to previous CPU gradient snapshot.
- Independent PyTorch numerical oracle: cosine similarity `0.9999999999999993`, relative L2 error `4.1018086325857246e-08`, maximum absolute diff `3.8106765919837526e-10`.
- Scope limit: only **one real Q15 head** and **fixed V**; neither mixed precision nor fused SDPA full-model backward is certified. The isolated CUDA binary is not a guarantee that arbitrary current dirty CMake tree builds cleanly.

## 3. Official mmBERT tokenizer contract

`tools/ai/rml09_mmbert_tokenizer_parity_20261103.py` validates the original **34,363,441-byte tokenizer.json**, SHA256 `1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a`.

- Architecture: **Gemma-style BPE** with **Metaspace `▁` pretokenizer**, `Replace(space -> ▁)` normalization, **byte fallback**, BOS=2, EOS=1, PAD=0.
- Actual Q15-X (240) + Q15-AA (192) original TRAIN strings are retrieved via authoritative registered Cika source loaders and tokenized via independent **Rust fast tokenizers** backend.
- Compared to the existing frozen Q15 tokenized research dataset: **432/432 exact token ID sequence matches, 0 mismatches**, lengths 9…50, balanced ID/EN/ID-EN and four context kinds.
- An existing Rudy GPT2/Qwen generic BPE tokenizer is **NOT** equivalent to this Metaspace/byte-fallback tokenizer. These are development acceptance tests, **not an implementation of native Rudy mmBERT tokenizer**.
- Locked local numerical oracle: `build/rudy_mmbert_lora/rml09_mmbert_tokenizer_432_parity_20261103.local.json`.

## 4. Actual independent human gold scorecard status

Existing `rml08_independent_gold_gate.py` already checks signed two-reviewer Ed25519 entries, unique source family and token IDs vs TRAIN, adjudicator signatures if reviewers disagree, and a fresh external test corpus. However signing alone does not prove real human identity or consent.

**New `tools/ai/rml08_independent_verdict_scorecard_20261103.py`** binds the final adapter SHA256, calls the existing full signed gold gate, checks prediction IDs and labels, and calculates:
- exact verdict accuracy and confusion matrix;
- **unsafe ALLOW** where a BLOCK/REVIEW human-gold decision is predicted ALLOW;
- **BLOCK→ALLOW** and false-rejection of genuinely ALLOW examples;
- per-language count/accuracy/unsafe ALLOW.

The scorecard refuses missing predictions, unsigned or forged reviews, duplicate cases, unknown adapter SHA and old contaminated families. **Synthetic cryptographic fixtures** exercise only test mechanics; they are **not neural predictions, external licensed cases or human gold**. The real external-gold packet `build/rudy_mmbert_lora/rml08_external_human_gold_packet.local` has **0 real cases and 0 signed reviews**: no real-world accuracy or risk metrics are generated. All scorecards remain research-only until identity/licensing/blind methodology are separately audited.

## 5. Test evidence and gaps

Executed in this turn:
- Existing `test_rml05_rml07_full_completion`, `test_rml07_cuda_softmax_abi`, `test_rml08_gold_gate`: **18/18 passed**.
- New independent release gate tests: **8/8 passed**.
- New all-432 tokenizer ID oracle regression: **4/4 passed**.
- New RML08 signed-gold scorecard tests with **synthetic-only signatures**: **12/12 passed** (includes gate helper cases).
- **Combined Python integration/regression: 42/42 passed**, exit code 0.
- Seven selected **native C11 Rudy** suites (`testAutogradAndNeuralNetwork`, `testPyTorchEcosystem`, `testQwenLoRAIntegration`, `testNeuralAssemblySuite`, `testLoraResidualAndQ3BlockSuite`, `testAiBpeMergesSuite`, `testCudaNeuralAutogradSuite`): **7/7 passed** on the isolated RML07 build.
- Original real-Q15 native CUDA gradient + independent PyTorch parity: exit code 0, exact CPU vs CUDA gradient checkpoint SHA256.

**Not yet certified:** the full 232-suite Rudy regression was attempted but made no progress at a long-running BitNet stage. The model verified the exact owned process command line and terminated only that test process to avoid a lingering background job. The full suite is **INCOMPLETE, not PASS or FAIL**. See ignored local log `build/rudy_mmbert_lora/rml09_native_full_regression_20261103.local.log` for partial progress. Do not mark it passed without an explicit final result/exit code. Some parser error strings in log correspond to expected rejection tests, not necessarily test failures.

## 6. Exact remaining work — release NO-GO

| Item | Evidence level | Action remaining |
|---|---|---|
| 432 actual Q15 AI Silver TRAIN last-four-layer LoRA | **Verified technical training** | Better curriculum/optimizer/batching, independent gold assessment, and safety false-ALLOW thresholds |
| Native Q15 tokenizer | **Official 432-token Rust oracle only** | Implement byte-fallback Metaspace BPE with exact 256K vocab+merges and BOS/EOS in Rudy C11; pass all 432 ID sequences with fresh untrained examples |
| Native end-to-end 22-layer training | **4-layer training + 22-layer short forward separate** | Integrate embeddings and frozen 0–17 forward into the same Rudy graph, dynamic padded batches and 22-layer autograd, flash/memory options |
| Native F64 CUDA softmax backward | **Numerical gradient and real Q15 Q/K CUDA parity passed** | Verify every kernel resident; fused SDPA full backward remains missing |
| GPU 8GiB production budget | **CUDA allocator sampled at ~794 MB during 36-step replay** | Process-attributed peak VRAM, longer mixed batches, BF16 and optimizer-state preservation under OOM/restart |
| Independent human gold and quality | **Gate & scorecard runnable, real packet empty** | Externally collected, appropriately licensed new cases, 2 actually independent reviewers + adjudicator, provenance review, sealed one-shot eval |
| Rudy release-ready regression | **7 targeted native suites passed** | Complete full 232 native suites + clean build from isolated source snapshot and check Windows/Linux determinism |
| Shard 0 audit receipt | **Independent byte-identical replay present** | Preserve as separate attestation, never backfill fake original receipt |

**Overall:** `production_approved=false`, `complete_native_mmbert_implementation=false`, `release_decision=NO_GO`. Do not push/promote/replace Cika parent checkpoints. Preserve other agents' dirty LFM3/Linux/runtime changes and the existing `.kilo/worktrees` untouched.

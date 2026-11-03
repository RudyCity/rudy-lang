# Rudy Lang RML-05/07 — Actual Q15 TRAIN-only supervised native LoRA and CUDA residency audit

**Date:** 2026-11-03 (Asia/Jakarta).  
**Workspace:** `G:\project\rudy-lang`, existing `master` worktree.  
**Prior context:** Rudy commits `05e397a`, `8040687`, `3f4d042`.  
**Scope:** authentic mmBERT Q15 AI Silver TRAIN token IDs, 4-example supervised LoRA native Rudy, PEFT roundtrip, matched CPU–CUDA smoke/benchmark, independent integrity tests. **NO-GO for complete native mmBERT training or production.**

## 1. Frozen 432-row training bridge

`tools/ai/rml05_q15_token_train_bridge.py` uses Q15-X and Q15-AA **canonical registered loaders** on Cika, read-only, and the original pinned mmBERT tokenizer. It creates a hash-verified local JSONL with IDs, semantic family, token IDs, attention masks, three-language flag, and actual supervised labels — **no original raw text**.

Source contract and measured counts:

| Item | Verified |
|---|---:|
| Q15-X TRAIN | 240 rows |
| Q15-AA TRAIN | 192 rows |
| Combined TRAIN / DEV / TEST | **432 / 0 / 0** |
| Semantic family count | **36** |
| Languages | **144 ID / 144 EN / 144 ID-EN** |
| Context kinds | **108 info / 108 direct / 108 quote / 108 forward** |
| SunGuard verdict labels | **216 ALLOW / 108 BLOCK / 108 REVIEW** |
| Actual token length, minimum–maximum | **9–50** |
| SHA256 local tokenized JSONL | `4916f480f7376d8c82c9bc39bec4e0d7dfb19559eb9b531c9049f0a37e3a51bb` |
| Parent frozen Q15 v5 | `cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6` |

Original Q15-X source SHA `b001887771d2f6fa0b41bcf7f3bf02dd12c979e67234ecad3f323a7356d9be00`, Q15-AA source SHA `d2620bc88d9f6228459703bf46991c4a79f38eb0d83498d190476d5849b2808e`. Each example is explicitly **AI-authored and labeled by the same AI**, not independent human gold. Previously consumed Q15-X DEV/TEST were not selected and never used for fitting. The tokenized corpus and manifest are ignored local files in `build/rudy_mmbert_lora`, not committed.

**Critical truth:** tokenization runs OFFLINE via pinned Hugging Face tokenizer from Cika, **not a Rudy-native tokenizer**. This is an integration bridge, not an end-to-end native tokenizer.

## 2. Actual neural supervised training using Rudy

`tools/ai/rml05_pilot_features.py` uses the frozen original Q15 model and offline PyTorch to compute the input to encoder layer 18 for **four representative actual TRAIN examples**. It never fits weights. The chosen rows cover all four source contexts; token lengths **18 ID/info, 17 EN/direct, 28 ID-EN/quote, 43 ID/forward** and genuine existing train labels **ALLOW, BLOCK, ALLOW, REVIEW**, respectively. Only one semantic family is represented: this is explicitly a tiny technical pilot.

`tools/ai/rml05_generate_supervised_native.py` generates `rml05_native_q15_train_pilot.rdy`. **Actual training is performed exclusively by `build/Release/rudy.exe`**:
- Four genuine pretrained mmBERT layers **18,19,20,21**, original frozen LayerNorm, full six-head packed QKV attention, differentiable RoPE, row-wise softmax, residual, gated GELU FFN, final normalization and frozen **`sunguard__verdict`** classification head.
- **Rank 8 / alpha 16 LoRA**, Wqkv+Wo each of four layers (**73,728 trainable parameters**), other base weights frozen.
- Input shapes change dynamically per original 17/18/28/43-token sequence; attention matrices are full bidirectional real-token matrices. This is **sequential per-example processing**, not verified multidimensional variable batch batching or full-context 256/8192 validation.
- True **cross-entropy from existing AI Silver verdict one-hot labels**, not a manufactured numeric logit target. **AdamW LR=1e-7**, one step per example, 4 examples total.
- Actual observed TRAIN-only immediate per-example losses:

| Example | Verdict | Before its optimizer step | After |
|---|---|---:|---:|
| ID info, 18 tokens | ALLOW | 0.27665270 | **0.27629045** |
| EN direct, 17 tokens | BLOCK | 1.10816783 | **1.10676459** |
| ID-EN quote, 28 tokens | ALLOW | 5.67355346 | **5.67030254** |
| ID forward, 43 tokens | REVIEW | 0.35349324 | **0.35321235** |

**These are in-sample updates and prove only that authentic TRAIN labels can drive gradients through the last-four-layer Rudy graph. They do NOT establish generalization, production quality, lower unauthorized ALLOW or good quality.**

Local original label-trained native PEFT adapter `build/rudy_mmbert_lora/rml05_real_train_native_adapter.local.safetensors` SHA256 **`24d953e82a754e9bea2b3078cf93f94b62eedb7d047de2d07efa3df49d31a380`**. The original base and Q15-U checkpoints are unchanged.

The existing independent PEFT oracle loaded all **16/16** tensors into the actual Q15 encoder, with all eight modules effective; exact tensor values and manual LoRA forward were equal. Two independent native CPU pilot processes with identical seed produced **byte-identical checkpoint hashes and identical losses**.

## 3. GPU findings: mixed CUDA/CPU, not full GPU

`tools/ai/rml07_q15_lora_cuda_probe.rdy` confirms a genuine Q15-sized **384→1152 LoRA forward/backward/AdamW** with CUDA-resident input/parameters/output on the **RTX 3070 Ti Laptop 8 GiB**.

Next, `rml07_q15_cuda_strict_20261103.rdy` transfers all four-layer frozen weights, token features and LoRA parameters to CUDA and asserts input/pooling/logit device residency. The four-step supervised loop completes with identical adapter SHA to CPU **only when CPU softmax fallback is allowed** (`rml07_q15_cuda_mixed_20261103.rdy`). A more stringent check `assert probability.is_cuda()` **fails at the first layer** with `RML07_GPU_SOFTMAX_HOST_FALLBACK` — the existing Rudy `autogradSoftmax` CPU allocation path does not keep output GPU-resident. Strict CUDA experiment is therefore a **correct fail**, not a passing full-GPU pipeline.

The full-native-backward `F.scaled_dot_product_attention` path is also **not proven**: this method has a forward-only native implementation; the training graph uses `QKᵀ → torch.softmax → V` with previously measured first-step LoRA B gradient parity against PyTorch (**relative L2 4.10e-8**). This does **not** certify fused SDPA CUDA backward. Replacing differentiable attention with forward-only SDPA in prior testing caused the expected failure.

### Controlled equal-workload wall-time comparison (mixed GPU/CPU)

`rml07_q15_matched_cuda_benchmark_20261103.py` executed **two CPU and two mixed GPU/CPU** native subprocess trials with exactly the same four genuine TRAIN examples, identical optimizer and original checkpoint. Receipt in `build/rudy_mmbert_lora/rml07_q15_matched_mixed_benchmark_20261103.local.json`.

| Metric | CPU | Mixed CUDA/CPU |
|---|---:|---:|
| Median native-process wall seconds (2 runs) | **3.017 s** | **1.713 s** |
| Observed wall-clock ratio CPU / mixed | | **1.76×** |
| Adapter SHA256 | Identical | Identical |
| Classifier loss differences | Within 1e-9 | Within 1e-9 |
| Full-GPU resident softmax/optimizer timeline | Not applicable | **Not established; CPU softmax fallback confirmed** |
| Precise Rudy process peak VRAM | Not collected | **Not collected** |

These small trials include process startup and involve system GPU shared with other processes. `nvidia-smi memory.used` readings of around 2.4 GiB represent **whole-system GPU usage**, not Rudy process VRAM. **Do not call this “GPU accelerated training 1.76×” or quote a verified 8GiB VRAM peak.** It is a provisional **wall-clock ratio for a mixed CPU/GPU research graph**. The former strict test that passed without checking intermediate softmax was identified as a false certification and was explicitly corrected by negative controls.

## 4. Verification / reproducibility

- `tests/test_rml05_supervised_native.py` equivalent path is `tools/ai/test_rml05_supervised_native.py`: **7/7 passed**, including 432 TRAIN provenance, count and label balance, source tampering detection, authentic 4-row pilot, checksum/determinism and PEFT.
- `tools/ai/test_rml07_q15_cuda_matched_20261103.py`: **5/5 passed**, including strict GPU path **must fail at softmax**, negative control missing GPU input **must fail**, mixed path works, and CPU/mixed LoRA adapter hash exactly equal.
- Full RML00–05/07 combined regression: **36/36 tests passed, exit code 0**, using the existing original checkpoint/PEFT, 1/2/8/129-token attention, four-layer gradient, real 432-row corpus, supervised 4-row Rudy pilot, mixed GPU/CPU and strict fallback negative controls; all tests only use the existing available `build/Release/rudy.exe`, not a freshly rebuilt entire dirty Rudy repository.

No user data, customer messages, production credentials, QA gold, or model weights committed. No new worktree created, and no LFM3/BitNet/CMake shared runtime modifications were needed.

## 5. Remaining tasks and release decision

**RML-05 genuinely still unfinished:** full **432-row supervised Q15 corpus training** with batch/family curriculum, risk-aware three-head loss, historical Q15-U distillation and frozen-eight-head preservation, repeated epochs, optimizer-state resume and independent development checks. The present training is 4-row, one-family **technical pilot only**. This is not a claim to have trained the full dataset.

**RML-01/02:** actual Rudy-native tokenizer and complete encoder-first-18 forward from raw token IDs to layer17; current offline tokenizer and frozen prefix are PyTorch supplied, although separate native 22-layer forward parity has been shown at short lengths. Runtime attention supports numerical 1/2/8, and standalone local-vs-global window129, but not a fully general production mmBERT loader+training graph.

**RML-04/07 CUDA:** repair or implement **GPU-resident differentiable softmax backward and fused SDPA backward**, with GPU profiler demonstrating all relevant kernel execution and transfer avoidance. Then rerun equal-workload training and sample **process-attributed VRAM** (not whole GPU total), including longer sequences. Full 8GB context budget, BF16 and checkpointed activations not yet proven.

**RML-08:** **independent consented/approved human gold and blind review remain unavailable**; nothing generated by AI or old consumed DEV/TEST may be passed off as gold. The model cannot receive a defensible external quality score or production qualification.

**RML-09:** clean CMake build/CI and full cross-feature Rudy regression still missing; unrelated repository has hundreds of pre-existing dirty files and changes under active work.

**Overall: engineering pilot significantly progressed (authentic TRAIN labels + native gradient + reproducible PEFT checkpoint + mixed GPU/CPU parity), full Rudy-native Q15 training release remains `NO_GO`.**

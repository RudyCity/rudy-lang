# Rudy mmBERT RML12 — full 432 TRAIN native LoRA, PEFT and independent gradient audit

Date: 2026-11-03. Workspace: `<REPO>`, branch master, HEAD verified `c1bf019`. Research-only, NOT approved for release. This report is a technical trace of actual performed experiments, not a model safety/generalization evaluation.

## Implementation completed

- Created `src/ai/native/mmbert_lora_train/src/main.rs`: real TRAIN-only pipeline: native Metaspace tokenizer → original SHA-pinned ModernBERT 18-layer frozen prefix → layers 18–21 with trainable LoRA on Wqkv and Wo → three SunGuard cross-entropies → manual analytic Q/K/V, LayerNorm, GELU and LoRA A/B backward → decoupled AdamW and immutable atomic resume state. No Python/PyTorch in the training runtime.
- LoRA: 8 projection modules, r=8, alpha=16, **16 A/B tensors, 73,728 trainable F32 values**. Original model and tokenizer strictly read-only, checkpoint hash pinned. Dataset: 432 AI_SILVER Q15 TRAIN-only rows across 36 families, corpus SHA `2b8cb98714b0d2cf5550177afb5d8a218f901d47192d8d05d978309aa4b2ffca`. DEV/TEST not used.
- Fixed source math compiler error in negative RoPE exponent (usize negation), corrected GELU derivative multiplier (was twice theoretical derivative), and moved 1 MiB SHA buffer from Windows stack to heap to eliminate startup stack overflow.
- Added `tools/ai/rml12_lora_gradient_audit` with seven gradient/finite-difference tests. **7/7 PASS**; the native LoRA crate's math tests also PASS.
- Implemented segmented training runner `tools/ai/rml12_native_lora_segment_runner.py`, immutable SHA-verified state and receipt every 36 rows. All **432/432 samples completed** with no skipped row. Final checkpoint `build/rml12-mmbert/lora-step432.json`, SHA `5cda555efaddfbd691e087158f99d7f57a7175399a436a89b3e7bfbc6f0d4653`; sum TRAIN-only cross-entropy 1302.9872219637036. This is not a DEV/TEST metric and **does not establish model quality**.
- Exact replay: uninterrupted 2-step run equals 1-step+resume to step2 byte-for-byte. A single 72-step run from state360 equals the original two 36-step checkpoints to432 byte-for-byte, verified at final SHA. **Full 432-step single-process versus interrupted comparison subsequently executed: byte-identical PASS**. Original 12x36 state and a fresh 432-step run using four Rayon threads both produced SHA `5cda555efaddfbd691e087158f99d7f57a7175399a436a89b3e7bfbc6f0d4653`. Fresh state: `build/rml12-mmbert/lora-step432-uninterrupted.json` (155.38 seconds).
- Native standard PEFT safetensors exporter `src/ai/native/mmbert_lora_train/src/bin/export_peft.rs` writes 16 LoRA tensors with correct PEFT names/shapes, read-only base lineage. Adapter `build/rml12-mmbert/lora-step432.peft.safetensors`, SHA `d61450aaba692e57c1eaf6a72bf9a0b590442b94e5ae373c0a8a173f836ce6ce`. Independent `safetensors` parser verified **73,728/73,728 F32 elements bit-exact**, rejected incomplete export and overwrite. Receipt `build/rml12-mmbert/lora-step432-peft-parity.json`.
- Independent frozen-original-model PyTorch autograd oracle validated LoRA after native step1 on **three real Q15 TRAIN-only samples**, lengths 15,43,50, each **16 A/B gradient tensors / 73,728 float values**. All **48 tensor comparisons / 221,184 gradient elements passed**, max relative L2 across samples ~5.84e-6 (required ≤1e-3); CE loss absolute difference ≤5.72e-6. Oracle receipts are the **separately verified immutable** files:
  - `build/rml12-mmbert/native-grad-row-index1-torch-parity-verified.json` (length15)
  - `build/rml12-mmbert/native-grad-row-index2-torch-parity-verified.json` (length43)
  - `build/rml12-mmbert/native-grad-row-index27-torch-parity-verified.json` (length50)
  Earlier incorrectly named `native-grad-row2-torch-parity.json` was superseded after a report-path bug in the Python oracle CLI. The writer now uses create-only `--out`. Do not use the superseded file.
- `tools/ai/rml12_native_lora_training_audit.py` confirms all eight projection modules change across optimizer steps, 6 invalid-input/metadata/collision negative controls reject, unchanged pretrained model. Report `build/rml12-mmbert/lora-two-step-integrity-audit.json`.
- Standalone SDPA CPU F64 grouped KV/QKV gradient test compiles with strict `gcc -std=c11 -O2 -Wall -Wextra -Werror` on WSL Ubuntu 24.04 and passes. Windows NVCC CUDA **reference** SDPA F64 kernel also passed against CPU; integrated native FP32 CUDA training and process-peak VRAM are **not** verified. Rust/Cargo not present in WSL Ubuntu, so Rust cross-platform build not certified.

## Evidence-based release gate

Generator: `tools/ai/rml14_mmbert_partial_evidence.py`, verified artifact SHA-256 and wrote `build/rml14-mmbert/partial-technical-evidence-20261103.json` plus `build/rml14-mmbert/loRA-replay-three-sample-aggregate-20261103.json`. Gate: `build/rml14-mmbert/release-gate-with-verified-partial-20261103.json`.

**5 of 11 technical evidence keys verified PASS**: tokenizer 432+240 exact; native 432 text→optimizer; CPU independent LoRA gradients; exact PEFT16 F32; full432 atomic resume/replay parity. Both Rudy technical runtime and Q15 model decisions still **NO_GO**, as required.

**Unmet technical evidence:** 256-token full encoder hidden FP32 parity (original synthetic probe error 0.0032694 > fixed 0.001), integrated CUDA FP32/BF16 fused SDPA backward/LoRA training, accurate per-process CUDA VRAM and OOM rollback, full 232-suite regression, cross-platform Rust Linux build/packaging. CPU F64 CUDA reference and WSL SDPA do not count as the missing integrated gates.

**Unmet Q15 model qualification:** independently signed human gold, independent safety metrics, and legal/provenance review. No test-only release claim is valid without those items; AI-authored pseudo-gold must never masquerade as independent human review.

## Source and concurrency policy

All changes made in original project in place. **No worktree created**, no reset/stash, no broad staging, no commit/push. Original repository had 48 unrelated tracked dirty files from parallel work, preserved. The trainer and audit outputs are new/isolated, original frozen Cika model/tokenizer never modified.

## Reproduction

```sh
cargo test --offline --manifest-path tools/ai/rml12_lora_gradient_audit/Cargo.toml --target-dir build/rml12-mmbert/lora-gradient-audit
cargo test --offline --manifest-path src/ai/native/mmbert_lora_train/Cargo.toml --target-dir build/rml12-mmbert/native-lora-cargo
cargo build --offline --release --manifest-path src/ai/native/mmbert_lora_train/Cargo.toml --target-dir build/rml12-mmbert/native-lora-cargo
python tools/ai/rml12_native_lora_training_audit.py  # uses existing immutable receipts; outputs must be unused for a rerun
python tools/ai/rml12_native_lora_peft_parity.py     # likewise immutable receipt
python tools/ai/rml14_mmbert_partial_evidence.py   # likewise immutable
```

Next engineering focus: preserve and isolate parallel changes; resolve 256-token activation amplification without loosening tolerances; independent long-context LoRA gradchecks, full432 uninterrupted parity, GPU-resident fused FP32/BF16 graph with correct backward and OOM rollback, then process VRAM, WSL Rust build, full232 regression and Q15 independent human release review.

## Verified full-432 replay gate update

RML14 full replay receipt: `build/rml14-mmbert/full-432-resume-parity-20261103.json`, SHA `94e2c2a954619f4f19b6a595c2a8c4f356856033ae599e9315d53fb3dcab36f3`. Updated SHA-pinned evidence: `build/rml14-mmbert/partial-technical-evidence-full432-20261103.json`; updated decision: `build/rml14-mmbert/release-gate-full432-replay-20261103.json`. Exactly 5/11 technical evidence keys PASS, 6/11 still not certified. Both runtime and Q15 model remain NO_GO.

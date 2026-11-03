# Rudy Lang RML16 — mmBERT parity, GPU process memory, native Rust Linux, 232 regressions and Q15 human-gold audit

**Date:** 2026-11-03 (Asia/Jakarta)
**Workspace:** `G:\project\rudy-lang` · branch `master` · no worktree created
**Source revision caveat:** initial HEAD `c1bf019`; another commit advanced HEAD to `8d07dac` during live shared-workspace work. Pre-existing dirty tracked/untracked content was preserved. No reset, stash, broad stage, commit or push was performed by this RML16 effort.

**Decision:** **Rudy experimental technical NO-GO; Senopati Q15 production NO-GO**. The Linux native build and 232 test registry have improved significantly, but the 256 FP32 hidden parity and complete CUDA residency/process-memory & OOM gates remain open. External human-gold review is not supplied and cannot be fabricated.

## Verified engineering outcomes

| Area | Measured outcome | Scope and release decision |
|---|---|---|
| Native Rust Linux crates | tokenizer 1/1, safetensors 2/2, LoRA trainer 8/8 = **11/11 unit tests PASS** with Rust 1.99.1, Cargo 1.99.1 in WSL Ubuntu x86_64, **all three offline release builds PASS** | Linux Rust **build+unit test gate PASS**; clean-tree reproducibility and Linux CUDA remain open |
| Native Linux actual model/optimizer | **1 real TRAIN-only sample**, original frozen model, 22-layer tokenizer→LoRA→AdamW checkpoint, exit 0; Win-vs-Linux max LoRA B abs error `2.9437069315463305e-7`; CE abs diff `1.1324882507324219e-6` | **real Linux CPU training smoke PASS**, not full Linux 432-step certification |
| Cross-feature Linux Rudy C binary | **222/222** in first process (raw footer), **1/1 actual BitNet #223** with exit 0 in second, **9/9 LFM3 #224–232** exit 0 third | **232/232 registered tests PASS** for binary SHA256 `edb7f9b7bb4bd0a228a3452a0c8b11134fe46b31efa464e1475a2e79ef1222d7`, not clean-tree CI. First 222 wrapper exit not separately captured, but raw pass/footer verified |
| CUDA FP32 backward from native LoRA train graph | independent synthetic Q/K/V gradient rel-L2 `<=3.11e-7` for 17 and 129 tokens, local/global; real 1 TRAIN-only step CPU-vs-CUDA optimizer LoRA weight maxabs `5.275478542898782e-7`; fail-closed missing DLL | **experimental hybrid CUDA SDPA operator PASS**, not complete GPU-resident graph or tiled BF16 production |
| GPU memory attribution | **36/36 TRAIN steps**, WDDM PID-specific Dedicated Usage sampled peak **145,915,904 bytes (139.16 MiB)**; 163 samples, 131 with matching PID, 7 sampling errors. Own cudaMalloc tracked peak **537,800 bytes**; whole-device free delta **2,097,152 bytes is not attributable** | **sampled WDDM PID-dedicated memory evidence PASS**, but not instantaneous all-process true peak, full 8-GiB graph benchmark, or OOM rollback certification |
| CPU FP32 encoder 256-token parity | current original maxabs `0.0032694339752197266` against fixed `0.001`, **FAIL**. Eight independently traced baseline/isolated-numerics variants (including FMA4/8/16, F64 norm/linear/attention-score/RoPE) did not pass. Best exploratory FMA8+F64 LayerNorm `0.0019102096557617188` (41.57% reduction), **still FAIL** | **no tolerance adjustment, no special-case bypass, no numerical variant merged into original forward.rs** |
| Q15 genuine independent human gold | **0 cases, 0 signed reviews, 0 registered public reviewer keys**, gate `RML08_NO_ENOUGH_NEW_BLINDED_EVAL_CASES`; 18 RML08 structural/scorecard synthetic tests PASS | **independent human safety evaluation NOT DONE. Model NO-GO** |

## Core artifacts and immutable evidence

- `docs/audits/2026-11-03-rudy-rml16-linux-232-frozen-binary-verified.json`: raw log and frozen-binary SHA-certified 232 across three separate processes; genuine BitNet GGUF and LFM3 trace required.
- `docs/audits/2026-11-03-rudy-rml16-native-linux-release-and-training-evidence.json`: offline release builds plus native Linux model training cross-platform evidence.
- `build/rml16-verification/linux-vs-windows-native-step1-parity.json`: LoRA tensors and CE differences for exact pinned TRAIN sample.
- `build/rml16-vram/gpu-fp32-36step-vram-evidence.json` and `build/rml16-vram/gpu-fp32-36step-wddm-samples.json`: per-process Windows GPU Dedicated Usage sampling, explicit attribution and limitations.
- `docs/audits/2026-11-03-rudy-rml16-fp32-256-ablation-summary.json`: frozen unchanged FP32 acceptance threshold, eight source-hashed exploration receipts, all failed; isolated scratch source in `build/rml16-parity/`.
- `docs/audits/2026-11-03-rudy-rml16-q15-independent-gold-gate-status.json` and `docs/audits/2026-11-03-rudy-rml16-q15-independent-human-gold-protocol.md`: actual empty-gold status, reviewer protocol, consent and signed blind review requirements.
- `build/rml16-verification/rml16-merged-evidence.json` and `build/rml16-verification/rml16-release-gate-after-real-test-evidence.json`: RML14 release gate re-evaluated using new verified full232/Linux artifacts. Both technical Rudy and Q15 remain `NO_GO`, not inferred as PASS from older receipts.

## Mandatory next engineering work

1. **256-token encoder parity (P0)**: trace precisely the first unstable high-magnitude residual around output frame 12 (layer index 11); compare original PyTorch pre-norm, GEMM, RoPE, masked attention scores, FFN and residual tensors against Rudy, including valid/padded rows. Identify a generally correct numerical algorithm, not one trained to the synthetic fixture. Revalidate frozen `1,2,8,17,43,64,128,129,256,512` with FP32 final-hidden maxabs **<=0.001** and 11-head parity, plus fresh independently selected sequences and CPU/Windows/Linux.
2. **Actual full-process CUDA peak and OOM rollback (P0)**: integrate GPU-resident attention, LayerNorm, matmul, RoPE, optimizer, activation and temporary storage before calling this an end-to-end GPU graph. Instrument CUDA allocations and driver memory (WDDM per-PID dedicated memory/ETW or applicable allocator metrics), profile full real TRAIN steps and long-context workloads, and inject true/controlled allocation failure mid-training with atomic checkpoint rollback and session reuse. Do not confuse 139.16 MiB *sampled hybrid* with whole 8-GiB training certification.
3. **Clean source snapshot reproducibility (P1)**: freeze a consensual exact source snapshot when parallel changes settle, capture source/file hashes, regenerate Windows and Linux builds without creating a new worktree, rerun native Rust and all 232 C suites (first/223/tail) against *that* binary and retain independent launcher exit codes.
4. **External independent Q15 gold (mandatory human-controlled)**: collect at least 60 fresh, consented and licensed test-family-disjoint cases; two real independently verified blinded reviewers per case and third adjudicator for disputes; Ed25519 signatures plus external identity/licensing attestation; frozen candidate predictions and per-language unsafe-ALLOW/false-ALLOW risk scorecard. Existing RML08 gate remains fail closed. **The assistant cannot impersonate reviewers or sign off on real-world safety.**

The first 3 milestones are Rudy runtime engineering, distinct from Q15 model qualification. Despite successful partial contracts, no model promotion, new main-runtime default, or claimed production approval occurred.

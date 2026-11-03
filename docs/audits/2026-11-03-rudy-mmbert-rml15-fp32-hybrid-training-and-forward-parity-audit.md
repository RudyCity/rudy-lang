# Rudy mmBERT RML15 — Experimental CUDA FP32 LoRA bridge and quality gates

**Date:** 2026-11-03 (Asia/Jakarta)
**Repository:** `G:\project\rudy-lang`, branch `master`; starting HEAD `c1bf019`.
**Disposition:** **RUDY TECHNICAL NO-GO; SENOPATI Q15 MODEL NO-GO**.
No worktrees created; do not reset/stash/stage/commit unrelated dirty work. Cika's frozen model and tokenizer are read-only. Results are local development measurements, not a clean-tree release certificate.

## 1. Reconfirmed 256-token FP32 gap

`python tools/ai/rml12_mmbert_full_forward_parity.py --lengths 256 --out build/rml14-mmbert/current-256-parity-20261103-recheck.json` reported `all_pass=false` and exited 1, as required by the strict numerical gate. Final 22-layer hidden max absolute error **0.0032694339752197266 > 0.001**, against independent PyTorch oracle of the pinned original model. The hidden error grew from layer trace frame 11 `2.95639e-5` to frame 12 `0.0076294`. All 11 classifier head max abs errors were below `1.061e-5`, but head correctness cannot waive failed hidden parity. No tolerance was loosened. No fix to the encoder numerical implementation is claimed.

## 2. FP32 CUDA SDPA backward graph integration (experimental hybrid)

Files created: `src/cuda/rudy_mmbert_sdpa_f32.cu`, `src/ai/native/mmbert_lora_train/src/cuda_sdpa.rs`, and `tools/ai/rml15_cuda_sdpa/`. Modified Rust `math.rs`, `main.rs`, and `src/bin/gradcheck.rs` in the LoRA training crate. Experimental opt-in `RUDY_EXPERIMENTAL_MMBERT_CUDA_SDPA=1` plus absolute DLL `RUDY_MMBERT_CUDA_DLL`; CPU remains the default. Missing DLL produces an error, without silently falling back to CPU.

NVCC 12.6 / MSVC 19.44 Windows CUDA dynamic library built successfully. Binary SHA256 `92119378f91b5bc84f88a03dc167a60cb3cbffbd3e1c7ceda8f4733bc998a9fb`. NumPy independent synthetic input checks of forward and dQ/dK/dV backward:
- 17 tokens, global: output maxabs `2.23517e-8`, gradient rel-L2 `1.23828e-7`.
- 129 tokens, local: output maxabs `2.98023e-8`, gradient rel-L2 `2.78918e-7`.
- 129 tokens, global: output maxabs `3.53903e-8`, gradient rel-L2 `3.10362e-7`.
All three passed frozen FP32 gates (forward maxabs <= 1e-4; gradient rel-L2 <= 1e-3). Evidence `build/rml15-mmbert/cuda-fp32-independent-smoke.json`.

Rust native LoRA training smoke with 1 genuine TRAIN-only sample, identical frozen model/seed/labels, compared CPU default vs CUDA attention forward/backward opt-in:
- Max adapter weights difference `5.275478542898782e-7`.
- Training cross entropy absolute difference `9.5367431640625e-7`.
- Failed DLL loading rejects step, no training output checkpoint.
- Native debug binary SHA256 `113a370063dd5da203982a52161b2935aceb3520046d54f4f5e87e2dccf5f7b7`.
- Evidence `build/rml15-mmbert/gpu-training-step1-evidence.json`.
- Rust offline unit tests 3 + 5 = **8 PASS**, via `cargo test --offline --manifest-path src/ai/native/mmbert_lora_train/Cargo.toml --target-dir build/rml15-mmbert/rust-cargo -q`.

**Scope limitation:** CUDA SDPA forward/backward is invoked from native Rust LoRA training graph, but the frozen 18-layer prefix, much of the final 4-layer math, optimizer and transfers are still CPU-side. Therefore **not GPU-resident end-to-end**, not a production fused/tiled long-context kernel, not 432-step GPU certification, and not a complete device-native autograd graph.

## 3. CUDA memory numbers and attribution

On the 1-step GPU/CPU hybrid training smoke, the CUDA bridge tracked **161,340 bytes** of live allocation through its own cudaMalloc calls. A separate observed `cudaMemGetInfo` **whole-device free-memory delta of 2,097,152 bytes** is global-context-dependent, **not** attributable solely to Rudy. In standalone 129-token tests the bridge tracked 1,387,524 bytes. Nvidia RTX 3070 Ti Laptop has 8192 MiB dedicated memory, WDDM reports GPU process `used_gpu_memory` as `[N/A]`, and overall GPU used was ~1275 MiB at inspection (other processes present). These are **NOT process-attributed peak VRAM**. Full CUDA training peak, driver allocations, allocator reserved, multiple-step residency/timeline and OOM atomic rollback remain unverified. Gate **NO-GO**.

## 4. Linux, full Rudy 232, and independent Q15 gates

The current source contains Linux-target-aware Rust bridge stubs, but a fresh native Ubuntu Rust/Cargo build and final fresh-source **232 suite** certificate must be evidenced separately. Existing prior R8-E31 232 certificates belong to previous binary/source snapshots and **must not** be recycled. Main Rust crate compiled/tested on **Windows**, not Linux, in this audit. Cross-platform Linux CUDA support, compiler/ABI, and sanitizer remain open.

Original pretrained Q15 model SHA256 `cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6`; source and tokenizer must remain immutable. No DEV/TEST or independent human gold was consumed during this work. Independent signed human-gold, reviewer adjudication, blinded risk/safety metrics and legal/provenance review remain **mandatory** for Q15 promotion. AI-silver TRAIN labels never constitute human gold.

## 5. Reproduce (Windows current workspace; ignored build dir)

```cmd
tools\ai\rml15_cuda_sdpa\build_local_windows.bat
python tools/ai/rml15_cuda_sdpa/parity_smoke.py
cargo test --offline --manifest-path src/ai/native/mmbert_lora_train/Cargo.toml --target-dir build/rml15-mmbert/rust-cargo -q
cargo build --offline --manifest-path src/ai/native/mmbert_lora_train/Cargo.toml --target-dir build/rml15-mmbert/rust-cargo
python tools/ai/rml15_cuda_sdpa/training_graph_smoke.py
```

Existing immutable receipt files reject overwrite; for reruns, use separately named isolated build directories or new proof filenames rather than overwrite evidence.

**Conclusion:** Native train-step hybrid CUDA FP32 backward initial integration and independent operator parity **PASS**. The remaining release blockers—256-token hidden parity, per-process GPU memory, full graph GPU residency, Rust Linux, refreshed 232, and separate external Q15 safety certification—remain **NO-GO / PENDING** unless independently verified elsewhere.

# Rudy Lang RML17 — 256-token numerical diagnosis and CUDA failure atomicity

Date: 2026-11-03 (Asia/Jakarta)
Workspace: G:\project\rudy-lang; master; HEAD observed 8d07dac (other concurrent work advanced from c1bf019).
Disposition: **Rudy technical production NO-GO; Q15 model NO-GO.**
No worktree, reset, stash, broad stage, commit, or push. Original pinned Cika model/tokenizer unchanged. Main mmBERT encoder forward.rs was not modified in this iteration.

## 1. Frozen FP32 parity gate

Official FP32 final-hidden max-abs acceptance threshold remains **<=0.001**, unchanged. Original 256-token synthetic challenge error: **0.0032694339752197266 — FAIL**.

Four new scratch-only source-hashed candidates (derived from previous FMA8 + F64 LayerNorm) were independently tested with the pinned PyTorch oracle:
- balanced binary reduction: **0.0013804435729980469** — FAIL at 256;
- sum eight accumulator values in F64: 0.001990795135498047 — FAIL;
- interleaved reduction: 0.0020737648010253906 — FAIL;
- alternate four-pair regrouping: 0.0023124217987060547 — FAIL.

Balanced reduced error versus original by about 57.8%, but its cross-length rerun passed lengths 1,2,8,17,43,64,128,129 and **FAILED 512** with max-abs 0.0040912628173828125. Therefore the balanced variant was not promoted. Immutable receipts: build/rml17-parity/rml17-reduction-order-results.json, balanced-256.json, balanced-otherlengths.json, half64-256.json, interleave-256.json, fma_4pairs-256.json.

## 2. First-divergence diagnostic at layer index 11

A separate non-shipping Rust diagnostic cdylib (SHA256 27f10037bb43285fbc66f27ef1f89983de222b738e0ea8276101472c4e7a309c) exposed stage traces. PyTorch independently replayed layer 11 using the **identical native hidden input** at frame 11 and the official masking/position pipeline:
- attention LayerNorm output max-abs 1.90735e-6;
- pre-RoPE Q/K/V max-abs 4.29153e-6 / 3.33786e-6 / 1.19209e-6;
- attention output before Wo 1.17719e-6, projection Wo 7.74860e-7;
- after-attention residual 1.90735e-6, MLP LayerNorm 1.90735e-6;
- MLP Wo and final layer 11 output both **0.00018310546875**.

The worst row 185/dim 290 has model activation about -550.66. In contrast, normal multi-layer balanced native-vs-oracle output frame12 error is around 0.0053711. With identical layer 11 input, its error is only 0.0001831: small **upstream prefix layers 0–10 accumulation differences** are amplified through this extreme MLP activation. This finding concerns this challenge input, not an accepted parity fix. Receipt: build/rml17-parity/layer11-256-intermediate-diagnostics.json. Repro scripts: tools/ai/rml17_layer11_make_debug_build.py and rml17_layer11_torch_intermediate_diagnostics.py.

**Next technical action:** align numerical reduction/order with independent PyTorch in prefix layers 0–10; compare per-op residual, LayerNorm, GEMM, RoPE and attention; rerun all 1,2,8,17,43,64,128,129,256,512 and unseen sequences. Reject any candidate that regresses 512 or uses fixture-specific bypass.

## 3. CUDA controlled allocation failure and checkpoint recovery

Added a test-only conditional injection compile flag RUDY_MMBERT_TEST_FAULT_INJECTION (CMake default OFF) to the FP32 CUDA shared library. The debug/test DLL honors RUDY_MMBERT_TEST_FAIL_AT_KERNEL_CALL; normal shipped builds compile this path out. Debug DLL SHA256 02eb675e9155fa7d68a22413dcd61b296023cb12ce7c197a5291a1e24757c1a6.

Real TRAIN-only step2 from a pinned/native step1 checkpoint, fault injected at CUDA kernel call #7:
- explicit train exit 2 with CUDA backward error -7;
- **no partial/pending output checkpoint** published;
- source step1 resume checkpoint SHA remained unchanged;
- clean retry completed step2, and second clean replay produced an **identical** checkpoint SHA256 0f5c8e7fef774cce550210f029f33f3f23696ef9294a59d9af9889ec34f2058c; training loss difference 0.

Evidence: build/rml17-fault/rml17-cuda-fault-atomic-recovery.json; runner tools/ai/rml17_cuda_fault_recovery_test.py.

Normal CUDA DLL was independently rebuilt with CMake option OFF; independent FP32 local/global Q/K/V forward/backward synthetic oracle passed **3/3** at 17 and 129 tokens (gradient rel-L2 <=3.10e-7). Normal CUDA rebuild receipt: build/rml17-fault/default-dll-parity-verified.json.

**This is deliberate preallocation failure, not genuine driver OOM.** CPU optimizer remains CPU-side, and entire graph is not GPU-resident. Full GPU optimizer atomicity, real OOM/driver recovery and end-to-end GPU-graph VRAM certification are NOT proven.

## 4. Previously verified contracts — scoped evidence

- Native WSL2 Ubuntu Rust 1.99.1 three crates offline release build and 11/11 unit tests PASS; 1 real TRAIN-only native model/optimizer step PASS, cross-OS adapter B max-abs ~2.94e-7.
- Frozen Linux Rudy C binary SHA256 edb7f9b7bb4bd0a228a3452a0c8b11134fe46b31efa464e1475a2e79ef1222d7 passed 232/232 registered suites in three runs: 222 raw footer, actual BitNet 223 exit0, LFM3 tail 9 exit0. **Not clean-current-HEAD CI**; independent exit code for first 222 not captured. Certificate: docs/audits/2026-11-03-rudy-rml16-linux-232-frozen-binary-verified.json.
- GPU hybrid 36-step PID-specific Windows WDDM Dedicated Usage **sampled** peak 145,915,904 bytes (139.16 MiB), 131 matching samples. True instantaneous full-process GPU peak and 8-GiB full resident training not certified.

## 5. Q15 external human safety evaluation

External fresh blind human gold remains **0 cases, 0 independently signed reviews, 0 registered verified reviewer keys**. Required protocol docs/audits/2026-11-03-rudy-rml16-q15-independent-human-gold-protocol.md defines fresh licensed family-disjoint data, independently verified reviewers, Ed25519 signatures, blind predictions, signed adjudication, and pre-registered risk thresholds. An AI-generated gold sheet or self-review is NOT external human evidence.

**Final gates:** CUDA simulated-failure rollback/retry PASS; strict 256/512 numerical parity FAIL for all new candidates; actual GPU OOM, precise process peak/full-residency, clean current-source certification PENDING; external Q15 gold MISSING. Neither Rudy technical nor Q15 model is approved for production.

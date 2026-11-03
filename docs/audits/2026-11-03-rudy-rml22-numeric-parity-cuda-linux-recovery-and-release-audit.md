# Rudy Lang RML19–RML22 — numerical parity, CUDA Linux support and fail-closed release audit

Date: 2026-11-03, Asia/Jakarta.
Workspace: G:\project\rudy-lang, master. Last observed HEAD: 8d07dac.
Decision: experimental features only. Rudy runtime technical production NO-GO; Q15 model production NO-GO.
Original pinned mmBERT base model/tokenizer are read-only. No new worktree, stash, reset, broad stage, commit, push or model promotion.

## 1. Correctness: first-divergence isolated in full 22-layer encoder

A Rust diagnostic-only build with dynamically selected layer and early exit made independent PyTorch-versus-Rudy stage testing practical without modifying the main encoder. Both 256-token and 512-token synthetic inputs were replayed through layers 0, 5, 9, 10, 11, including LayerNorm, pre-RoPE Q/K/V, attention, Wo projection, residual, MLP and final layer output. The input to each selected layer was intentionally made identical for each oracle/native stage comparison.

Results:
- Length 256, layer 0 max stage abs error 8.5831e-6; layer 5 6.6757e-6; layer 9 1.1444e-5; layer 10 4.7684e-6; layer 11 MLP 1.83105e-4.
- Length 512, layer 0 max stage error 1.04904e-5; layer 5 5.72205e-6; layer 9 9.53674e-6; layer 10 6.19888e-6; layer 11 MLP 3.66211e-4.
- Per-operator upstream differences of only a few ULPs are amplified by unusually high-magnitude activations at layer 11 (around abs 550). This explains why the full pipeline can miss a strict final-hidden absolute threshold, without asserting a logic/attention error that has not been proven.

Evidence: build/rml19-parity/prefix-layer-operator-diagnostics-v1.json (10 independent layer×length cases), and the incremental prefix-progress-v1.jsonl. Diagnostics use a scratch DLL only. Main encoder source src/ai/native/mmbert_safetensors/src/forward.rs was unchanged by these experiments.

## 2. Strict parity ablations: no valid final fix yet

Immutable acceptance threshold: both final hidden-state maxabs and 11-head maxabs <=0.001; no adjustment.
Pinned PyTorch CPU oracle and model hash remain unchanged.

| Candidate | Frozen length 256 | Frozen length 512 | Result |
|---|---:|---:|---|
| Main Rust baseline | 0.003269434 | 0.000929832 | FAIL 256 |
| Balanced FMA8 + F64 norm | 0.001380444 | 0.004091263 | FAIL both |
| Full F64 mathematical-reference operators | 0.001386881 | 0.001798630 | FAIL both |
| Full F64 except FP32 RoPE | 0.001448631 | 0.003606796 | FAIL both |
| Full F64 except FP32 attention | 0.002200603 | 0.001697540 | FAIL both |
| Full F64 except FP32 GELU | 0.001305103 | 0.001762390 | FAIL both |

New held-out synthetic-sequence test (deterministic seed 8112026 + sequence length, not Q15 human gold):
- Main baseline: 256 = 0.000250816 PASS; 512 = 0.001565933 FAIL.
- Full F64 except FP32 GELU: 256 = 0.000115871 PASS; 512 = 0.000990391 PASS, BUT the exact same implementation FAILS both original frozen challenge cases.

Therefore no candidate satisfies the frozen and fresh 256/512 sets at the required threshold. A successful result on a cherry-picked fresh sequence is NOT a release certificate. Alternative source remains in build/rml20-parity and build/rml21-parity only.

The new fail-closed acceptance script tools/ai/rml22_strict_parity_release_gate.py checks the immutable evidence source hashes, exact pinned model SHA, oracle independence, metric consistency and four case obligations. It returns exit code 2 and reports NO_GO for both runtime and Q15 model. Receipt: docs/audits/2026-11-03-rudy-rml22-strict-parity-release-gate.json. No tolerance or data-cutoff modification.

## 3. CUDA Linux support and real retry bug fix

Backend src/ai/native/mmbert_lora_train/src/cuda_sdpa.rs now supports Linux dynamic ABI loading using dlopen/dlsym with absolute path and required symbols. CUDA source src/cuda/rudy_mmbert_sdpa_f32.cu exports portable symbols for Windows/Linux through platform-specific visibility macro.

Important functional fix: previously a missing/invalid CUDA library poisoned a OnceLock that cached the initial error, causing every later call in the SAME process to fail despite fixing the path. Both Windows and Linux now cache only successful library loads with a thread-safe Mutex<Option<handle>>, and permit recovery after configuration or file errors. No silent CPU fallback is introduced.

Regression evidence:
- Linux 4 ABI-shim cases PASS (forward+backward dispatch, reject nonfinite output, missing library, reject relative path). This is a CPU stub simulating the CUDA ABI, not a Linux CUDA kernel proof.
- Linux same-process missing SO then corrected path: PASS (forward/backward).
- Windows same-process missing DLL then corrected absolute path to real compiled CUDA FP32 backend: PASS (forward/backward, finite values, allocated telemetry).
- Windows native LoRA trainer: 12/12 unit tests PASS post-fix.
- Linux WSL Ubuntu offline release build and unit tests all three Rust crates PASS post-fix: tokenizer 1/1, safetensors 2/2, LoRA 12/12 = 15/15.
- Windows CUDA positive 3/3 independent forward and Q/K/V backward tests PASS after portable export change. Normal CUDA DLL has no test-fault injection enabled.

Loader recovery evidence: build/rml22-parity/cuda-loader-recovery-cross-platform-evidence.json.
Linux Rust logs: build/rml22-parity/linux-rust/. Windows Rust log: build/rml22-parity/windows-test.log.
Linux ABI shim source: tools/ai/rml19_linux_cuda_abi_smoke.c; Rust test: tools/ai/rml19_linux_cuda_abi_smoke.rs.
Neither successful ABI simulation nor successful Windows GPU dispatch proves that CUDA kernels actually execute on Linux: Linux CUDA shared object compiler/GPU testing remain future gates.

## 4. Remaining mandatory release gaps

1. Encoder 256 AND 512 strict parity must pass all frozen and fresh datasets simultaneously. Numerical differences persist from CPU linear/reduction behavior and amplified high-magnitude MLP activation. No source variant has been promoted.
2. Whole-graph GPU-resident training, actual driver OOM and rollback, and exact process VRAM peak are not certified. RML16 sampled WDDM PID 139.16 MiB measured hybrid CPU/GPU operation only.
3. Linux C frozen-dirty-snapshot had 232/232 registered suites PASS under RML16, but no clean-current-source full 232 CI certificate has been generated for this later combined workspace. Do not conflate with Linux 15/15 Rust crate tests.
4. Independent Q15 human-gold packet still documents 0 eligible cases, 0 signed independent human reviews and 0 reviewer keys. Independent blinded reviews, license/provenance, safety metrics, signoff and documented release authority remain mandatory. Never generate AI pseudo-human signatures.

Q15 development/evaluation source remains separate from this Rudy native runtime work. No Q15 production approval or safety release is claimed.

## Evidence map

- tools/ai/rml19_dynamic_layer_trace_build.py, rml19_prefix_stage_diagnostics.py
- tools/ai/rml20_f64_reference_ablation.py, rml21_numeric_variant_build.py
- tools/ai/rml22_seeded_numerics_parity.py, rml22_strict_parity_release_gate.py
- tools/ai/rml22_cuda_success_cache_fix.py, rml22_cuda_loader_recovery_evidence.py
- docs/audits/2026-11-03-rudy-rml22-strict-parity-release-gate.json
- build/rml22-parity/seed8112026-baseline-256-512.json and seed8112026-f64f32gelu-256-512.json
- build/rml22-parity/cuda-loader-recovery-cross-platform-evidence.json

Note: several earlier reports predate the final loader fix; the final loader recovery evidence and the final native Rust Linux/Windows unit test logs supersede those partial statuses. This report does not certify reproducibility of a clean tree while numerous parallel workspace changes remain untracked/uncommitted.

# Rudy Lang RML18 — CUDA FP32 fail-closed and parity investigation

Date: 2026-11-03 Asia/Jakarta. Workspace: G:\project\rudy-lang, master, observed HEAD 8d07dac. Production decision: Rudy NO-GO, Q15 NO-GO.

## Changes
- src/cuda/rudy_mmbert_sdpa_f32.cu: reject invalid masks, fully masked attention, nonfinite QKV and backward upstream dOut before GPU allocation; preserve caller output and telemetry on invalid input. Distinguish cudaMalloc error (-3) from other device error (-2) and invalid input (-1). No OOM certification claimed.
- src/ai/native/mmbert_lora_train/src/cuda_sdpa.rs: matching fail-closed Rust input checks; added two test functions run by both Rust binary test targets.
- Test-only failure hook remains disabled by default in ordinary CUDA build. No silent GPU fallback.

## Verified
- Direct CUDA C ABI invalid/valid test: 8/8 PASS. Sentinel buffers and telemetry remain unchanged on invalid input; valid forward and backward work after rejection. Receipt: build/rml18-parity/cuda-negative-api-evidence.json.
- Rust LoRA unit tests: Windows 12/12 PASS; WSL Ubuntu Linux 12/12 PASS. Previously tokenizer 1/1 and safetensors 2/2 Linux passed in RML16; this iteration did not repeat these other crates.
- New normal CUDA DLL: SHA256 7240a646c05e5b8cdb61e0558ae6bb030fb191151439d586794dbe65adf72e54; independent global/local FP32 attention 3/3 PASS for length 17/129, output maxabs <=3.54e-8 and QKV grad rel L2 <=3.16e-7. Receipt: build/rml18-parity/cuda-normal-forward-backward-positive.json.

## Strict encoder parity unresolved
FP32 final hidden threshold remains <=0.001 without exception. Replaying balanced candidate with single-threaded PyTorch CPU oracle reproduced the same two numerical failures: length256 0.0013804435729980469 and length512 0.0040912628173828125. Receipt: build/rml18-parity/oracle-t1-balanced-256-512.json.

Experimental independent OpenBLAS (not PyTorch, not shipped as Rudy runtime) GEMM variant failed both: length256 0.0029022693634033203; length512 0.00331878662109375. Receipt: build/rml18-parity/blas-256-512-v1.json. Scratch build script: tools/ai/rml18_openblas_ablation.py, output build/rml18-parity/openblas and target-openblas. These failed variants were NOT merged into main mmBERT encoder source.

The RML17 stage-localization result remains significant: matching the native input at layer11 produces maxabs 0.0001831 in layer output, while original forward has multi-millith accuracy loss from accumulating prefix differences in layers0-10 amplified by unusual high-magnitude MLP activations. More independent per-operator prefix debugging and fresh-sequence verification are required.

## Evidence limits
RML17 forced error at kernel call7 was a preallocation test fault, not driver OOM. RML16 Windows WDDM PID sampled 139.16 MiB on a CPU/GPU hybrid training run; it is not an instantaneous whole-process peak or proof of full GPU graph residency. RML16 232/232 Linux suites passed across three processes on a frozen dirty-snapshot C binary, not current clean-source CI. Q15 lacks independent blinded signed human gold and safety/legal approval.

## Remaining release gates
1. Fix strict 256 AND 512 full-encoder hidden-state parity with pinned independent torch oracle, full lengths and unrelated held-out sequences. Do not relax threshold.
2. Complete real device OOM failure recovery and full-graph process peak VRAM measurement including resident CUDA optimizer.
3. Rebuild clean source snapshot and capture complete Windows/Linux Rust + C 232/232 with independent process statuses.
4. Require actual third-party Q15 human reviewers, licensed family-separated data, signed blinded verdicts, safety metrics and manual signoff. Never fabricate human-gold.

No worktree, reset, stash, commit, push, model promotion, or human-review forgery in this iteration.

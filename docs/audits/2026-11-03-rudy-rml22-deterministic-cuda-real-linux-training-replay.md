# Rudy Lang RML22 — deterministic CUDA FP32 and real Linux GPU training audit

Date: 2026-11-03 Asia/Jakarta.
Workspace: G:\project\rudy-lang, branch master, observed HEAD 8d07dac, shared dirty working directory.
Release decision: **Rudy runtime NO-GO; Senopati Q15 model NO-GO.**

## Defect found and fixed

The former CUDA backward used atomicAdd for K/V gradients. Repeated accumulation could change addition order across GPU threads, producing non-bit-identical TRAIN checkpoints on replay.

Before the correction, an actual native Linux CUDA 12-step training run and a 1+11 resumed run had loss difference 2.8312206268310547e-6 and different final SHA256. After correction, the same verification produced **zero loss difference and identical checkpoint bytes**:

2c56d57eeec55b159b49c802e010c52e29b80461394e22fd9ef4c9405613360f

The final LoRA checkpoint covers 12 TRAIN-only steps, 73,728 trainable parameters, frozen original mmBERT and tokenizer, four last-layer LoRA modules, CPU AdamW and FP32 CUDA attention forward/backward. The model data remained read-only. This validates the tested 12-step replay, not all possible schedules, devices, or 432-step training.

## Corrective implementation

- src/cuda/rudy_mmbert_sdpa_f32.cu: replaced nondeterministic atomic K/V gradient scatter with two kernels. First kernel computes probability P and score gradient dS in bounded [head,query,key] scratch; second kernel assigns exclusive ownership of dQ, dK, dV for each (token,head) to one thread and reduces in fixed token order. No atomicAdd remains in the two-pass backward. Existing fail-closed CUDA input validation and distinct allocation-error code are preserved.
- tools/ai/rml21_cuda_nvrtc_linux_host.cpp: experimental Linux CUDA Driver API/NVRTC integration launching both kernels and cleaning temporary GPU allocations. The dynamic Rust Linux loader in src/ai/native/mmbert_lora_train/src/cuda_sdpa.rs remains the common host ABI.
- tools/ai/rml21_generate_nvrtc_device_source.py: generates source version v4 from canonical kernel without altering the device math. Device source SHA256 478b3baf3f36c3bb3f5a79d6f762781c980965994a2b57a55f375b3f142e94f4.
- tools/ai/rml22_build_linux_cuda_nvrtc.sh: WSL build using pinned CUDA 12.6 wheels extracted without system installation, canonical source SHA check and collision-protected artifact output. Saved Linux shared library SHA256 6ec3359617206172de7c34043254b9667f9888839ea27ea6b4e57186951d064f. Rebuild twice yielded identical output. A separate tested /tmp build used the same canonical math and host ABI but a distinct rpath.
- Windows CUDA DLL SHA256 ab069187108d261a4af5184b79cd165dbe3420d21d7f9ae26ca5c02d5d8d1bab; canonical CUDA source SHA256 0faf40665e905130c13b0a041d63cfea61e471517011ee57f272a996165171a3.

## Independent operator verification on a real GPU

Hardware: NVIDIA RTX 3070 Ti Laptop, 8192 MiB VRAM, WSL Ubuntu, Rust 1.99.1, NVRTC 12.6.85 and CUDA runtime headers 12.6.77. No Python/PyTorch was used as the model training runtime. NumPy was used only to create synthetic data and independently compare CUDA outputs.

Actual Linux CUDA FP32 forward/backward passed 3/3 synthetic 17/129-token local/global oracle cases; Windows passed 3/3 corresponding cases.

Additional Linux GPU long-context cases (all four **PASS**):

| Length | Attention | Forward maxabs | Gradient relative L2 |
|---|---|---|---|
| 256 | Global | 2.9802322387695312e-8 | 3.789406591199261e-7 |
| 256 | Local | 4.470348358154297e-8 | 2.447859009077527e-7 |
| 512 | Global | 3.166496753692627e-8 | 5.648363512532853e-7 |
| 512 | Local | 4.0978193283081055e-8 | 2.7017008129333896e-7 |

Masking included multiple masked keys. Operator acceptance thresholds: forward maxabs <=1e-4, backward relative L2 <=1e-3. Operator n512 directly owned CUDA allocation peak 18,089,984 bytes, or about 17.25 MiB; this is **not** complete GPU process peak or full model memory.

The persisted reproducibly built Linux shared library was separately smoke-tested on a 17-token global case; its forward and gradient binary files were byte-identical to the previously verified CUDA implementation.

Receipts:
- build/rml22-parity/windows-deterministic-fp32-operator.json
- build/rml22-parity/linux-real-gpu/rml22-linux-real-cuda-fp32-deterministic-parity.json
- build/rml22-parity/linux-long-sdpa/rml22-real-linux-cuda-256-512-operator-parity.json

## Real LoRA training and cross-OS checks

- Model SHA256 cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6; tokenizer SHA256 1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a.
- Q15 432-row AI-silver TRAIN corpus was used for 1-step and 12-step tests, without DEV/TEST leakage.
- Linux CUDA FP32 attention + native Rust LoRA full 22-layer hybrid training 12 steps finished successfully: accumulated CE 53.100403689; directly owned CUDA allocation peak 596,344 bytes.
- Full 12-step process checkpoint and step 1 then resume 11 checkpoint had identical SHA256 2c56d57eeec55b159b49c802e010c52e29b80461394e22fd9ef4c9405613360f.
- Windows CUDA one-step versus Linux CUDA one-step maximum LoRA B absolute error 9.670475265011191e-7, CE difference -2.086162567138672e-6 (Windows minus Linux).
- Windows and WSL Linux native Rust LoRA suite each 12/12 PASS against the observed current source.

Receipt: build/rml22-parity/rml22-windows-linux-native-gpu-replay-evidence.json. Reproduction script: tools/ai/rml22_gpu_crossplatform_replay_evidence.py.

## Clear limits and remaining release gates

1. Full 22-layer mmBERT FP32 final-hidden strict parity **still FAILS at 256 tokens**: original 256 maxabs 0.0032694339752197266 vs fixed acceptance <=0.001. Original 512 baseline 0.0009298324584960938 passed, but candidate F64/GELU numeric ablations regressed other lengths. No full encoder candidate has passed frozen and unseen 256/512 simultaneously. **CUDA operator 256/512 parity does not substitute for full encoder parity.**
2. Hybrid SDPA GPU training is not whole-graph resident: prefix/LayerNorm/GEMM/RoPE/optimizer still partly CPU. Actual instantaneous process VRAM peak, full-model GPU budget, and genuine driver OOM/rollback are not certified.
3. Full 432-step GPU training and bit-identical replay not yet tested. This audit proves precisely the documented 12 steps and independent three/four operator cases.
4. The RML16 Linux 232/232 regression certificate was for a frozen dirty C binary; it is not a new clean current-source CI certificate for RML22.
5. Q15 independent licensed/blinded human-gold, external reviewer identity, signed adjudication, safety scorecard and manual sign-off remain unavailable. No fake human approval is permitted.
6. The Linux NVRTC path is research-only: per-process runtime JIT, CUDA device 0, compute_86 target and host copies. It needs dynamic architecture targeting, robust artifact pinning and GPU profiling before production.

No worktree was created, and no reset/stash, broad git staging, commit, push or model promotion was performed during this work.

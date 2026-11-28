# Rudy mmBERT native — M4 transactional AdamW, M5 CUDA admission and M6 audit

**Date:** 2026-11-03, Asia/Jakarta  
**Workspace:** `<REPO>`  
**Branch/HEAD:** `master` / `c1bf019` (observed; concurrent agents may change it)  
**Release decision:** **TECHNICAL NO-GO / Q15 MODEL NO-GO**  
**Worktree policy:** none created; all changes made in the same workspace; no reset/stash/commit/push; 48 previously modified tracked files preserved.

## Independent, reproducible achievements

1. **Native Q15 LoRA completed one TRAIN epoch:** 432/432 unique preregistered TRAIN rows, 73,728 LoRA parameters in 16 A/B tensors for attention Wqkv/Wo layers 18–21. The original model is SHA-pinned read-only. Native tokenizer → 22-layer encoder (18 frozen, 4 LoRA) → three SunGuard cross-entropy heads → analytic backward → AdamW. DEV/TEST and human gold were not consumed.
2. **Full deterministic replay:** one-process 432-step training SHA **equals** interrupted 12-segment training SHA `5cda555efaddfbd691e087158f99d7f57a7175399a436a89b3e7bfbc6f0d4653`. Evidence `build/rml14-mmbert/full-432-resume-parity-20261103.json`.
3. **PyTorch gradient parity:** three real TRAIN samples of sequence lengths **15, 43, 50**, 16 tensors / 73,728 F32 elements each, max relative L2 respectively `4.14637e-6`, `3.05459e-6`, and `5.83991e-6`; loss abs errors below `6e-6`. Evidence uses the verified immutable receipts `build/rml12-mmbert/native-grad-row-index{1,2,27}-torch-parity-verified.json`, **not** the old row2 receipt that was overwritten by an early harness bug.
4. **Native PEFT export:** standalone Rust exporter wrote `build/rml12-mmbert/lora-step432.peft.safetensors` (16 standard PEFT F32 tensors, 73,728 values, exact parity to native checkpoint). SHA: `d61450aaba692e57c1eaf6a72bf9a0b590442b94e5ae373c0a8a173f836ce6ce`.
5. **Transactional AdamW added:** `src/ai/native/mmbert_lora_train/src/main.rs` now stages all eight adapter updates in a cloned state and publishes only after all updates/moments are finite. Malformed step and injected NaN in the final Wo adapter leave **all prior adapters bytewise unchanged in memory**. Rust binary unit test: **5/5 PASS** including two transaction tests. Independent re-execution produces checkpoints identical to pre-change baselines at **step 2** (`4a37562e600a66ee1b121df6f34f149b1f786944cdf986d42840e7d8c3069f83`) and **step 72** (`250cdfdb028c3c8a8102ee2421d0270cf8a88d7d78e20354d07156e2c89ee94f`). These checks verify failure atomicity for the in-memory **CPU** optimizer, **not** the GPU training allocator.
6. **CUDA bounded admission and buffer recovery:** `tests/rml11_mmbert_cuda_oom_recovery_test.cu` + isolated CUDA CMake test. Actual allocation **64 MiB**, 64 MiB + 1 byte request rejected **before** cudaMalloc by test-controlled budget, previously live buffer reused by a GPU kernel, and whole-device free memory restored to observed baseline after cleanup. CUDA isolated CTest: **2/2 PASS**, including F64 SDPA Q/K/V gradient reference. GPU 8 GiB RTX 3070 Ti Laptop; `cudaMemGetInfo` total `8,589,410,304` bytes in this run. Evidence `build/rml14-mmbert/atomic-optimizer-cuda-budget-evidence-20261103.json`, SHA `cf6db01290f573ae3f47168c8602f6fd3f3f8d03be7b9736904ed83f233e16cd`.
7. **Regression matrix:** Rust tokenizer, safetensors model loader, LoRA trainer, differential backward plus C tokenizer FFI, C text pipeline, CPU SDPA, and CUDA SDPA/admission CTest: **8 of 8 test groups PASS**. Existing Linux WSL strict GCC C11 F64 SDPA `-Wall -Wextra -Werror` also PASS. Rust runtime WSL compilation is unverified because WSL `Ubuntu` has GCC but no Rust/Cargo.
8. **Release gate:** `build/rml14-mmbert/partial-technical-evidence-full432-20261103.json` and `build/rml14-mmbert/release-gate-full432-replay-20261103.json` correctly remain **NO-GO** despite the full 432 replay. No fabricated human gold or manual approval.

## Important failed experiments (not merged)

- M3 dynamic full 22-layer native CPU FP32 oracle parity **fails at 256 tokens**, baseline max absolute hidden error `0.0032694339752197266` vs fixed preregistered bound `0.001`. Test lengths 1, 2, 8, 17, 43, 64, 128, 129, and 512 previously passed on their respective baseline; **256 remains a real release blocker**.
- Development-only F64 LayerNorm variant in ignored `build/rml12-mmbert/isolated-numerics-f64-layernorm/`: errors 256 `0.00277138`, 512 `0.00352764` — **FAIL**.
- Development-only OpenBLAS GEMM variant in ignored `build/rml12-mmbert/isolated-numerics-openblas/`: errors 256 `0.00355911`, 512 `0.00295162` — **FAIL**. A local NumPy-distributed OpenBLAS DLL was loaded **only in this temporary diagnostic variant**; no Python/OpenBLAS runtime dependency was added to shipped Rudy code.
- Earlier driver-level test revealed `cudaMalloc` can succeed on allocations larger than physical VRAM under this Windows driver/paging environment. Therefore oversize `cudaMalloc` was **not** accepted as a reliable OOM test. Safe budget-admission test has replaced it and is explicitly NOT certified as a driver OOM / optimizer rollback.

## Outstanding M0–M6 production gates

- M3 numerical parity for 256-token pathological input, without loosening `1e-3`; validate additional full-length real sequences and padding patterns.
- Native fused CUDA FP32 SDPA backward and integration with Rudy train graph: existing CUDA **F64 reference** is separate from real LoRA CPU training.
- Full **8 GiB process peak VRAM** measurement under actual end-to-end CUDA training, GPU OOM failure atomicity with restart/recovery; the budget-admission test does not fulfill either.
- Rust/Linux native tokenizer, model loader and trainer cross-platform build + replay certification.
- Fresh current-source **232 Rudy C test suites**, coverage/ASan, and packaging in mainstream Rudy public API; older independent core 232 certificates are not substituted for this current mmBERT-integrated build.
- Q15 safety release: independent signed human gold, independently evaluated safety metrics, source licensing review and manual signoff remain pending. AI-silver TRAIN data alone cannot authorize release.

## New code and receipts this iteration

- `tests/rml11_mmbert_cuda_oom_recovery_test.cu` (bounded GPU budget diagnostic; filename reflects historical initial intent)
- `tools/ai/rml11_cuda_sdpa/CMakeLists.txt` (isolated CUDA test target)
- `src/ai/native/mmbert_lora_train/src/main.rs` (staged/atomic optimizer and two injected-failure tests)
- `tools/ai/rml14_mmbert_atomic_gpu_budget_audit.py`
- `build/rml14-mmbert/atomic-optimizer-cuda-budget-evidence-20261103.json`
- `build/rml12-mmbert/lora-transactional-step{2,72}.json`

**Disposition:** the native CPU TRAIN pipeline and checkpoint replay are working with strong gradient parity, but technical and model release gates remain **NO-GO**. Keep all frozen Cika model/tokenizer assets immutable. Do not push or promote until the remaining gates close.

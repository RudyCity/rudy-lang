# Rudy Edge AI: GGUF hybrid offload and mmap/lazy weights

This is an experimental implementation for direct GGUF (`rudy run-model` and `rudy model bench`) using llama.cpp. It does not convert the model. Limitations below are operational guarantees, not promises.

## Supported memory tiers

- **GPU VRAM:** llama.cpp n_gpu_layers chooses whole transformer layers to reside on GPU; selection can be automatic from measured NVIDIA NVML free VRAM. Reduces CPU memory usage but not all allocations.
- **CPU RAM:** remaining layers execute on CPU, with memory mapped GGUF weights where supported. Windows/Linux report physical RAM available.
- **SSD/NVMe-backed model files:** OS mmap page faults provide file-backed access; matching current llama.cpp additionally honors lazy row loading only for architecture-designated tensors. mmap does NOT ensure physical disk I/O on each inference if the OS cache is hot.
- **Bounded load fallback:** automatic batch shrinks, then automatic context and GPU layers; explicit user context/GPU layer selections remain unchanged. A native assert during OOM cannot always be recovered.

## Reproducible build: ABI-matched llama.cpp

Do not overwrite `third_party/llama_bin/` (legacy precompiled CUDA DLL has a different model-parameter ABI). Select a compatible DLL through the per-process `RUDY_LLAMA_DLL` environment variable. The value must be an **absolute path** (Windows drive/UNC, POSIX `/`). A relative or empty value is ignored with one stderr warning, `[rudy/edge] ignoring RUDY_LLAMA_DLL=<value> (empty or not an absolute path)`, and the beside-executable search then runs exactly as if the variable were unset - a relative value never selects the tiered or Q8 KV ABI.

**Matching CUDA backend (Windows, Visual Studio 2022 BuildTools, CUDA 12.6, Ninja):**

```powershell
cmd.exe /c 'tools\dev\build_llama_edge_cuda.cmd'
$env:RUDY_LLAMA_DLL = (Resolve-Path 'build\llama-edge-cuda-ninja\bin\llama.dll').Path
./build/Release/rudy.exe model bench models/qwen2.5-0.5b-instruct-q4_k_m.gguf --tiered --ram-budget 2 --vram-budget 1.2 --ctx 1024 --max-tokens 32 --iterations 2
```

**Matching CPU-only backend:**

```powershell
cmake -S third_party/llama.cpp -B build/llama-edge-cpu -G 'Visual Studio 17 2022' -A x64 -DGGML_CUDA=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=OFF
cmake --build build/llama-edge-cpu --config Release --target llama
$env:RUDY_LLAMA_DLL = (Resolve-Path 'build\llama-edge-cpu\bin\Release\llama.dll').Path
./build/Release/rudy.exe run-model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --tiered --gpu-layers 0 --ctx auto --max-tokens 8
```

Without the explicit matching DLL, `--tiered` fails safely instead of passing the wrong struct layout. Ordinary inference keeps using the shipping backend. Auto-tiering falls back to ordinary mmap when no compatible DLL is specified, and a relative or empty `RUDY_LLAMA_DLL` counts as unspecified.

## Budget and true memory-limit testing

- `--ram-budget N` and `--vram-budget N` affect **planning only**; neither is a real OS allocation quota or GPU driver hard limit.
- A Windows Job Object test harness starts Rudy suspended, installs an enforced committed-process memory ceiling and then resumes it; this protects against the race of assigning an already-running process.
- Windows preflight checks a real Job Object memory ceiling and refuses limits below a 256 MiB minimum safety guard before GGML can abort. This is a guardrail, **not** a proof that a given model will fit at 256 MiB.
- Committed memory excludes mapped-file pages counted in working-set/RSS. A job limit is NOT equivalent to having physically little RAM, nor does it bound the OS file cache or GPU VRAM.

```powershell
python tools/dev/verify_edge_job_limit.py --limit-mib 768
python tools/dev/verify_edge_ai.py --run-real --windows-job
```

## Measured on test machine, 2026-10-27

GPU: NVIDIA RTX 3070 Ti Laptop 8 GiB. GGUF: Qwen2.5-0.5B Q4_K_M, context 1024, 2 passes, 32 token cap, matching new CUDA backend.

| GPU layers | Measured inference throughput | Status |
| --- | ---: | --- |
| 0 / 24 | 5.2 tok/s | CPU with tiered mmap |
| 12 / 24 | 8.4 tok/s | Mixed CPU + GPU |
| 24 / 24 | 25.6 tok/s | GPU-heavy |

The measurements are single experiments, not statistically powered benchmarks. GPU utilization can be inferred partly from allocation effects; the literal number of GPU-resident layers has not been independently enumerated from the driver. Native row-lazy tensors depend on the architecture and were not counted independently. The legacy CUDA DLL can perform differently and is intentionally preserved.

With the **actual OS** 768 MiB process commit limit on the CPU-only matching backend, 0.5B inferred correctly (peak working set approximately 490 MiB, peak committed memory approximately 192 MiB). At 256 MiB hard process limit, actual Qwen0.5B infer succeeded (peak committed memory about 191.8 MiB). At 128 MiB hard limit the engine now refuses prior to native allocation, rather than crashing. These tests use a PC with more physical RAM.

## 32B–70B readiness and outstanding requirements

- The available local GGUF is only Qwen2.5-0.5B (~469 MB). A Qwen2.5-32B IQ2_XXS GGUF is about 9 GB and Q2_K about 12.3 GB; 70B options are significantly larger. Real weights are necessary for full inference testing.
- The verified 32B file-range probe succeeded for the first 1 MiB, but observed transfer rate was about 0.49 MB/s, so a multi-gigabyte benchmark download is not practical in the current execution.
- A full 32B/70B certification requires downloading real licensed weights, validating the architecture/backend, monitoring physical working-set and NVMe page reads, testing startup and multiple-token decode under realistic RAM caps, and reporting any severe paging/performance issues.
- Present tiering is **static at load time** for GPU/CPU; dynamic tensor eviction/re-offload across GPU↔RAM and a portable NVMe prefetch scheduler are not implemented.
- Quantized KV cache and architecture-specific controls still need follow-up verification. This implementation does not promise 70B on low-memory laptops.

- We also fetched **only the first 1 MiB of authentic GGUF headers** for Qwen2.5-32B IQ2_XXS and Llama-3.3-70B IQ2_XXS. The parser reported:
  - 32B: GGUF v3 `qwen2`, 64 blocks, embedding 5120, 40 attention heads, 8 KV heads, 771 declared tensors.
  - 70B: GGUF v3 `llama`, 80 blocks, embedding 8192, 64 attention heads, 8 KV heads, 724 declared tensors.
- Published complete-file sizes (not locally downloaded) were 9.03 decimal GB (32B) and 19.10 decimal GB (70B). With illustrative available RAM 8 GiB and VRAM 6 GiB, the 70B weights **alone** exceed the combined 14 GiB capacity. This is a sizing/probing result only.
- Metadata parsing and estimate scripts, with NO claimed inference:

```powershell
python tools/dev/inspect_large_gguf_header.py build/edge-32b-probe.bin --declared-size-gb 9.03 --ram-gib 8 --vram-gib 6 --ctx 1024
python tools/dev/inspect_large_gguf_header.py build/edge-70b-probe.bin --declared-size-gb 19.1 --ram-gib 8 --vram-gib 6 --ctx 1024
python tools/dev/verify_edge_ai.py --cuda-tiered --windows-job
```

Do not infer functional 32B/70B support from a header sample, file size, or memory estimate. Actual tensor loading and multi-token autoregressive decoding on real weights are mandatory for certification.
## Adaptive rebalancing between independent inference passes

`--adapt-tiers` is available for `rudy model bench` with auto GPU layer selection. It releases the previous model/context, re-measures free VRAM/RAM, recalculates GPU layers/context/batch and loads another model. It **does not migrate weights while one token is decoding**. The KV cache/previous generation is not preserved.

```powershell
$env:RUDY_LLAMA_DLL = (Resolve-Path 'build\llama-edge-cuda-ninja\bin\llama.dll').Path
./build/Release/rudy.exe model bench models/qwen2.5-0.5b-instruct-q4_k_m.gguf --tiered --adapt-tiers --vram-budget 1.2 --next-pass-vram 0 --ctx 512 --iterations 2 --max-tokens 8
python tools/dev/verify_edge_ai.py --run-real --cuda-tiered --adaptive-passes --windows-job
```

`--next-pass-vram` modifies the **planning cap** of subsequent passes. It is not an OS-enforced VRAM limit. In two live experiments, the native model was reloaded from **13 → 0 GPU layers** and back from **0 → 13 GPU layers** within each process. Native model reload overhead measured approximately 4.1 seconds; this is not zero-cost tensor eviction.

## HDD vs NVMe-backed mmap

Workspace/model G: is an external USB HDD. The NVMe Samsung SSD is C:. On one A/B of the identical 491,400,032-byte Qwen model, G: loaded in 0.82 s (1.49 s wall) and temporary C: copy loaded in 0.41 s (1.12 s wall). Both decoded 12 tokens. The Windows file cache was not controlled, so these are illustrative results, not verified cold-disk throughputs. Rudy additionally reports **process logical read MiB** and **combined soft/hard page faults**; neither equals physical NVMe bytes.

```powershell
python tools/dev/verify_edge_disk_ab.py
```

## Strict full-model 32B/70B certification

The current workspace has **only 1-MiB GGUF header probes**, not 32B/70B weights. The PC has approximately **31.19 GiB physical RAM**, so a 768-MiB Job Object or `--ram-budget` cannot count as actual small-RAM hardware. At about 0.5–0.7 MiB/s observed transfer, obtaining 9 GB and 19.1 GB models takes far longer than this session.

`tools/dev/certify_large_gguf.py` rejects truncated weights, validates complete GGUF tensor offsets and architectures, optionally checks publisher SHA256, runs real autoregressive inference, and writes JSON results. It certifies an actual small-RAM device only when measured physical RAM meets the requested ceiling. Header-only tests correctly produced `NOT_CERTIFIED` at `build/reports/edge-cert-32b-header-only.json` and `build/reports/edge-cert-70b-header-only.json`.

```powershell
python tools/dev/certify_large_gguf.py --family 32B --model path/to/complete-32b.gguf --device-ram-ceiling-gib 8
python tools/dev/certify_large_gguf.py --family 70B --model path/to/complete-70b.gguf --device-ram-ceiling-gib 8
```

To fetch genuine weights later, the downloader uses immutable Hugging Face repository revisions, validates file size and free storage, and can run strict certification immediately after an explicitly authorized download. **Dry run is the default; no large file was downloaded during this session.**

```powershell
python tools/dev/download_and_certify_large_gguf.py --family 32B
python tools/dev/download_and_certify_large_gguf.py --family 70B
# This command explicitly requests the large file transfer:
python tools/dev/download_and_certify_large_gguf.py --family 32B --download --test-once-downloaded
python tools/dev/download_and_certify_large_gguf.py --family 70B --download --test-once-downloaded
```

Verified publisher file sizes were 9,028,250,496 bytes for 32B IQ2_XXS and 19,097,390,048 bytes for 70B IQ2_XXS. The NVMe SSD C: currently has about 15 GiB free: one 32B file can fit, but not 70B. G: is an external HDD with about 103 GiB free.

Full 32B/70B inference and true low-physical-RAM certification remain **not verified**. Fine-grained per-layer weight eviction and prefetch control over physical NVMe reads remain separate backend projects; mmap, pass-boundary rebuilds, and token-boundary model reloads must not be conflated with an application-managed three-tier tensor scheduler.

## Experimental token-boundary GPU/CPU migration inside one generation

The new `--migrate-at-token N` + `--migrate-to-gpu-layers M` options cause **a real native model reload after token N has been decoded**, checkpointing decoder state with llama.cpp `llama_state_get_data` and restoring with `llama_state_set_data`. The final decoded token is replayed after the restore to rebuild valid next-token logits. Accepted output tokens are replayed into a fresh sampler chain to recover repetition-penalty history, but the sampler RNG and grammar-state are not fully serializable. Grammar-mode inference is therefore excluded from this experimental migration. It only runs with an explicitly ABI-matched `RUDY_LLAMA_DLL` and `--tiered`.

```powershell
$env:RUDY_LLAMA_DLL = (Resolve-Path 'build\llama-edge-cuda-ninja\bin\llama.dll').Path
./build/Release/rudy.exe run-model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --tiered --gpu-layers 12 --ctx 512 --max-tokens 12 --migrate-at-token 1 --migrate-to-gpu-layers 0 --prompt 'Why is clean water important?'
./build/Release/rudy.exe run-model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --tiered --gpu-layers 0 --ctx 512 --max-tokens 12 --migrate-at-token 1 --migrate-to-gpu-layers 12 --prompt 'Why is clean water important?'
python tools/dev/verify_edge_ai.py --token-migration
```

The state snapshot is currently capped at **256 MiB** to avoid an uncontrolled OOM during a resource-pressure event. A large-model KV state beyond that cap causes a controlled error before the old model is released; do not claim the checkpoint feature is 70B-ready. Model reload is costly (multi-second), and results need not match a no-migration sampling run token-for-token.

### Actual VRAM-pressure policy

With `--migrate-vram-pressure-mib N`, Rudy samples **actual NVIDIA NVML free VRAM** after the first token and then every 8 tokens, and if it falls below the specified threshold, it checkpoints and moves the remaining decode to CPU/mmap. It will not perform the migration if the threshold is not crossed. It is an **opt-in fallback**, not proof of memory recovery after CUDA has already failed or an implementation of fine-grained per-layer GPU eviction.

```powershell
# Deliberately high threshold to test the fallback, not an OOM stress result:
./build/Release/rudy.exe run-model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --tiered --gpu-layers 12 --ctx 512 --max-tokens 12 --migrate-vram-pressure-mib 8192
python tools/dev/verify_edge_ai.py --pressure-migration
```

Both fixed migration directions (12→0 and 0→12 layers) and positive/negative threshold cases passed on Qwen2.5-0.5B using real autoregressive generation. The original GGUF on the external USB HDD remains memory mapped for CPU weights. **Per-layer/on-demand application-managed GPU↔RAM↔NVMe eviction has not been implemented**; the OS controls mapped-file page residency and actual physical disk reads.

### Quantized K/V cache for constrained devices

`--kv-cache q8_0` passes native Q8_0 precision for **both K and V** cache buffers to the ABI-matched llama.cpp runtime, with default `f16`. This does not quantize the original model weights. Q8 currently requires explicitly setting `RUDY_LLAMA_DLL` to a compatible build as an absolute path; model/architecture support is not universal.

```powershell
$env:RUDY_LLAMA_DLL = (Resolve-Path 'build\llama-edge-cuda-ninja\bin\llama.dll').Path
./build/Release/rudy.exe run-model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --tiered --gpu-layers 12 --kv-cache q8_0 --migrate-at-token 1 --migrate-to-gpu-layers 0 --ctx 512 --max-tokens 8
python tools/dev/verify_edge_ai.py --kv-cache-q8
```

In two native checkpoints of the same prompt/context after token 1, state size was **172,801 bytes (F16)** versus **92,161 bytes (Q8_0)**; both restored and generated real output. The state snapshot is not the total RAM/VRAM footprint. Context cache identity includes native KV precision to prevent F16/Q8 mismatches.

## Regression commands

```powershell
cmake --build build --config Release --target rudy rudy_test -- /m:1 /v:minimal
python tools/dev/verify_edge_ai.py --run-real --windows-job
./build/Release/rudy_test.exe --filter=testOnnxEngineSubsystem
git diff --check
```
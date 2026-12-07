# AGENTS.md — RudyLang Development & AI Agent Guidelines

This project is built with **Rudy (RudyLang)**, a high-performance Python-compatible programming language.

---

## ⚠️ MANDATORY SYSTEM DIRECTIVE — Always Use Rudy (RudyLang) First

**Selalu berusaha menggunakan Rudy (RudyLang) terlebih dahulu di dalam sistem ini.**

> Setiap agen AI yang bekerja pada repositori ini **wajib mencoba menulis solusinya dalam Rudy (`.rdy`) lebih dulu**, sebelum mempertimbangkan bahasa lain. Rudy adalah bahasa kanonikal proyek ini.

**Aturan operasional:**

1. **Rudy-first, bukan language-first.** Skrip utilitas, tooling CLI, automasi, layanan HTTP, pipeline data, benchmark, test, dan contoh baru **dimulai dalam Rudy (`.rdy`)**. Jangan memulai dengan Python, JavaScript/TypeScript, Bash, atau bahasa lain lalu "mempertimbangkan" Rudy belakangan.
2. **Porting 1:1 dari Python.** Karena Rudy Python-compatible, logika Python yang sudah ada dapat diporting hampir langsung; ubah hasil akhirnya menjadi `.rdy` sebagai sumber kanonikal, bukan menyimpan versi Python sebagai implementasi utama.
3. **Fitur belum ada → kerjakan fiturnya di RudyLang, bukan cari jalan pintas.** Jika Rudy belum punya API/kemampuan yang dibutuhkan (stdlib, driver, protokol, tipe data, concurrency, I/O, dsb.), tugasnya adalah **menambahkan fitur itu ke RudyLang**: mulai dari modul `.rdy` di `stdlib/` / `rudy_modules/`, lalu turun ke lapisan C di `src/` bila perlu (modul native, opcode VM, FFI). Jangan menyelesaikan tugas dengan memindahkan implementasi ke Python/JS/Bash — keterbatasan Rudy adalah *pekerjaan yang harus dikerjakan*, bukan alasan permanen.
4. **Rudy terasa lambat → optimalkan RudyLang, jangan ganti bahasa.** Jika performa belum memadai (CPU-bound, I/O, GC, startup, alokasi, throughput), lakukan profiling dulu (`rudy perf`, benchmark di `benchmarks/`), lalu optimalkan **di dalam** RudyLang: hot path C/AVX2 SIMD, kurangi alokasi, perbaiki VM/opcode, atau tambahkan jalur CUDA. Klaim kecepatan wajib dibuktikan dengan benchmark nyata (lihat standar anti-fake benchmark), bukan opini.
5. **Fallback hanya boleh menyentuh bootstrap host.** C/C++ hanya untuk internals runtime/compiler, opcode VM, kernel CUDA/SIMD, atau FFI native yang memang lapisan implementasi Rudy itu sendiri. Bahasa lain hanya untuk skrip build host atau berkas konfigurasi yang formatnya diwajibkan tool eksternal — bukan tempat menaruh logika bisnis, dan bukan alasan untuk berhenti menambah fitur ke Rudy.
6. **Fallback bersifat sementara dan wajib dilaporkan.** Jika benar-benar terpaksa memakai non-Rudy, tulis alasan konkretnya (API/kemampuan Rudy yang belum ada atau masih lambat) di komentar kepala berkas atau deskripsi PR, lalu buat entri di `todo/` atau issue berisi rencana kerja fitur/optimasi RudyLang tersebut.
7. **Contoh dan test juga Rudy.** Contoh eksekusi dan test regresi ditulis sebagai `.rdy` di `examples/` dan `tests/`, bukan mock/skrip Python pengganti.
8. **Verifikasi wajib.** Setiap perubahan kode Rudy dijalankan minimal sekali lewat `rudy <file.rdy>` (atau `rudy test tests/`) dan diformat dengan `rudy format` sebelum dianggap selesai. Untuk perubahan runtime/compiler atau optimasi, sertakan juga hasil benchmark sebelum vs sesudah.

---

## 📚 Rudy AI Agent Skills

All 14 specialized Rudy skills are installed under `.agents/skills/`. Load or inspect them anytime:

| Skill | Alias | Focus Area | When to Use |
|---|---|---|---|
| `rudy-syntax-fundamentals` | `syntax` | Rudy Syntax Fundamentals | When writing, reviewing, or refactoring Rudy (.rdy) source code, or understanding language syntax, semantics, and idioms. |
| `rudy-concurrency` | `concurrency` | Concurrency, AsyncIO & Actor Model | When building async I/O services, multi-threaded pipelines, message-passing actor systems, or high-concurrency network servers. |
| `rudy-perf-engineering` | `perf` | Performance Engineering & Hardware Acceleration | When optimizing numerical algorithms, matrix multiplication, GC latency, or low-level runtime speed. |
| `rudy-stdlib` | `stdlib` | Standard Library Reference | When looking up standard library APIs (pathlib, io, requests, copy, contextlib, subprocess, tempfile, functools, collections, statistics, logging, math, json, os, sys, etc.), file I/O operations, cryptographic functions, database persistence, command-line arguments, or regular expressions. |
| `rudy-tooling` | `tooling` | Rudy CLI Tooling & Workflows | When managing Rudy projects, packaging binaries, formatting code, managing dependencies, or setting up build automation. |
| `rudy-internals` | `internals` | Compiler & Virtual Machine Internals | When contributing to Rudy source code, adding new opcodes, extending the C runtime engine, or debugging VM internals. |
| `rudy-enterprise` | `enterprise` | Enterprise Distributed Systems | When implementing production-grade observability, microservice resilience, rate limiting, distributed caching, or enterprise security. |
| `rudy-edge` | `edge` | Serverless Edge & Cloudflare Workers | When building edge functions, serverless microservices, CDN edge caching, or Cloudflare Workers. |
| `rudy-ai-and-deep-learning` | `ai` | AI, Deep Learning, Neural Assembly & OpenAI Serving | When designing or training neural models, running local LLMs, serving OpenAI-compatible APIs, compiling models to assembly, or building autonomous AI testing pipelines. |
| `rudy-c-extension-embedding` | `c-ext` | Native C Extensions & Host Embedding | When writing native C extension modules, interfacing with C libraries, or embedding Rudy into existing C/C++ games or desktop engines. |
| `rudy-mobile-and-crossplatform` | `mobile` | Mobile (Android/iOS) & Flutter Integration | When building or deploying mobile applications on Android or iOS, or integrating Rudy logic with Flutter / Dart user interfaces. |
| `rudy-polyglot-and-web` | `polyglot` | Polyglot Web, JS/TS, React SSR & WebSocket | When executing JS/TS within Rudy, rendering React SSR on the server, building real-time WebSocket applications, or creating canvas GUI desktop windows. |
| `rudy-testing-and-benchmarking` | `testing` | Testing, Benchmarking & QA Engineering | When writing unit tests in Rudy (.rdy), executing core regression test suites, running performance micro-benchmarks, or validating memory safety. |
| `rudy-lang` | `hub` | RudyLang Master Guide & Orchestrator | When needing a high-level architectural overview of RudyLang, navigating the skill ecosystem, or orchestrating multi-domain development tasks. |

To read any skill's complete reference from the terminal:
```bash
rudy skill <alias>      # e.g. rudy skill syntax, rudy skill ai
rudy skills             # list all available skills
```

---

## 🧪 Executable Rudy Examples

Verified Rudy example scripts are available in `examples/` (or `rudy-examples/`):
```bash
rudy examples/01_hello.rdy                                  # Basic syntax and formatting
rudy rudy-examples/01_hello.rdy                             # Or from rudy-examples/
rudy examples/27_asyncio_coroutines.rdy                      # AsyncIO coroutines
rudy examples/28_actor_model_concurrency.rdy                  # Lock-free actor concurrency
rudy examples/121_neural_assembly_inference.rdy              # Neural Assembly (.rasm) inference
rudy examples/124_gguf_vs_rmdl_side_by_side_100_questions.rdy # GGUF vs RMDL 100 questions
rudy examples/126_tri_benchmark_100_questions.rdy            # Tri-benchmark (GGUF, RMDL, RASM)
rudy examples/137_torch_extended_features.rdy                # PyTorch parity, linalg, SIMD math, activations & losses
rudy examples/140_gpu_autograd_neural_engine.rdy             # Native CUDA GPU Autograd, Linear, Embedding, RMSNorm & AdamW
rudy examples/141_gpu_advanced_neural_architectures.rdy      # GPU LayerNorm, RoPE, Activations, SGD & CrossEntropy
rudy examples/142_gpu_sdpa_and_extended_features.rdy        # GPU SDPA, GEMM, HuberLoss, SIMD math & CUDA telemetry
rudy examples/143_torch_comprehensive_advanced_suite.rdy    # Comprehensive CV, losses, schedulers, linalg & tensor wrangling
rudy examples/144_torch_advanced_frontiers_suite.rdy        # Advanced CUDA AMP, Paged Serving, Vision, Audio FFT & Sparse Tensors
rudy examples/145_torch_cutting_edge_frontiers_suite.rdy    # Cutting-edge LLM sampling, Adafactor, PEFT LoRA, GNN, PTQ NF4 & DPO/RLHF
rudy examples/146_torch_nextgen_frontiers_suite.rdy         # Next-gen Multimodal CLIP/Whisper, SSM/Mamba/MoD, TP/FSDP/PP, Medusa/Paged INT4 & Safety/Guardrails
rudy skills examples                                        # Re-sync examples to ./examples/
rudy skills rudy-examples                                   # Re-sync examples to ./rudy-examples/
```

---

## 🚀 Key CLI Commands

- **Run script:** `rudy main.rdy`
- **Format code:** `rudy format src/`
- **Build standalone executable:** `rudy build main.rdy -o dist/app.exe`
- **Manage dependencies:** `rudy pkg install <package>`
- **Run tests:** `rudy test tests/`
- **Generative text inference:** `rudy run-model <model.rmdl | model.gguf> --prompt "Hello"` *(Direct in-place inference for both RMDL and GGUF with zero conversion and zero disk temp files; optional `--lora <path>` for adapter, `--draft <draft.rmdl>` for speculative decoding)*
- **LoRA Direct Model Merger:** `rudy rsi merge --model base.rmdl --lora adapter.lora --out fused.rmdl` *(or GGUF base)*
- **LoRA Local Trainer & SVD Extractor:** `rudy train-lora model.rmdl -o adapter.lora` & `rudy svd-lora student.rmdl --teacher teacher.rmdl -o adapter.lora`
- **Unified Auto-Detect Converter:** `rudy convert input -o output [options]` *(bridges `.rmdl`, `.gguf`, `.safetensors`, `.onnx`, Apple MLX, and `.lora` ↔ PEFT)*
- **GGUF to RMDL Converter:** `rudy gguf-to-rmdl input.gguf -o output.rmdl` *(default precision: `q4_k_m` / `k_m`)*
- **RMDL to GGUF Converter:** `rudy rmdl-to-gguf input.rmdl -o output.gguf -q q8_0`
- **Apple MLX & SafeTensors to RMDL:** `rudy mlx-to-rmdl input.safetensors -o output.rmdl`
- **RMDL to SafeTensors Exporter:** `rudy rmdl-to-safetensors model.rmdl -o model.safetensors [-q f16|bf16|f32]`
- **RMDL to Apple MLX Exporter:** `rudy rmdl-to-mlx model.rmdl -o mlx_model/ [-q f16|8bit|4bit|f32]`
- **ONNX to RMDL & RMDL to ONNX:** `rudy onnx-to-rmdl in.onnx -o out.rmdl` & `rudy rmdl-to-onnx model.rmdl -o model.onnx [--dynamic]`
- **Universal Model Loader (`torch.load_model`):** Auto-detects and loads `.rmdl`, `.onnx`, `.safetensors`, Apple MLX directories, and `.gguf` directly in Rudy code (`torch.load_model`, `onnx.load`, `mlx.load`, `safetensors.load`).
- **Model Inspector:** `rudy model info <model>` *(universal support for `.onnx`, `.safetensors`, Apple MLX directories, `.gguf`, `.rmdl`)*
- **Universal Model Benchmark CLI:** `rudy model bench <model> [--iterations N]` *(format-aware latency, throughput, and hardware telemetry across `.onnx`, `.safetensors`, Apple MLX, `.gguf`, `.rmdl`)*
- **Serve OpenAI-compatible API:** `rudy serve <model.gguf | model.rmdl | model.safetensors | mlx_dir/ | model.onnx> [--port 8000] [--gpu-layers 42] [--api-key <token>] [--rate-limit <rpm>] [--no-think]` *(universal serving across ALL formats via ephemeral multi-tier bridging, Bearer auth, token bucket rate limiting, structured JSON mode, and SSE stream_options usage)*
- **Symmetric Multi-Format Exporter:** `torch.export_model(model, filepath)` *(auto-detects `.onnx`, `.safetensors`, Apple MLX, `.gguf`, and `.rmdl`)*
- **Recursive self-improvement loop:** `rudy run_dendritic_rsi50.rdy` or `rudy rsi run --model base.rmdl`
- **Run 50-task benchmark:** `rudy cika_bench_dendritic.rdy`
- **Install skills & examples:** `rudy skills install --examples` or `--rudy-examples`
- **Download or set examples:** `rudy skills examples` or `rudy skills rudy-examples`

---

## 🎯 Cika & Rudy AI Architectural Standards

1. **RMDL Default Precision (`q4_k_m` / `k_m`)**:
   - Seluruh ekosistem model biner `.rmdl` menggunakan presisi default kanonikal **`q4_k_m`** (`0x00490000`).
   - Token embeddings dan LM head terlindungi di **Q8_0**, RMSNorm dan bias di **FP16**, serta bobot attention dan FFN dimampatkan ke **Q4_0 AVX2 SIMD**.
2. **Strict Thinking & Response Disentanglement**:
   - Fase penalaran (`<think>...</think>`) dan respons pengguna wajib dipisahkan secara ketat dalam parsing, logging, dan metrik.
   - Laporkan jumlah thinking tokens, response tokens, dan rasio densitas penalaran (*Thinking / Response Ratio*).
3. **In-Place Binary Round-Trip Exporter & LoRA Interoperability**:
   - Operasi penggabungan bobot (`rsi.merge_lora` / `rudy rsi merge`) wajib menggunakan exporter round-trip biner in-place untuk mencegah degradasi ukuran file (mencegah duplikasi tensor 15x).
   - Loader LoRA (`rmdlLoraLoad`) mendukung format biner native Rudy (`.lora`), container RMDL, serta kompatibilitas langsung membaca adapter berformat `.gguf` dari ekosistem GGUF tanpa konversi.
   - Pemuatan LoRA didukung baik secara dinamis saat inferensi (`rudy run-model --lora <adapter>`) maupun fusi permanen ke model diskrit RMDL (`rsi.merge_lora`).
4. **Anti-Fake Benchmark Standard ("Wajib Jujur Apa Adanya")**:
   - Dilarang keras memalsukan hasil benchmark, mock scores, atau bypass string sintetis. Semua skor berasal dari forward pass autoregresif nyata.
5. **Auto-Detect CUDA GPU Offload by Default**:
   - Runtime `torch.load_model` dan `rmdlTransformerCreate` secara otomatis mendeteksi ketersediaan CUDA (`rmdlCudaIsAvailable()`) dan mengunggah matriks proyeksi ke NVIDIA GPU VRAM (RTX 3070 CUDA), melipatgandakan kecepatan inferensi hingga ~110–120 tok/s.
   - Mode CPU murni (AVX2 SIMD) dapat dipaksa melalui parameter eksplisit `torch.load_model(path, False)` atau environment variable `RUDY_NO_GPU=1`.
6. **Early Think Termination & Runaway Reasoning Defense**:
   - Engine inferensi C (`ai_rmdl_cli_gen.c`) dilengkapi heuristik deteksi batas berpikir dan konklusi jawaban, menghentikan loop penalaran yang berulang secara anggun dan menyuntikkan token penutup `</think>\n\n` untuk memangkas hingga 66–95% token penalaran yang sia-sia.
7. **Dense + Dendritic Micro-Neuron Hybrid Architecture**:
   - Model biner RMDL dapat diekspansi secara hibrida menggabungkan bobot representasi global Dense Transformer dengan multi-cabang biologi Dendritic (`torch.inject_dendritic_bridges` / `nn.DendriticFFN`).
   - Branching mikro-neuron (misal 256 cabang dendritik dengan scaling `alpha=0.15`) menyediakan jalur komputasi non-linear SwiGLU plateau lokal yang melipatgandakan kecepatan konvergensi koding (>12x lebih cepat pada lambda/algoritma) dan menghasilkan respons yang jauh lebih padat dan seimbang (Thinking/Response ratio 5.39x vs 39.64x di GGUF baseline).
8. **Universal Multi-Format Model Loading & Auto-Detection**:
   - `torch.load_model(path)` mendeteksi otomatis container `.rmdl`, graph Protobuf `.onnx`, bobot Hugging Face `.safetensors`, direktori Apple MLX, dan model `.gguf` tanpa memerlukan pra-konversi manual.
   - Modul native `onnx.load()`, `mlx.load()`, dan `safetensors.load()` mengekspos representasi `state_dict` dan layer langsung ke memori heap runtime Rudy.
9. **Draft-Assisted Speculative Decoding Acceleration**:
   - `rudy run-model --draft <draft.rmdl>` mengakselerasi throughput inferensi via verifikasi token kandidat paralel ($K=4$), melaporkan telemetri transparan (acceptance rate ~77%, speedup ~2x).
10. **OpenAI Serving API Native Tool Calling**:
    - Runtime serving mendeteksi skema `tools` pada payload `/v1/chat/completions` dan mengembalikan pemanggilan fungsi terstruktur dalam skema standar OpenAI `tool_calls` (`finish_reason: "tool_calls"`) pada mode non-streaming maupun SSE streaming.
11. **Universal Model Inspection (`rudy model info` & `torch.model_info`)**:
    - Native inspection untuk format `.onnx`, `.safetensors`, Apple MLX directories, `.gguf`, dan `.rmdl` tanpa pembongkaran manual, menghasilkan tabel ringkasan arsitektur, layer, parameter, presisi, dan ukuran file.
12. **Symmetric Format-Aware Model Export (`torch.export_model`)**:
    - `torch.export_model(model, filepath, [options])` mendeteksi ekstensi target secara otomatis dan mengekspor model in-memory langsung ke `.onnx`, `.safetensors` (BF16/F16/F32), direktori Apple MLX, `.gguf`, atau `.rmdl`.
13. **Direct Native `.rmdl` Serving in `rudy serve`**:
    - `rudy serve model.rmdl` dan `openai.serve("model.rmdl")` secara transparan menyintesis ephemeral bridge ke engine inference server dan membersihkan sumber daya secara otomatis saat shutdown atau interupsi SIGINT.
14. **Universal Model Benchmark CLI (`rudy model bench`)**:
    - `rudy model bench <model> [--iterations N]` mengukur cold/warm load latency, kecepatan inferensi per pass, throughput (ops/sec), dan akselerasi hardware AVX2/CUDA di seluruh format `.onnx`, `.safetensors`, Apple MLX, `.gguf`, dan `.rmdl`.
15. **Enterprise API Key Auth & Sliding Window Rate Limiting**:
    - `rudy serve` mendukung `--api-key <secret>` (validasi Bearer token `Authorization: Bearer <key>` & header `api-key:`) dan `--rate-limit <req/min>` (token bucket sliding window berpresisi milidetik yang mengembalikan 429 Too Many Requests & `Retry-After: 5`).
16. **Universal Multi-Tier Serving Across ALL Formats (`rudy serve`)**:
    - `rudy serve` secara langsung menyajikan model `.safetensors`, direktori Apple MLX, dan graph Protobuf `.onnx` (di samping `.gguf` dan `.rmdl`) melalui sintesis ephemeral bridge biner multi-tier otomatis dengan cleanup deterministik pada shutdown dan interrupt SIGINT.
17. **Structured JSON Mode (`response_format: {"type": "json_object"}`)**:
    - Serving runtime mendeteksi permintaan format JSON terstruktur, secara otomatis menyuntikkan instruksi RFC 8259 ke system prompt, dan mengekstrak blok JSON `{ ... }` murni tanpa pembungkus markdown code fences.
18. **OpenAI-Standard SSE Stream Usage Tracking**:
    - Payload streaming SSE dengan `stream_options: {"include_usage": true}` memancarkan chunk final usage tokens (`prompt_tokens`, `completion_tokens`, `total_tokens`) tepat sebelum `data: [DONE]\n\n`, kompatibel 100% dengan OpenAI SDK dan Vercel AI SDK.
19. **KV Cache Prefix Prompt Caching**:
    - Engine inferensi RMDL (`ai_rmdl_cli_gen.c` / `ai_rmdl_engine.c`) melacak prefix prompt tokens (`prev_prompt_tokens`, `n_prev_prompt`) dan mendaur ulang state KV cache pada token prefix yang identik, mengeliminasi komputasi forward pass redundan pada multi-turn chat.
20. **IEEE / OCP FP8 (E4M3 & E5M2) High-Throughput Precision**:
    - Modul `ai_rmdl_block_quant.c` mendukung representasi floating point FP8 E4M3 dan E5M2 dengan kernel quantize/dequantize baris yang efisien untuk meminimalkan jejak memori pada inferensi dan transfer bobot.
21. **Zero-Convert In-Place GGUF Execution (`mmap`)**:
    - Eksekusi model `.gguf` baik melalui CLI (`rudy run-model <model.gguf> --prompt "<text>"`) maupun via skrip (`torch.load_model("<model.gguf>")`) wajib berjalan secara langsung (*in-place*) memanfaatkan memory mapping (`mmap`) dengan offload hardware CUDA secara otomatis tanpa konversi ke `.rmdl` dan tanpa menuliskan file temporary apapun ke disk (mencegah kehabisan ruang disk pada model besar seperti 27B+).
    - Objek model GGUF in-memory (`GGUFModule`) mengekspos metode standar `.generate(prompt, options)` dan `.chat(prompt, options)` dengan kecepatan inferensi penuh (~140–190 tok/s pada GPU CUDA RTX 3070).
22. **Comprehensive PyTorch API Parity & Linear Algebra (`torch` & `torch.linalg`)**:
    - Seluruh operasi tensor inti menyediakan kesetaraan API PyTorch modern dengan akselerasi AVX2 SIMD:
      - **SIMD Elementary Math**: `torch.rsqrt`, `sign`, `round`, `floor`, `ceil`, `trunc`, `log1p`, `expm1`, `square`, `reciprocal`, `maximum`, `minimum`, `clamp_min`, `clamp_max`.
      - **Tensor Comparisons & Booleans**: `eq`, `ne`, `gt`, `ge`, `lt`, `le`, `all`, `any`, `allclose`, `isnan`, `isinf`, `isfinite`, `nonzero`.
      - **Advanced Indexing & Slicing**: `repeat`, `tile`, `expand`, `roll`, `flip`, `index_select`, `scatter`, `diag`, `diagonal`, `trace`, `sort`, `argsort`, `narrow`, `unbind`.
      - **Dedicated Linear Algebra Engine**: `torch.linalg.norm`, `torch.linalg.inv`, `torch.linalg.det`, `torch.linalg.matrix_power`, `torch.linalg.cross`, serta `torch.outer`, `torch.inner`, `torch.kron`, `torch.cdist`.
      - **Neural Network Activations & Losses**: `nn.Mish`, `nn.Softplus`, `nn.ELU`, `nn.SELU`, `nn.Hardswish`, `nn.Hardsigmoid`, `nn.HuberLoss`, serta functional utilities `torch.pad`, `torch.one_hot`, `torch.log_softmax`.
      - **100% Object Method Dispatch**: Seluruh operasi dapat dipanggil langsung sebagai method pada instance tensor (`x.rsqrt()`, `x.repeat()`, `x.roll()`, `x.norm()`, `x.sort()`).
23. **Native CUDA GPU Autograd Engine, SDPA, In-VRAM GEMM & Extended Math (`torch.cuda` / `sm_86`)**:
    - Ekosistem `torch` terintegrasi 100% dengan akselerasi hardware NVIDIA CUDA (`rudy_cuda.dll` compute capability 8.6 / Ampere RTX 3070 Ti):
      - **In-VRAM Zero-Round-Trip GEMM**: Operasi perkalian matriks (`@` / `tensorMatmul`) berjalan in-place pada VRAM via `cudaLinearForward` tanpa roundtrip D2H/H2D.
      - **Hardware-Accelerated Scaled Dot-Product Attention (SDPA)**: `torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p, is_causal)` mengeksekusi multi-head attention dan causal masking langsung di VRAM GPU.
      - **Full Reverse Autograd DAG on GPU**: `loss.backward()` mempropagasi gradien analitis langsung pada memory GPU tanpa sinkronisasi host CPU, mendukung `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, `nn.LayerNorm`, `torch.apply_rotary_emb` (RoPE), dan `nn.CrossEntropyLoss`.
      - **GPU Modern Activations**: Kernel CUDA terakselerasi untuk `nn.Mish`, `nn.Softplus`, `nn.ELU`, `nn.SELU`, `nn.Hardswish`, `nn.Hardsigmoid` (forward dan backward pass).
      - **GPU Robust Loss**: `nn.HuberLoss(delta)` dan `.huber_loss()` berjalan langsung pada hardware CUDA dengan branchless quadratic/linear thresholding.
      - **SIMD Vectorized GPU Elementwise Math & Comparisons**: `rsqrt`, `square`, `reciprocal`, `sign`, `round`, `floor`, `ceil`, `trunc`, `log1p`, `expm1`, `clamp_min`, `clamp_max`, `norm`, serta perbandingan tensor `eq`, `ne`, `gt`, `ge`, `lt`, `le`, `maximum`, `minimum`.
      - **GPU Telemetry & Device Control**: `torch.cuda.is_available()`, `torch.cuda.device_count()`, `torch.cuda.get_device_name()`, `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, `torch.cuda.memory_allocated()`.
      - **Deterministic Hardware Fallback**: Seluruh kernel GPU otomatis beralih (*fallback*) secara mulus ke AVX2 SIMD CPU jika CUDA tidak tersedia atau jika dipaksa via `RUDY_NO_GPU=1`.
24. **Comprehensive Deep Learning Expansion: Advanced Losses, Computer Vision, Linalg Decompositions, Schedulers & Data Pipelines**:
    - **Advanced Matrix Decompositions (`torch.linalg`)**: `torch.linalg.qr` (Modified Gram-Schmidt orthogonalization), `torch.linalg.cholesky` (Cholesky $L L^T$ positive-definite decomposition), `torch.linalg.svd` (One-sided Jacobi singular value decomposition $U \Sigma V^T$), dan `torch.linalg.pinv` (Moore-Penrose pseudo-inverse dengan singular-value cutoff). Semua tersedia juga via direct method dispatch (`x.qr()`, `x.cholesky()`, `x.svd()`, `x.pinv()`).
    - **Computer Vision & Functional Operators**: `nn.Conv1d`, `nn.AdaptiveAvgPool2d`, serta functional layer di `torch.nn.functional` (`F.conv2d`, `F.conv1d`, `F.max_pool2d`, `F.avg_pool2d`, `F.adaptive_avg_pool2d`).
    - **Analytical Autograd Loss Functions**: Full reverse autograd DAG backward pass analitis presisi tinggi untuk `nn.SmoothL1Loss` (robust regression), `nn.KLDivLoss` (Kullback-Leibler divergence), `nn.CosineEmbeddingLoss` (directional metric learning), `nn.TripletMarginLoss` (relative distance ranking), dan `nn.NLLLoss` (negative log-likelihood).
    - **Training Lifecycle & Learning Rate Schedulers**: Module state lifecycle (`model.train()`, `model.eval()`, `model.parameters()`, `model.zero_grad()`, `model.to(device)`), schedulers (`optim.lr_scheduler.ExponentialLR`, `MultiStepLR`, `ReduceLROnPlateau`), dan pipeline data `torch.utils.data` (`TensorDataset`, `random_split`, `DataLoader` dengan multi-batch chunking dan random shuffle).
    - **Advanced Tensor Wrangling & Math**: `torch.where`, `torch.stack`, `torch.cat`/`torch.concat`, `torch.split`, `torch.chunk`, `torch.unique` (dengan inverse indices dan counts), `torch.bincount`, `torch.erf` (Gauss error function), dan `torch.cumprod` (cumulative product).
25. **Advanced Frontiers: High-Performance CUDA Training, Paged Serving, Vision Generative, Audio & Sparse Computation**:
    - **Advanced CUDA Training & AMP**: FlashAttention-2 online softmax kernel via `F.flash_attention_2(q, k, v, is_causal=True)` with $O(1)$ SRAM-tiled working memory, Automatic Mixed Precision `torch.cuda.amp.GradScaler` and `torch.cuda.amp.autocast`, and `torch.optim.FusedAdamW`.
    - **High-Concurrency Serving Architecture (`torch.serving` & `rudy serve`)**: PagedAttention virtual block pool memory management (`torch.serving.PagedBlockPool(total_blocks, block_size)`), continuous batching request iteration scheduling (`torch.serving.ContinuousBatchScheduler(max_batch_size)`), and request block table mapping.
    - **Computer Vision & Generative Vision Modules**: `nn.ConvTranspose2d` (deconvolution), `nn.Upsample` (nearest & bilinear), `nn.PixelShuffle` (sub-pixel convolution), `nn.PatchEmbed` (ViT patch embeddings), and `torchvision.transforms` (`Compose`, `Resize`, `Normalize`, `RandomCrop`, `RandomHorizontalFlip`, `ToTensor`).
    - **Audio & Signal Processing**: `torch.fft` Cooley-Tukey Radix-2 (`fft`, `ifft`, `rfft`, `irfft`), Short-Time Fourier Transform `torch.stft`, overlap-add synthesis `torch.istft`, and Mel filterbank `torchaudio.transforms.MelSpectrogram`.
    - **Time-Series, Sequential & Recurrent Networks**: Recurrent cells `nn.RNN`, `nn.LSTM`, `nn.GRU`, speech loss `nn.CTCLoss`, `nn.SinusoidalPositionalEncoding`, and geometric attention bias `nn.ALiBi`.
    - **Sparse Tensors & Graph Computation**: Coordinate list `torch.sparse_coo_tensor`, compressed sparse row `torch.sparse_csr_tensor`, Sparse-Dense matrix multiplication `torch.sparse.mm`, and de-sparsification `.to_dense()`.
26. **Cutting-Edge Frontiers: Advanced Generation, Next-Gen Optimizers, PEFT, GNN, PTQ & AI Alignment**:
    - **LLM Advanced Sampling, Penalties & Constrained Decoding (`torch.generation`)**: `torch.generation.sample` (temperature, top_k, top_p, min_p), `apply_penalties` (repetition, presence, frequency, dan DRY n-gram penalty), `ConstrainedLogitsProcessor` (token restriction & schema filtering), dan `StreamingLLM` (KV cache attention sinks & local window sliding).
    - **Next-Gen Optimizers, Gradient Clipping & Advanced Schedulers**: Memory-efficient non-negative matrix factorization optimizer `optim.Adafactor`, gradient clipping via `torch.nn.utils.clip_grad_norm_` and `clip_grad_value_`, serta adaptive learning rate schedulers `CosineAnnealingWarmRestarts` (periodic cyclical restart) dan `OneCycleLR` (Leslie Smith super-convergence policy).
    - **Native In-Memory PEFT & Dynamic LoRA Injection (`peft` & `torch.peft`)**: `peft.LoraConfig`, `peft.get_peft_model` (injeksi dinamis adapter LoRA ke model Dense tanpa mengubah checkpoint base), method dispatch `.print_trainable_parameters()`, `.merge_and_unload()`, serta layer native `nn.LoRALinear` dengan in-memory weight baking/unbaking (`.merge()` & `.unmerge()`).
    - **Graph Neural Networks & Geometric Deep Learning (`torch.nn.geometric`)**: Message-passing convolutional layers `GCNConv` (Kipf & Welling spectral graph convolution dengan self-loop & derajat normalisasi simetris), `GATConv` (Graph Attention Network multi-head self-attention), `SAGEConv` (Hamilton Inductive Representation Learning via neighborhood aggregation), serta global readout pooling `global_mean_pool`, `global_max_pool`, dan `global_add_pool` yang mendukung batch graph assignment.
    - **Post-Training Quantization (PTQ) & 4-Bit NF4 / 8-Bit (`torch.quantization`)**: NormalFloat4 quantized linear layer `nn.Linear4bit` (QLoRA 16-quantile codebook lookup GEMM), INT8 linear layer `nn.Linear8bit`, dan `torch.quantization.quantize_dynamic` untuk dynamic post-training compression.
    - **AI Alignment, Direct Preference Optimization & RLHF**: Implicit reward loss function `nn.DPOLoss` (Direct Preference Optimization dengan parameter beta, label smoothing, reward margin, chosen/rejected implicit rewards), Kahneman-Tversky loss `nn.KTOLoss` (desirable & undesirable probability weighting), serta Generalized Advantage Estimation `torch.rl.gae(rewards, values, [dones], gamma, lambda)`.
27. **Next-Generation AI Frontiers Suite: Multimodal, SSMs, Distributed Primitives, Speculative Acceleration & Safety**:
    - **Multimodal Foundation & Vision-Language (`torch.multimodal`)**: `CLIPVisionModel`, `CLIPTextModel`, `CLIPModel` (joint dual-encoder contrastive learning), `clip_contrastive_loss` (symmetric InfoNCE cross-entropy), `PerceiverResampler` (cross-attention visual latent token query reduction), dan `WhisperAudioEncoder` (speech audio representations).
    - **Linear-Time Sequence & Next-Gen State Space Models (`torch.ssm`)**: `torch.ssm.selective_scan` / `F.selective_scan` ($O(N)$ discrete state-space recurrence), `MambaBlock` dan `Mamba` stacked backbone, `MoD` (Mixture of Depths dynamic router dengan routing capacity budget), serta `HybridAttention` (sliding window local multi-head attention + global landmark tokens).
    - **Distributed & Sharded Training Primitives (`torch.distributed`)**: `ColumnParallelLinear` & `RowParallelLinear` (Tensor Parallelism AllReduce), `FSDP` (Fully Sharded Data Parallel Zero-3 parameter, gradient, dan optimizer sharding), dan `PipelineParallel` (1F1B micro-batch scheduling execution engine).
    - **Advanced LLM Serving & Speculative Acceleration (`torch.serving` & `torch.generation`)**: `MedusaHead` (draft-free multi-token candidate generation & tree verification), compressed Paged KV Cache via `torch.serving.PagedBlockPool(..., quant="int8"|"int4")` (50%–75% reduction in VRAM footprints), dan `GrammarConstraint` (EBNF/schema state-machine deterministic logit masking).
    - **AI Safety, Cryptographic Watermarking & Guardrails (`torch.safety`)**: `Watermarker` (Kirchenbauer pseudo-random green/red list biasing & z-score verification), `EntropyScorer` (real-time Shannon entropy, perplexity, dan logit margin hallucination detector), dan `GuardrailFilter` (semantic prompt injection & jailbreak vulnerability defense).

---

## 🐍 Python Syntax Compatibility Quick Reference

- **Default arguments:** `def f(x, eps=1e-6):` (100% supported)
- **Ternary expressions:** `x if cond else y` (short-circuiting supported)
- **Variadics:** `def f(*args, **kwargs):` (packed to list/dict)
- **Keyword calls:** `f(x=10, y=20)` and call unpacking `f(*list_val, **dict_val)`
- **Comprehensions:** List `[x for x in seq]`, Dict `{k: v for k, v in items}`, Set `{x for x in seq}`
- **Async compound statements:** `async with ctx as c:` and `async for item in stream:`
- **Indentation:** 4 spaces, Python block scoping rules.

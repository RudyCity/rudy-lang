# AGENTS.md — RudyLang Development & AI Agent Guidelines

This project is built with **Rudy (RudyLang)**, a high-performance Python-compatible programming language.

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
- **Neural assembly runner:** `rudy run-asm model.rasm --bench`
- **Generative text inference:** `rudy run-model model.rmdl --prompt "Hello"`
- **GGUF to RMDL Converter:** `rudy gguf-to-rmdl input.gguf -o output.rmdl` *(default precision: `q4_k_m` / `k_m`)*
- **Model Inspector:** `rudy model info model.rmdl`
- **Serve OpenAI-compatible API:** `rudy serve model.gguf --port 8000 --gpu-layers 42`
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
3. **In-Place Binary Round-Trip Exporter**:
   - Operasi penggabungan bobot (`rsi.merge_lora`) wajib menggunakan exporter round-trip biner in-place untuk mencegah degradasi ukuran file (mencegah duplikasi tensor 15x).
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

---

## 🐍 Python Syntax Compatibility Quick Reference

- **Default arguments:** `def f(x, eps=1e-6):` (100% supported)
- **Ternary expressions:** `x if cond else y` (short-circuiting supported)
- **Variadics:** `def f(*args, **kwargs):` (packed to list/dict)
- **Keyword calls:** `f(x=10, y=20)` and call unpacking `f(*list_val, **dict_val)`
- **Comprehensions:** List `[x for x in seq]`, Dict `{k: v for k, v in items}`, Set `{x for x in seq}`
- **Async compound statements:** `async with ctx as c:` and `async for item in stream:`
- **Indentation:** 4 spaces, Python block scoping rules.

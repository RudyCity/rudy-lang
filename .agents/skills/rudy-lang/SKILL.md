---
name: rudy-lang
description: >
  Master skill & orchestrator untuk bahasa pemrograman Rudy (RudyLang v7.7.0+ / v7.21.0+).
  Menyediakan panduan komprehensif seluruh ekosistem: arsitektur sistem, aturan alur kerja
  pengembangan (mandatory 6-step AGENTS.md workflow), ringkasan cepat sintaksis, standard
  library cheatsheet (25+ modul), tooling CLI, AI & Deep Learning (PyTorch, GGUF, 1-bit),
  Polyglot Web (JS/TS, JSX SSR, WebSocket, WebGPU), Mobile & Flutter, serta navigasi
  ke seluruh 11 sub-skill spesifik Rudy.
  Trigger ketika user menyebut: "rudy", "rudylang", "bahasa rudy", "koding rudy", "rudy language",
  "file .rdy", "proyek rudy", "buat aplikasi rudy", "rudy cheat sheet", "rudy guide",
  "rudy script", "rudy tutorial", "rudy help", "tentang rudy", "rudy ecosystem".
metadata:
  author: RudyCity
  version: "7.191.0"
  category: Programming Languages & Compilers
---

# RudyLang Master Guide & Orchestrator (`rudy-lang`)

Selamat datang di panduan utama dan orchestrator ekosistem **Rudy (RudyLang)** — bahasa pemrograman dinamis modern berbasis bytecode interpreter, terinspirasi oleh sintaksis elegan Python dan Ruby, dibangun dengan arsitektur C murni ANSI C (C11) berkinerja tinggi, dan dilengkapi ekosistem lengkap mulai dari AI/Deep Learning, Polyglot Web/JS/Flutter, hingga sistem mobile & server enterprise.

---

## 🧭 1. Peta Sub-Skill Rudy (Rudy Skills Family - 14 Skills)

Ekosistem Rudy didukung oleh 13 sub-skill spesialis yang dapat langsung diakses AI agents dan Antigravity:

```mermaid
graph TD
    M["rudy-lang (Master Hub)"] --> S1["rudy-syntax-fundamentals"]
    M --> S2["rudy-concurrency"]
    M --> S3["rudy-perf-engineering"]
    M --> S4["rudy-stdlib"]
    M --> S5["rudy-tooling"]
    M --> S6["rudy-internals"]
    M --> S7["rudy-enterprise (Observability/DLQ/JWT)"]
    M --> S8["rudy-edge (Cloudflare/Serverless/KV/D1)"]
    M --> S9["rudy-ai-and-deep-learning (AI/LLM/RASM)"]
    M --> S10["rudy-c-extension-embedding"]
    M --> S11["rudy-mobile-and-crossplatform (Flutter)"]
    M --> S12["rudy-polyglot-and-web (JS/SSR/WS)"]
    M --> S13["rudy-testing-and-benchmarking"]
```

| Skill | Area Fokus | Kapan Menggunakannya |
|---|---|---|
| [`rudy-syntax-fundamentals`](file:///rudy-lang/.agents/skills/rudy-syntax-fundamentals/SKILL.md) | Core Syntax, OOP & Modern Ergonomics | Menulis/mereview kode `.rdy`, variabel, kontrol alur, fungsi, kelas, OOP, list comprehension, pattern matching, decorators, generators (`yield`), dataclasses. |
| [`rudy-concurrency`](file:///rudy-lang/.agents/skills/rudy-concurrency/SKILL.md) | 4 Model Konkurensi & WebSocket | `asyncio` coroutines, `actor` model (lock-free isolated message passing & actor pools), `threading` OS threads/queues, `socket` TCP/UDP, dan `websocket`. |
| [`rudy-perf-engineering`](file:///rudy-lang/.agents/skills/rudy-perf-engineering/SKILL.md) | JIT, GPU, Tensor, SIMD & GC | Engine JIT machine code, GPU CUDA, WebGPU compute, N-D array `tensor`, SIMD vectorization, inline caching (IC), dan tuning Generational GC (Gen 0/1). |
| [`rudy-stdlib`](file:///rudy-lang/.agents/skills/rudy-stdlib/SKILL.md) | 25+ Modul Standard Library | Referensi API: `math`, `json`, `os`, `sys`, `time`, `random`, `hashlib`, `sqlite3`, `orm`, `re`, `base64`, `csv`, `psutil`, `collections`, `itertools`, `heapq`, `zlib`, `subprocess`, `dataclasses`, dll. |
| [`rudy-tooling`](file:///rudy-lang/.agents/skills/rudy-tooling/SKILL.md) | CLI, Builder & Transpiler | `rudy run`, `build` (standalone exe bundler), `transpile` (C11/WASM), `format` (auto-formatter), `pkg` (package manager), `--debug` (debugger), `--profile`, REPL. |
| [`rudy-internals`](file:///rudy-lang/.agents/skills/rudy-internals/SKILL.md) | Compiler & VM Architecture | Pratt parser, tagged union `Value`, hierarki `Obj`, set 64 opcode, generational GC, VM call frame stack, C source architecture (`src/`, `include/rudy/`). |
| [`rudy-enterprise`](file:///rudy-lang/.agents/skills/rudy-enterprise/SKILL.md) | Observability, Resilience & Security | OpenTelemetry distributed tracing, Prometheus metrics, RFC 7519 HMAC-SHA256 JWT, RBAC, hash-chained audit logging, ring-buffer FIFO queues with DLQ, dan Redlock mutex. |
| [`rudy-edge`](file:///rudy-lang/.agents/skills/rudy-edge/SKILL.md) | Serverless Edge & Cloudflare | Cloudflare Workers, Edge KV, D1 SQL, R2 object storage, Vectorize vector DB, Workers AI inference, Queues, Cron, Streaming SSE, dan Durable Objects. |
| [`rudy-testing-and-benchmarking`](file:///rudy-lang/.agents/skills/rudy-testing-and-benchmarking/SKILL.md) | QA, Unit Testing & Benchmarks | Menulis unit test `.rdy`, C test runner `tests/test_runner.c` (216 suites), benchmark suites `benchmarks/*.rdy`, audit memory leak (ASan/Valgrind). |
| [`rudy-c-extension-embedding`](file:///rudy-lang/.agents/skills/rudy-c-extension-embedding/SKILL.md) | Native C Extensions & Embedding | Menulis native C modules, `registerBuiltin()`, C API conversions, GC root safety (`push(OBJ_VAL(x))`), dan embedding interpreter Rudy di host C/C++. |
| [`rudy-ai-and-deep-learning`](file:///rudy-lang/.agents/skills/rudy-ai-and-deep-learning/SKILL.md) | PyTorch Parity, Linear Algebra, GGUF, Dendritic & RSI | **Comprehensive PyTorch API Parity & Linear Algebra Engine** (`import torch`, `torch.linalg.norm/inv/det/matrix_power/cross`, `torch.outer/inner/kron/cdist`, SIMD math kernels `rsqrt/sign/round/floor/ceil/trunc/log1p/expm1/square/reciprocal`, tensor comparisons & booleans `eq/ne/gt/ge/lt/le/all/any/allclose/isnan/isinf/nonzero`, advanced slicing & manipulation `repeat/tile/expand/roll/flip/index_select/scatter/diag/diagonal/trace/sort/argsort/narrow/unbind`, modern activations `nn.Mish/Softplus/ELU/SELU/Hardswish/Hardsigmoid`, and `nn.HuberLoss`), Autograd, layer NN (CSA2/Engram/MoE), **Universal Model Loader & Inspector** (`torch.load_model` & `torch.model_info` / `rudy model info` otomatis mendeteksi `.rmdl`, `.onnx`, `.safetensors`, direktori Apple MLX, dan `.gguf`), **Symmetric Multi-Format Exporter** (`torch.export_model`), **Direct Native .rmdl Serving** (`rudy serve model.rmdl`), **Universal Model Benchmark CLI** (`rudy model bench`), **Enterprise API Key Auth & Sliding Window Rate Limiting** (`--api-key` & `--rate-limit`), **Unified Auto-Detect Converter** (`rudy convert`), **Draft-Assisted Speculative Decoding** (`rudy run-model --draft`), **Standalone LoRA PEFT Interoperability** (`.lora` ↔ Hugging Face PEFT), **SafeTensors BF16 & Multi-Shard Export**, **Apple MLX 8-Bit Affine Quantization & Full Vocabulary**, **ONNX Dynamic Batch/Sequence Axes** (`--dynamic`), **Auto-Detect CUDA GPU Offload by Default** (`torch.load_model` mengunggah matriks ke VRAM dengan kecepatan ~110–120 tok/s), **Early Think Termination & Thinking Disentanglement Heuristic** (memisahkan `<think>` dan respons serta mencegah runaway loop), **Native OpenAI-Compatible Server & Tool Calling** (`rudy serve` dengan parsing `tools` & SSE streaming), **Format RMDL Canonical Default Q4_K_M** (`0x00490000`, Q8_0 embeddings, FP16 RMSNorm, Q4_0 AVX2 SIMD), **Dendritic Micro-Neuron Ecosystem** (`nn.DendriticLinear`, `nn.MicroNeuronLayer`, `nn.DendriticFFN`, `nn.DendriticTransformerBlock`, `nn.DendriticLoRA`, `torch.plasticity` Hebbian/STDP, dan `.rasm` SIMD runner), **Dense + Dendritic Architecture**, **Tri-Biological GGUF-to-RMDL Architecture** (`rudy gguf-to-rmdl --topic-index --cerebellum --dendritic`), **Fast RMDL-to-GGUF Converter** (`rudy rmdl-to-gguf -q q4_0`), **5-Pillar Model Compression Engine** (Quantization, Magnitude Pruning, Distillation, Low-Rank SVD, INT8 KV Cache), **Uniform Stride Middle-Layer Pruning & BitNet b1.58 Active Energy Scale** (`-l <N>`, active weights calibration), optimizers (Adam/SGD), Neural Assembly (.rasm) AOT compiler, GGUF/RMDL inference, 3-Tier Neural Engine (NVIDIA CUDA GPU offload, NVMe SSD zero-copy mmap, Cerebellar Micro-Router "Otak Kecil", AVX2 8-row GEMV), Semantic Topic Indexing & Category-Aware Sparse FFN, BPE Tokenizer, dan **Recursive Self-Improvement (RSI) Framework** (`import rsi`) — closed-loop autonomous multi-generation refinement dengan In-Place Binary Round-Trip Exporter (`rmdlRoundTripExport`), Teacher Supervision (`--teacher`), ekspor artefak ganda LoRA (`.lora`), dan model diskrit terkuantisasi RMDL (`.rmdl`). |
| [`rudy-polyglot-and-web`](file:///rudy-lang/.agents/skills/rudy-polyglot-and-web/SKILL.md) | JS/TS Engine, SSR, WS & GUI | Polyglot JS/TS runtime (`import js`), React JSX to VDOM & SSR (`render_to_string`), WebSocket RFC 6455 server, Native 2D Canvas GUI (`import gui`), WebAssembly. |
| [`rudy-mobile-and-crossplatform`](file:///rudy-lang/.agents/skills/rudy-mobile-and-crossplatform/SKILL.md) | Mobile Android/iOS & Flutter | Flutter engine embedder & 2-way platform channels (`import flutter`), embedding Android NDK/JNI, iOS SDK, cross-platform app bundling. |

---

## ⚡ 2. Ringkasan Cepat Sintaksis Rudy

File Rudy berekstensi `.rdy` dan menggunakan indentasi signifikan (4 spasi):

```rudy
# 1. Variabel, Tipe & F-Strings
name = "Rudy"
version = "7.21.0"
print(f"Welcome to {name} v{version}!")

# 2. Struktur Data & List Comprehension
scores = [85, 92, 78, 95, 88]
top_scores = [s for s in scores if s >= 90]
user_map = {"name": "Alice", "role": "admin"}

# 3. Fungsi & Closures
def make_multiplier(factor):
    def multiply(val):
        return val * factor
    return multiply
triple = make_multiplier(3)
print(triple(10)) # 30

# 4. Pemrograman Berorientasi Objek (OOP)
class Service:
    def __init__(self, service_name):
        self.service_name = service_name
    def start(self):
        return f"Service {self.service_name} running."

# 5. Pattern Matching & Context Manager
match 200:
    case 200: print("Status: Success")
    case 404: print("Status: Not Found")
    case _: print("Status: Other")

with open("app.log", "w") as f:
    f.write("System initialized.\n")

# 6. Modern Syntax (PEP 448 Unpacking, Anotasi & Delegasi)
user_id: int = 101                       # PEP 526 variable type annotation
all_scores = [*scores, 100]              # PEP 448 list unpacking
config = {**user_map, "role": "superadmin"} # PEP 448 dict unpacking

def stream_events():
    yield "start"
    yield from ["event1", "event2"]      # Generator delegation

# 7. Multiline & Line Continuation Rules
# Implicit continuation dalam kurung (...) untuk ekspresi & method chain:
total = (base_price
         + 5000
         - 1000)

clean_text = (name.strip()
                  .upper())

# Multiline string/f-string (triple quotes):
template = f"""
User: {name}
ID  : {user_id}
"""

# Adjacent string literal concatenation dalam kurung (v7.181.0+):
query = ("SELECT id, name "
         "FROM users "
         "WHERE active = 1")

# 8. User-Defined Class Protocols & Stdlib Expansion (v7.196.0 - v7.198.0)
class Pipeline:
    def __init__(self, step): self.step = step
    def __call__(self, x): return x * self.step        # __call__ protocol
    def __contains__(self, item): return item > 0      # __contains__ protocol

pipe = Pipeline(2)
print(pipe(21))                                        # 42
print(10 in pipe)                                      # True

import heapq, itertools
h = [30, 10, 20]; heapq.heapify(h)                     # Min-heap in-place
prod = itertools.product([1, 2], ["a", "b"])           # Cartesian product
```

---

## 🛠️ 3. Cheatsheet Perintah CLI Utama

```powershell
# Jalankan skrip Rudy
.\build\Release\rudy.exe app.rdy

# Evaluasi ekspresi satu baris
.\build\Release\rudy.exe -e "print([x**2 for x in range(10)])"

# Interactive REPL (dengan default runtime init)
.\build\Release\rudy.exe

# Jalankan bersih tanpa script startup
.\build\Release\rudy.exe --no-init

# Override script startup kustom
$env:RUDY_INIT = "init.rdy" ; .\build\Release\rudy.exe

# Auto-format in-place
.\build\Release\rudy.exe format -i app.rdy

# Bundling Standalone Executable (.exe independen)
.\build\Release\rudy.exe build app.rdy -o dist\app.exe

# Transpile ke ANSI C11 murni / WebAssembly
.\build\Release\rudy.exe transpile app.rdy -o app.c

# Profiler CPU & alokasi memori GC
.\build\Release\rudy.exe --profile app.rdy

# Interactive Debugger (rdb)
.\build\Release\rudy.exe --debug app.rdy

# Package Manager
.\build\Release\rudy.exe pkg init my_app
.\build\Release\rudy.exe pkg install requests

# Install AI Agent Skills & set/download verified examples ke codebase
.\build\Release\rudy.exe skills install --examples
.\build\Release\rudy.exe skills examples

# Jalankan OpenAI-compatible HTTP & SSE streaming inference server
.\build\Release\rudy.exe serve "models\model.gguf" --port 8000 --gpu-layers 42

# Jalankan inferensi generatif model RMDL atau GGUF (in-place zero convert)
.\build\Release\rudy.exe run-model "models\model.gguf" --prompt "Halo!"
.\build\Release\rudy.exe run-model "models\model.rmdl" --prompt "Halo!"
```

---

## 🔄 4. Alur Kerja Standar Pengembangan Rudy (AGENTS.md)

1. **Implement Code**: Tulis ANSI C (C11) murni, modular, maks 1.000 baris/file, proteksi alokasi dengan `push(OBJ_VAL(x))`.
2. **Build & Test**: Jalankan `cmake -B build ; cmake --build build --config Release ; .\build\Release\rudy_test.exe` dan verifikasi skrip contoh di `examples/` (212 test suites harus lulus 100%).
3. **Bump Version**: Edit `RUDY_VERSION` di `include/rudy/common.h` lalu jalankan `tools/sync-version.ps1`.
4. **Update CHANGELOG.md**: Catat perubahan di bawah versi baru (`Added`, `Changed`, `Fixed`, `Performance`).
5. **Update README.md**: Dokumentasikan fitur baru, sintaks baru, atau opsi CLI baru.
6. **Git Commit**: Commit dengan Conventional Commits (`feat(...)`, `fix(...)`, `refactor(...)`).
7. **Zero-Convert In-Place GGUF Standard**: Eksekusi GGUF via `run-model` atau `torch.load_model` wajib berjalan in-place tanpa konversi dan tanpa file temporary disk.


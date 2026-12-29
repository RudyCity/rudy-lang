# RudyLang — C11 Programming Language & AI Runtime

[![CI](https://github.com/RudyCity/rudy-lang/actions/workflows/ci.yml/badge.svg)](https://github.com/RudyCity/rudy-lang/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/source-RudyCity%2Frudy--lang-181717?logo=github)](https://github.com/RudyCity/rudy-lang)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-buy%20me%20a%20coffee-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/rudycity)

> Created & actively developed by **Rudy Hermawan** ([@RudyCity](https://github.com/RudyCity), [hrudy715@gmail.com](mailto:hrudy715@gmail.com))

**RudyLang** is a Python-inspired, dynamically typed programming language with a C11-based bytecode compiler and virtual machine. It includes an x86-64 JIT, concurrency primitives, garbage collection, a tensor/autograd stack, and local GGUF model inference through llama.cpp. Platform-specific acceleration and integrations use optional native dependencies; not every feature is available on every OS or backend.

**Project status:** The core compiler/runtime and AI components are under active development. Features such as experimental GPU/CPU token-boundary migration and tiered GGUF loading are documented separately and are **not** certified for 32B–70B inference on low-memory devices. See [Edge AI runtime notes](docs/EDGE_AI_RUNTIME.md), [build instructions](docs/build.md), [support tiers](SUPPORT.md), and [CPython 3.15.2 Compatibility Master Plan & M0 Audit](docs/plans/2026-11-01-rudy-python-3152-full-compatibility-master-plan.md). Current local evidence and open production gates are tracked in the [production-readiness ledger](docs/production-readiness.md).

## 🧭 About RudyLang

**RudyLang** is an independent, single-binary language *and* AI runtime written in ANSI C11: one executable compiles and runs `.rdy` sources, serves OpenAI-compatible endpoints, and runs quantized GGUF models locally without a Python, Node or JVM runtime underneath.

- **Design goals** — a Python-shaped language surface over a small, auditable C core; performance work with evidence (trace JIT, AVX2 SIMD, generational GC); and AI inference shipped in the same binary as the compiler.
- **Maturity** — the compiler/VM and the AI stack are actively developed. Capability expectations are published as support tiers in [SUPPORT.md](SUPPORT.md), and features listed in [FEATURES.md](FEATURES.md) are backed by runnable evidence under [`examples/`](examples/) and [`tests/`](tests/).
- **Security** — [SECURITY.md](SECURITY.md) publishes the disclosure policy, the model-loader threat model and the trusted boundary (running a script *is* code execution; `.rmdl` files are data). Audit remediation evidence lives in [docs/security/](docs/security/).
- **Governance & license** — Apache-2.0 for Rudy-authored code, maintained by Rudy Hermawan ([@RudyCity](https://github.com/RudyCity)); semantic/syntax/API/format changes go through [rfcs/](rfcs/README.md).

## ✨ Key Features of Rudy v7.257.0 (release line)

The complete curated catalog lives in **[FEATURES.md](FEATURES.md)**; the exhaustive historical lists are preserved in [docs/showcase.md](docs/showcase.md). Development on `master` also carries unreleased work tracked under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md).

- **Python-style language, pure C11 core** — significant whitespace, OOP, closures, decorators, generators, pattern matching, `with`, multi-assignment
- **Concurrency** — `asyncio` coroutines, lock-free isolated `actor` model, `threading`, supervisors & channels
- **Trace JIT (x86-64)** — hot-loop back-edge counters lowered to native machine code with type guards + side-exits; `-X no-jit` kill-switch ([docs/jit.md](docs/jit.md))
- **Generational GC** — Gen-0/1 nursery, write barriers, `DEBUG_STRESS_GC` mode ([docs/gc.md](docs/gc.md))
- **AVX2 SIMD + super-instructions** — 64-byte aligned in-place arithmetic engine ([docs/opcodes.md](docs/opcodes.md))
- **PyTorch-compatible tensors** — `torch`/`torch.linalg`/`nn`/autograd with CUDA GPU dispatch and residency budget ([docs/torch.md](docs/torch.md))
- **On-device LLM runtime** — GGUF (Qwen, LLaMA, ...), 5-pillar compression (quantize/prune/low-rank/distill/KV-quant), `.rmdl` format ([docs/gguf.md](docs/gguf.md))
- **OpenAI-compatible serving** — `rudy serve` with SSE streaming and GPU layer offload ([docs/serving.md](docs/serving.md))
- **Recursive Self-Improvement (`rsi`)** — autonomous training loops, DPO alignment, LoRA fusion, telemetry dashboards
- **Universal polyglot runtime** — JS/QuickJS + React JSX SSR, Node/Bun/Dart delegation, WASM, Cloudflare Workers ([docs/polyglot.md](docs/polyglot.md))
- **Batteries included** — SQLite, ORM, DataFrame, pathlib, HTTP, SSL, csv/base64, `re`, psutil ([docs/stdlib.md](docs/stdlib.md))
  - Strict Python mode (`--python` / `.py`) preserves the integer type and value of `statistics.median()` for odd-length lists of native integers; default Rudy keeps its float convention. Other statistics input categories are not claimed fully CPython-compatible.
  - Strict Python mode returns Monday-based `calendar.weekday()` for valid native-integer Gregorian dates in years 1–9999; default Rudy retains Sunday-based weekdays. Other calendar categories are not claimed fully CPython-compatible.
  - Native-only `sqlite3.connect_readonly(path)` opens an existing ordinary database file read-only, verifies the main database mode, and never creates or simulates a database ([docs/orm.md](docs/orm.md)).
  - Strict Python mode uses right insertion for the two-argument `bisect.bisect()` numeric alias; Rudy's legacy left alias and explicit `bisect_left` remain unchanged.
  - Strict Python mode returns the nonnegative `math.lcm(a, b)` for opposite-sign native integer pairs with a representable result; default Rudy retains its historical sign convention.
- **Tooling** — `rudy pkg` (PubGrub + lockfile + polyglot delegation), `rudy build` bundler, formatter, `rdb` debugger, profiler, coverage, doctor ([docs/tooling.md](docs/tooling.md))

## ⚡ Quick Install (prebuilt binaries)

```bash
# Linux / macOS (1-liner; drop sudo to install into ~/.local/bin):
curl -fsSL https://raw.githubusercontent.com/RudyCity/rudy-lang/master/scripts/get-rudy.sh | sudo bash

# Ubuntu / Debian (.deb package):
wget https://github.com/RudyCity/rudy-lang/releases/latest/download/rudy_amd64.deb
sudo dpkg -i rudy_amd64.deb
```

```powershell
# Windows (PowerShell 1-liner):
irm https://raw.githubusercontent.com/RudyCity/rudy-lang/master/scripts/get-rudy.ps1 | iex
```

Every release archive ships `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` and the upstream
third-party license texts (QuickJS, llama.cpp, ONNX Runtime, CPython).

## 🛠️ Build from Source

```bash
# Standard release build (CPU + AVX2 SIMD + JIT):
cmake -B build && cmake --build build --config Release

# NVIDIA CUDA GPU build (Windows, requires NVCC):
.\build_cuda.bat
```

## 🚀 Flagship Demo — Local LLM Serving

```powershell
# 1. Serve a GGUF model with GPU layer offload:
rudy serve "models/MiniCPM5-2B-Q4_K_M.gguf" --port 8000 --model-name "minicpm5-2b" --gpu-layers 42

# 2. Query it via the standard OpenAI API surface:
curl -X POST http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" `
  -d '{"model":"minicpm5-2b","messages":[{"role":"user","content":"Explain gravity in one sentence."}]}'
```

## 💻 Code Examples

```rudy
# Object-oriented programming with inheritance
class Animal:
    def __init__(self, name, sound):
        self.name = name
        self.sound = sound

    def speak(self):
        print(self.name + " says " + self.sound + "!")

class Dog(Animal):
    def fetch(self, item):
        print(self.name + " fetched the " + item + "!")

Dog("Buddy", "Woof").fetch("ball")
```

```rudy
# PyTorch-compatible tensors (CPU or CUDA)
import torch
A = torch.tensor([[4.0, 7.0], [2.0, 6.0]])
print("det  :", torch.linalg.det(A).item())    # 10.0
print("norm :", torch.linalg.norm(A).item())
```

## 📚 Documentation & Project Links

| Link | What it is |
|---|---|
| [FEATURES.md](FEATURES.md) | Curated feature catalog, by subsystem |
| [GRAND_PLAN.md](GRAND_PLAN.md) | Development checklist, test evidence and open release blockers |
| [docs/README.md](docs/README.md) | Full documentation index (40+ reference pages) |
| [docs/repository-layout.md](docs/repository-layout.md) | Root directory structure, legacy files and safe artifact cleanup |
| [docs/showcase.md](docs/showcase.md) | Historical v7.256.1 feature showcase (pre-restructure text; encoding and contact refreshed) |
| [SUPPORT.md](SUPPORT.md) | Support tiers T1/T2/T3 — what is covered, and how |
| [SECURITY.md](SECURITY.md) | Disclosure policy, model-loader threat model, trusted boundary |
| [docs/security/](docs/security/) | Security remediation evidence (Workstream A), Workstream B–D status and the C-2 triage ledger |
| [rfcs/README.md](rfcs/README.md) | RFC process for semantic/syntax/API/format changes |
| [CHANGELOG.md](CHANGELOG.md) | Release history |
| [LICENSE](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Apache-2.0 terms, copyright and dependency notices — bundled with every release archive |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md) | Contribution guide · engineering rules |
| [`examples/`](examples/) | Runnable sample scripts, `01_hello.rdy` … `126_tri_benchmark_100_questions.rdy` (160+ in total) |

## 🏷️ Support Tiers

| Tier | Scope | Support level |
|---|---|---|
| **T1 Core** | lexer, compiler, VM, GC, JIT, stdlib core, CLI tooling | Full support; blocking CI |
| **T2 AI flagship** | tensor/GPU, autograd, `.rmdl`, `rudy serve`, llama engine | Full support; blocking CI |
| **T3 Best-effort** | web frameworks, polyglot bridges, DB drivers, mobile, WASM | Fixes welcomed; no feature work |

Details and the CI mapping: [SUPPORT.md](SUPPORT.md).

## 🌱 Design Inspirations & Language Ecosystems

RudyLang draws on ideas from **multiple programming languages and runtimes**.
The table distinguishes a *design influence* from an *interop target* or a
*third-party dependency*; these do **not** imply copied source code or
official endorsement.

| Language / ecosystem | Inspiration or connection |
|---|---|
| **Python** | Readable indentation-based syntax, dynamic programming idioms, and standard-library conventions. |
| **C11 & Crafting Interpreters** | Native implementation foundation and bytecode VM/compiler architecture. |
| **Rust** | Rust-style nested comment depth counting in the lexer; not Rust ownership semantics. |
| **Erlang/OTP & Go** | Actor supervision and channel/message-passing concepts; implementation and scheduling differ. |
| **JavaScript / TypeScript / Node.js / Bun** | JS/JSX interop and polyglot toolchain workflows. |
| **Dart / Flutter** | Optional runtime/mobile bridges. |
| **PHP / Ruby / Go / Rust package ecosystems** | Composer, gem, go and Cargo package delegation—not native Rudy syntax. |
| **PyTorch / NumPy** | Familiar tensor, autograd and numerical API conventions. |

For a documented feature-by-feature breakdown, upstream links, credit categories
and licensing distinctions, see **[Design Inspirations & Acknowledgements](docs/inspirations.md)**.

## 🙏 Credits & Attribution

RudyLang's language core is implemented primarily in C11; third-party libraries and
submodules are used for selected integrations. Project ideas, interfaces, and bundled
upstream components are credited below:

* **Python** (© Python Software Foundation, [PSF License](https://docs.python.org/3/license.html)) —
  dynamic semantics, significant-whitespace syntax, and the standard-library module naming
  (`sys`, `os`, `json`, `asyncio`, ...). Rudy is an independent project: it is **not** affiliated
  with, certified by, or endorsed by the Python Software Foundation; "Python" and the Python
  logos are trademarks of the PSF.
* **CPython 3.12 runtime DLLs** (© Python Software Foundation, [PSF License](https://docs.python.org/3/license.html)) —
  the optional `import py` bridge on Windows, vendored under `third_party/python/` with its own
  license text ([`third_party/python/LICENSE-PSF.txt`](third_party/python/LICENSE-PSF.txt)) and
  provenance notes.
* **Crafting Interpreters (clox) — Robert Nystrom** ([MIT](https://github.com/munificent/craftinginterpreters)) —
  the classic bytecode-compiler + stack-VM architecture tradition that Rudy's core interpreter
  follows.
* **PyTorch** (BSD-3-Clause) & **NumPy** (BSD-3-Clause) — the `torch`, `torch.linalg`, and `nn`
  APIs mirror their well-known interfaces so Python users feel at home; every kernel underneath
  is 100% native C11 / CUDA / AVX2.
* **QuickJS-NG** (MIT) — the embedded JavaScript engine behind `import quickjs` / `import js`
  and the React SSR bridge, vendored as a git submodule at `third_party/quickjs` under its own
  license.
* **llama.cpp** (MIT) — GGUF model loading and local LLM inference, vendored as a git submodule
  at `third_party/llama.cpp` under its own license.
* **SQLite3** (Public Domain) — the embedded SQL database engine.
* **flutter doctor / npm doctor** — the inspiration for the `rudy doctor` environment auditor.

Third-party components including `third_party/quickjs`, `third_party/llama.cpp`, and
`third_party/onnxruntime` retain their **own licenses and copyright notices** and are not
relicensed under Apache-2.0. See [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
and upstream license files. Node.js packages under `examples/*/node_modules/` are local build-time
dependencies of those examples only and are never committed. Downloaded or user-supplied model
weights (GGUF/RMDL) and other model assets remain under their own upstream licenses and are **not**
relicensed under Apache-2.0. PyTorch, NumPy, QuickJS, llama.cpp,
SQLite, Flutter, npm, and other product names referenced in this repository belong to their
respective owners and are used for identification and interoperability purposes only.

## ☕ Support RudyLang

RudyLang and its companion tools are built in the open, largely on evenings and weekends.
If they save you time, a coffee is a lovely way to keep the updates coming:

[![Buy me a coffee on Ko-fi](https://img.shields.io/badge/Ko--fi-buy%20me%20a%20coffee-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/rudycity)

- **Ko-fi (one-off or monthly):** <https://ko-fi.com/rudycity>
- **Maintainer:** [@RudyCity](https://github.com/RudyCity) · <hrudy715@gmail.com>

Donations are optional and never buy support, features or roadmap influence;
the [T1/T2 support tiers](SUPPORT.md) are unchanged.

## 📜 License & Author

RudyLang is created and maintained by **Rudy Hermawan** ([@RudyCity](https://github.com/RudyCity), [hrudy715@gmail.com](mailto:hrudy715@gmail.com)).
The RudyLang-authored source is distributed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)). Copyright © 2025–2026 Rudy Hermawan. Third-party components remain under their respective licenses. See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the license and notice files (including the upstream MIT/PSF texts) are bundled with every prebuilt release archive.

Third-party trademarks belong to their respective owners; see the **Credits & Attribution**
section above for the vendored-component licensing summary.

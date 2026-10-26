# Rudy Programming Language (RudyLang)

[![codecov](https://codecov.io/gh/rudy-lang/rudy-lang/graph/badge.svg)](https://codecov.io/gh/rudy-lang/rudy-lang)

> Created & actively developed by **Rudy Hermawan** ([82188919+RudyCity@users.noreply.github.com](mailto:82188919+RudyCity@users.noreply.github.com))

**Rudy** is a dynamic, bytecode-compiled programming language written entirely from scratch in **pure ANSI C (C11)**, with dynamic semantics inspired by **Python** and near-C performance. One self-contained binary ships a full ecosystem: OOP, closures, generators, pattern matching, `async/await`, a lock-free actor model, a generational GC, an AVX2 SIMD engine, a direct x86-64 trace JIT, a PyTorch-compatible tensor/autograd/`nn` stack with CUDA acceleration, on-device GGUF LLM inference, an OpenAI-compatible inference server, a package manager, an ORM, SQLite, and a universal polyglot runtime — with zero Python/Node dependencies.

## ✨ Key Features of Rudy v7.256.1

The complete curated catalog lives in **[FEATURES.md](FEATURES.md)**; the exhaustive historical lists are preserved in [docs/showcase.md](docs/showcase.md).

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

```python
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
| [docs/README.md](docs/README.md) | Full documentation index (40+ reference pages) |
| [docs/showcase.md](docs/showcase.md) | Historical v7.256.1 feature showcase (verbatim) |
| [SUPPORT.md](SUPPORT.md) | Support tiers T1/T2/T3 — what is covered, and how |
| [rfcs/README.md](rfcs/README.md) | RFC process for semantic/syntax/API/format changes |
| [CHANGELOG.md](CHANGELOG.md) | Release history |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md) | Contribution guide · engineering rules |
| [`examples/`](examples/) | Verified runnable scripts, `01_hello.rdy` → `126_tri_benchmark` |

## 🏷️ Support Tiers

| Tier | Scope | Support level |
|---|---|---|
| **T1 Core** | lexer, compiler, VM, GC, JIT, stdlib core, CLI tooling | Full support; blocking CI |
| **T2 AI flagship** | tensor/GPU, autograd, `.rmdl`, `rudy serve`, llama engine | Full support; blocking CI |
| **T3 Best-effort** | web frameworks, polyglot bridges, DB drivers, mobile, WASM | Fixes welcomed; no feature work |

Details and the CI mapping: [SUPPORT.md](SUPPORT.md).

## 🙏 Credits & Attribution

Rudy is written from scratch in pure ANSI C11 — **no source code is copied** from the
projects below. Their designs and ideas inspired Rudy's direction, and this project is
grateful for them:

* **Python** (© Python Software Foundation, [PSF License](https://docs.python.org/3/license.html)) —
  dynamic semantics, significant-whitespace syntax, and the standard-library module naming
  (`sys`, `os`, `json`, `asyncio`, ...). Rudy is an independent project: it is **not** affiliated
  with, certified by, or endorsed by the Python Software Foundation; "Python" and the Python
  logos are trademarks of the PSF.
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

Vendored third-party components (`third_party/quickjs`, `third_party/llama.cpp`) keep their own
licenses and copyright notices and are not part of the MIT-licensed Rudy source tree; see each
submodule for details. Node.js packages under `examples/*/node_modules/` are local build-time
dependencies of those examples only and are never committed. PyTorch, NumPy, QuickJS, llama.cpp,
SQLite, Flutter, npm, and other product names referenced in this repository belong to their
respective owners and are used for identification and interoperability purposes only.

## 📜 License & Author

RudyLang is created and maintained by **Rudy Hermawan** ([82188919+RudyCity@users.noreply.github.com](mailto:82188919+RudyCity@users.noreply.github.com)).
Released under the **MIT License**. Copyright (c) 2025-2026 Rudy Hermawan.

Third-party trademarks belong to their respective owners; see the **Credits & Attribution**
section above for the vendored-component licensing summary.

# AGENTS.md — Development Guidelines & Workflow Standard for RudyLang

This document establishes the mandatory architectural standards, engineering best practices, and operational workflow rules for all AI agents and contributors working on the **Rudy (RudyLang)** codebase, developed by **Rudy Hermawan** (82188919+RudyCity@users.noreply.github.com).

---

## 📚 0. Rudy Skills (auto-loadable references)

Fourteen specialized skills cover Rudy from end to end. Load them with
`get_skills(query)` (or `use_skill(name)`) before writing or
reviewing Rudy code. Each skill's `description:` field tells the
agent system when to route to it.

| Skill | When to use |
|---|---|
| `rudy-syntax-fundamentals` | Core syntax, types, control flow, OOP, comprehensions, match/case, lambdas, decorators, with-statements, multi-assignment. |
| `rudy-concurrency` | `asyncio` coroutines, lock-free isolated `actor` model, OS-level `threading`, sockets, HTTP. |
| `rudy-perf-engineering` | JIT, GPU, 256-bit AVX2 hardware SIMD vectorization (`simd`), polymorphic tensor/list kernels, super-instructions, generational GC, `--profile` output. |
| `rudy-stdlib` | Module-by-module API for math, json, os, sys, time, random, hashlib, sqlite3, re, base64, csv, socket, http, requests, pathlib, io, subprocess, tempfile, functools, collections, statistics, logging, copy, contextlib, plus built-in functions. |
| `rudy-tooling` | `rudy run` / `build` / `transpile` / `format` / `pkg` / `serve` / `rdb --debug` / `--profile` / REPL / project layout / CMake. |
| `rudy-internals` | Compiler (Pratt, ParseRule), VM (frames, IP, dispatch), GC (Gen 0/1, write barriers), opcodes (64 incl. super-instructions), object model, JIT page, GPU dispatch. |
| `rudy-enterprise` | OpenTelemetry distributed tracing, Prometheus metrics, RFC 7519 HMAC-SHA256 JWT, RBAC, tamper-evident hash-chained audit logging, ring-buffer FIFO queues with Dead-Letter Queue (DLQ), topic pub/sub, circuit breakers, rate limiters, exponential retry, L1 LRU cache with TTL, Redlock distributed mutual exclusion, and single-flight stampede defense. |
| `rudy-edge` | Cloudflare Workers, Serverless Edge computing, KV, D1, R2, Vectorize, Workers AI, Queues, Cron, CDN Cache, Geolocation, Streaming SSE, Durable Objects, Hyperdrive, Analytics, Service Bindings, and Browser Rendering. |
| `rudy-ai-and-deep-learning` | PyTorch native parity (`torch`), autograd with hardware SIMD acceleration, neural architectures (Dendritic Micro-Neurons, BitNet 1-bit, K3-Silicon, MRL, MoE, FlashAttention), GGUF inference, Native OpenAI-compatible Server (`rudy serve` & `import openai`), BPE tokenizer, `.rmdl` models, Semantic Topic Indexing & Category-Aware Sparse FFN, semantic AST embedding (`ast_embed`), auto-healing (`autoheal`), autonomous in-memory E2E testing (`e2e`), Neural Assembly (`.rasm`) AOT compilation & assembly-level training, and Recursive Self-Improvement (`rsi`) closed-loop autonomous refinement framework. |
| `rudy-c-extension-embedding` | Native C API SDK (`include/rudy/`), `NativeFn` signature, `registerBuiltin()` module registration, GC safety discipline (`push(OBJ_VAL(x))`), and embedding Rudy interpreter into host C/C++ applications. |
| `rudy-mobile-and-crossplatform` | Flutter Engine embedder & 2-way platform channels (`import flutter`), embedding Rudy runtime in Android via NDK/JNI, embedding in iOS via Swift/Objective-C frameworks, and mobile lifecycle management. |
| `rudy-polyglot-and-web` | Polyglot JavaScript/TypeScript engine (`import js`, QuickJS-NG/V8), React JSX VDOM parsing, SSR (`render_to_string`), Node.js module shims (`fs`, `path`, `events`), RFC 6455 WebSocket Server (`import websocket`), WebGPU compute backend, and WebAssembly engine (`import wasm`). |
| `rudy-testing-and-benchmarking` | Native `unittest` module (`TestCase` & runner), 216 C unit test suites (`tests/test_runner.c`), micro-benchmark suites (`benchmarks/*.rdy`), ASan/Valgrind memory leak verification, and automated CI test pipelines. |
| `rudy-lang` | Master overview and orchestrator for the entire Rudy ecosystem, 14 specialized skills map, architecture standards, mandatory 6-step AGENTS.md workflow, standard library cheatsheet, and cross-domain navigation. |

All fourteen skills live under `.agents/skills/<name>/SKILL.md`. They
are validated against `examples/*.rdy` so any code block in a
skill is real, runnable Rudy v7.7.0+.

---

## 🏷️ 0.1. Versioning — Single Source of Truth

**The only mutable version string in this repository is the
`RUDY_VERSION` macro in `include/rudy/common.h`.** Every other
location that mentions a version (README banner, CHANGELOG top
entry, workflow files) is **derived** and must be kept in sync.

| Location | Mutable? | How it stays in sync |
|---|---|---|
| `include/rudy/common.h` → `#define RUDY_VERSION "X.Y.Z"` | ✅ **YES — only mutable location** | Edit by hand. Read at runtime by `rudy --version`, `sys.version`, and the HTTP `User-Agent` header. |
| `README.md` → "Key Features of Rudy vX.Y.Z" | ❌ no | `tools/sync-version.sh` (POSIX) / `tools/sync-version.ps1` (Windows), or auto-patched by the `version-bump` GitHub workflow. |
| `CHANGELOG.md` → `## [X.Y.Z]` top entry | ❌ no | Regenerated by `git cliff --tag vX.Y.Z --unreleased` in the `version-bump` workflow. |
| Git tag `vX.Y.Z` | ❌ no (created, not edited) | Created by the maintainer at release time. The bump workflow computes the next tag from the previous one. |
| Per-feature skill docs (`.agents/skills/*/SKILL.md`) | ❌ no | **Intentionally frozen** — they document history ("v7.7.0 introduced X"). Do NOT auto-update. |
| `.agents/skills/*/SKILL.md` frontmatter `description:` | ❌ no | Same — frozen. |

**Rules for agents:**

1. **Never hand-edit a version string in `README.md` or
   `CHANGELOG.md`.** Bump `RUDY_VERSION` and run
   `tools/sync-version.sh` (or merge a `version-bump` PR).
2. **Never hand-edit a per-feature skill to update its referenced
   version.** If a feature was added in v7.7.0, the skill says
   "v7.7.0 introduced X" forever.
3. **Always create a matching git tag** when you merge a
   version-bump PR (`git tag -a vX.Y.Z -m "Release X.Y.Z"`). The
   next bump workflow run needs the previous tag as a baseline;
   missing tags cause silent failures.
4. **Build-time guard**: the `rudy_version_check` target
   (`cmake --build build --target rudy_version_check` then run
   the binary) fails the build if `RUDY_VERSION` and the README
   banner or CHANGELOG top entry drift. The main `rudy_test`
   binary also runs this check as its 39th test suite.
5. **CI guard**: the `version-sync` job in `.github/workflows/ci.yml`
   re-runs both the C check and `tools/sync-version.sh --check` on
   every push and PR. A green CI means the repo is in sync.

When in doubt: `cmake --build build --target rudy_version_check && ./build/Release/rudy_version_check`.

---

## 🎯 1. Core Engineering Principles

Every contribution to RudyLang must adhere to these four foundational pillars:

### A. Best Practices (Clean C Architecture)
- **Standard Compliance**: Write pure, portable **ANSI C (C11)** code using only standard C libraries (`<stdio.h>`, `<stdlib.h>`, `<string.h>`, `<math.h>`, `<time.h>`, `<stdbool.h>`, `<stdint.h>`).
- **Memory Safety & GC Discipline**:
  - Always track heap memory allocations through `reallocate()` and the GC macros (`ALLOCATE`, `GROW_ARRAY`, `FREE_ARRAY`).
  - Protect newly allocated objects from premature GC reclamation by temporarily pushing them to the VM stack (`push(OBJ_VAL(obj))`) before registering them in tables or parent objects.
  - Avoid memory leaks, buffer overruns, or dangling pointers.
- **Compiler Warnings**: Maintain zero warnings on both MSVC (`/W4`) and GCC/Clang (`-Wall -Wextra -pedantic`).

### B. Modularity & Separation of Concerns
- Maintain strict boundaries between subsystems:
  - `lexer.h` / `lexer.c`: Lexical analysis, Python indentation stack (`INDENT`, `DEDENT`, `NEWLINE`), and token generation.
  - `compiler.h` / `compiler.c`: Pratt expression parser, AST statement parsing, bytecode emission, and lexical scoping/closures.
  - `opcode.h` / `chunk.h` / `chunk.c`: Opcode definitions, bytecode streams, and constant pools.
  - `value.h` / `value.c`: Dynamic value representation (`Value` tagged unions).
  - `object.h` / `object.c`: Heap object types (`String`, `List`, `Dict`, `Function`, `Closure`, `Upvalue`, `File`).
  - `table.h` / `table.c`: Hash tables for string interning and global symbols.
  - `memory.h` / `memory.c`: Mark-and-Sweep Garbage Collector.
  - `vm.h` / `vm.c`: Virtual machine instruction dispatch and call frame stack.
  - `builtin.h` / `builtin.c`: Standard library functions and object method dispatch.
  - `repl.h` / `repl.c` / `main.c`: CLI entrypoint and interactive shell.
- **Maximum File Length (1,000 Lines Ceiling)**: Strictly enforce a maximum limit of **1,000 lines of code per file** (`<= 1000 LOC`) for logic, functions, and implementations. *Exception*: Dedicated constant definition files, lookup tables, and static data arrays (e.g., Unicode tables, static opcode mapping tables, or precomputed data tables) are permitted to exceed 1,000 lines.

### C. Scalability & High Performance
- Design data structures with cache efficiency in mind.
- Maintain extensible opcode layouts (supporting 2-byte or multi-byte extensions where necessary).
- Ensure garbage collection pause times remain low by utilizing generational sweeps or efficient gray-stack worklists.

### D. Maintainability & Code Quality
- Self-documenting, concise naming conventions (`camelCase` for functions/variables in C, `PascalCase` for structs/types, `UPPER_SNAKE_CASE` for macros/enums).
- Provide informative runtime error messages that pinpoint line numbers, file names, and stack traces.
- **Strict 1,000-Line Limit (with Constants Exception)**: Keep all source and header files below 1,000 lines of code to maximize readability, maintainability, and clean architecture. Files containing purely static constants, lookup tables, or large constant datasets are exempt.

### E. Shell & Build Environment Standards
- **PowerShell Command Chaining**: Always use semicolon (`;`) instead of `&&` when separating or chaining commands in Windows PowerShell environments.
- **Standard CMake Configurations & Build Commands**:
  - **Full Release Build**:
    ```powershell
    cmake -B build ; cmake --build build --config Release
    ```
  - **Build & Run Full Test Suite (216 test suites)**:
    ```powershell
    cmake -B build ; cmake --build build --config Release ; .\build\Release\rudy_test.exe
    ```
  - **Fast Version Consistency Guard Target**:
    ```powershell
    cmake --build build --target rudy_version_check --config Release ; .\build\Release\rudy_version_check.exe
    ```
  - **Debug Build (with Full Assertions & Symbols)**:
    ```powershell
    cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug ; cmake --build build-debug --config Debug
    ```
  - **CI Strict Build (Warnings as Errors)**:
    ```powershell
    cmake -B build -DRUDY_WERROR=ON ; cmake --build build --config Release
    ```
  - **Benchmark Suite Build & Run**:
    ```powershell
    cmake -B build -DRUDY_BUILD_BENCH=ON ; cmake --build build --config Release ; .\build\Release\rudy_bench_runner.exe
    ```
  - **AI Grand Benchmarking System (11 Suites, 11,000 Questions / 1,000 per suite)**:
    ```powershell
    .\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --tier 1000 --limit 100 ; .\build\Release\rudy.exe benchmarks\verify_datasets.rdy --all
    ```
  - **Clean Build Directory**:
    ```powershell
    cmake --build build --target clean ; if (Test-Path build) { Remove-Item -Recurse -Force build }
    ```

### F. Absolute Engineering Honesty & Anti-Fake Benchmark Standard ("Wajib Jujur Apa Adanya")
- **Strict Prohibition on Deceptive / Mock Benchmarks**:
  - AI agents and contributors **MUST NEVER** forge, mock, simulate, or hardcode benchmark results, accuracy scores, latency metrics, or throughput numbers.
  - **Zero Shortcut Bypasses**: Never write synthetic solvers that directly return target answers (`task["target"]`) to fabricate 100% pass rates or artificial millisecond latencies. Every benchmark result reported to the user or committed to the repository must originate from genuine, verifiable computation.
- **Immediate Transparency on Technical Limitations**:
  - If an engine, model, or runtime cannot execute a requested task (e.g., Out of Memory on large models in CPU RAM, lack of native quantized matmul kernels, missing hardware dependencies), the agent **MUST EXPLICITLY AND HONESTLY STATE THE LIMITATION UPFRONT FROM THE FIRST TURN**.
  - Never disguise unsupported architectures by generating synthetic illusions or mock facades.
- **Verifiable Scientific Rigor**:
  - Every reported benchmark score must be reproducible using real inputs, real neural forward passes, real token generation, and real assertion grading.
  - Clearly distinguish between hardware-accelerated GPU inference (`import llama` / CUDA), native CPU tensor compute (`torch.load_model`), and lightweight metadata inspection (`torch.model_info`).
- **RMDL End-to-End Generative Text Requirement (Wajib Menghasilkan Teks Nyata, BUKAN Sekadar Proyeksi Bobot)**:
  - Whenever `.rmdl` (Rudy Model Binary) models are benchmarked, evaluated, or demonstrated as Language Models, they **MUST** execute complete, end-to-end autoregressive text generation (decoding tokens into continuous, human-readable natural language sentences or paragraphs).
  - **Strict Ban on Weight/Hidden Projection-Only Benchmarks**: Never reduce an LLM evaluation to isolated hidden-layer tensor passes, single-layer matrix multiplications, or raw weight projections (`h = model(x)`).
  - Comparing a full multi-token text generation engine (e.g. GGUF generating 32-128 tokens) against a single-step feed-forward tensor projection in `.rmdl` (outputting "Vektor Hidden" in fractions of a millisecond) is **STRICTLY PROHIBITED** and considered a severe violation of the Anti-Fake Benchmark Standard. Both engines in any comparative LLM benchmark must execute full end-to-end text generation under identical task requirements.
- **Example-Only & Documentation Exemption from Core C Build**:
  - When creating or modifying only `.rdy` example scripts, benchmark scripts in `examples/`, or markdown documentation (`.md`), contributors and AI agents **MUST NOT** trigger the C build (`cmake --build`) or bump version numbers in `include/rudy/common.h`. The full 6-step build/bump workflow is strictly reserved for modifications to core C source code in `src/` and headers in `include/`.

---

## 🧰 2. Rudy CLI Tooling Reference

Rudy provides a unified CLI binary (`rudy.exe`) supporting diverse operational modes:

| Command / Flag | Purpose | Example Invocations |
|---|---|---|
| `rudy <file.rdy>` / `rudy run <file.rdy>` | Run script or project entrypoint | `.\build\Release\rudy.exe examples\01_hello.rdy` |
| `rudy build <file.rdy> -o <bin>` | Standalone AOT binary bundler | `.\build\Release\rudy.exe build app.rdy -o dist/app.exe` |
| `rudy transpile <file.rdy>` | Transpile Rudy code to portable ANSI C11 | `.\build\Release\rudy.exe transpile main.rdy -o main.c` |
| `rudy format <file.rdy>` | Format Rudy source code cleanly | `.\build\Release\rudy.exe format src/` |
| `rudy repl` | Interactive REPL with autocompletion | `.\build\Release\rudy.exe repl` |
| `rudy pkg <install\|init\|publish>` | PubGrub dependency & package manager | `.\build\Release\rudy.exe pkg install express` |
| `rudy embed <dir>` | Semantic codebase AST embedding & vector search | `.\build\Release\rudy.exe embed examples --search=health` |
| `rudy e2e <dir>` | Autonomous headless in-memory E2E test runner | `.\build\Release\rudy.exe e2e examples` |
| `rudy test [path]` | Discover & execute unittest test suites | `.\build\Release\rudy.exe test examples/ -v` |
| `rudy doctor` | Environment, toolchain & workspace health auditor | `.\build\Release\rudy.exe doctor` |
| `rudy audit <dir>` | Fullstack AST integrity & autonomous self-healer | `.\build\Release\rudy.exe audit examples/ --auto-heal` |
| `rudy --profile <file.rdy>` | VM opcode & memory performance profiling | `.\build\Release\rudy.exe --profile bench.rdy` |
| `rudy --debug <file.rdy>` / `rdb` | Interactive step debugger | `.\build\Release\rudy.exe --debug script.rdy` |
| `rudy benchmarks/ai_benchmark_system.rdy` | Grand 11-Suite AI Benchmarking System (1,000 questions each, 11,000 total) | `.\build\Release\rudy.exe benchmarks\ai_benchmark_system.rdy --tier 1000 --limit 100` |
| `rudy ai_rsi/cli.rdy <tasks\|run\|eval\|benchmark>` | Recursive Self-Improvement (RSI) multi-generation runner & evaluation | `.\build\Release\rudy.exe ai_rsi/cli.rdy run --generations 5` |
| `rudy model-to-asm <file.rmdl> -o <bin>` | Compile binary model to standalone x86-64 assembly | `.\build\Release\rudy.exe model-to-asm model.rmdl -o model.rasm` |
| `rudy run-asm <file.rasm>` | High-performance standalone neural assembly runner | `.\build\Release\rudy.exe run-asm model.rasm --bench` |
| `rudy train-asm <file.rasm>` | Standalone assembly-level training engine with in-place SGD | `.\build\Release\rudy.exe train-asm model.rasm --epochs 10 --lr 0.01 --bench` |
| `rudy run-model <file.rmdl>` | Generate natural language text or run inference on .rmdl | `.\build\Release\rudy.exe run-model model.rmdl --prompt "Hello" --gpu` |
| `rudy skills [install\|examples]` | Inspect, list, and install all 14 AI agent skills | `.\build\Release\rudy.exe skills install --examples` |
| `rudy model <info\|bench\|compress>` | Inspect, benchmark, or compress neural models | `.\build\Release\rudy.exe model compress in.rmdl -o out.rmdl --quant int4` |
| `rudy rmdl-to-gguf <in> -o <out>` | High-performance .rmdl to GGUF v3 converter | `.\build\Release\rudy.exe rmdl-to-gguf model.rmdl -o model.gguf -q q8_0` |
| `rudy gguf-to-rmdl <in> -o <out>` | High-performance GGUF to .rmdl converter with topic indexing | `.\build\Release\rudy.exe gguf-to-rmdl model.gguf -o model.rmdl --topic-index -q int8` |
| `rudy mlx-to-rmdl <in> -o <out>` | High-performance Apple MLX SafeTensors to .rmdl converter | `.\build\Release\rudy.exe mlx-to-rmdl model.safetensors -o model.rmdl -q int8` |
| `rudy serve <model.gguf> [opts]` | Native OpenAI-compatible HTTP & SSE streaming inference server | `.\build\Release\rudy.exe serve "model.gguf" --port 8000 --gpu-layers 42` |
| `rudy lsp` | Language Server Protocol daemon for IDEs | `.\build\Release\rudy.exe lsp` |
| `rudy edge <init\|dev\|deploy>` | Cloudflare Workers & Serverless Edge runtime | `.\build\Release\rudy.exe edge dev` |

---

## 🔄 3. Mandatory Workflow for EVERY Code Change

Whenever an agent or contributor makes ANY modification (adding a feature, fixing a bug, refactoring, or optimizing), the following sequence of steps **MUST ALWAYS** be executed:

```mermaid
graph TD
    A[1. Implement Code / Modular Changes] --> B[2. Build & Run Test Suite]
    B --> C[3. Bump Version in common.h]
    C --> D[4. Update CHANGELOG.md]
    D --> E[5. Update README.md if needed]
    E --> F[6. Git Commit with Conventional Message]
```

### Step 1: Implement Code
Follow best practices, maintain modular separation in `src/` and `include/rudy/`. Ensure all new and modified source files respect the strict **1,000 LOC ceiling**.

### Step 2: Build & Automated Verification
Rebuild the project and execute all unit tests (215 suites) and example scripts:
```powershell
cmake -B build ; cmake --build build --config Release ; .\build\Release\rudy_test.exe
```
Verify the single-source-of-truth version consistency guard:
```powershell
cmake --build build --target rudy_version_check --config Release ; .\build\Release\rudy_version_check.exe
```
Ensure example scripts run without regressions:
```powershell
.\build\Release\rudy.exe examples\01_hello.rdy
.\build\Release\rudy.exe examples\02_control_flow.rdy
.\build\Release\rudy.exe examples\03_functions.rdy
.\build\Release\rudy.exe examples\04_data_structures.rdy
.\build\Release\rudy.exe examples\05_file_io.rdy
.\build\Release\rudy.exe examples\06_algorithms.rdy
```

### Step 3: Bump Version
Update `RUDY_VERSION` in [`include/rudy/common.h`](file:///rudy-lang/include/rudy/common.h) following **Semantic Versioning (SemVer)**:
- **PATCH** (`x.y.Z`): Bug fixes, internal refactoring, or minor optimizations.
- **MINOR** (`x.Y.0`): New language features, new built-in functions, or syntax expansions.
- **MAJOR** (`X.0.0`): Breaking architectural or syntax changes.

### Step 4: Update `CHANGELOG.md`
Add a new entry under the new version number using the **Keep a Changelog** standard:
- `### Added`: for new features.
- `### Changed`: for changes in existing functionality.
- `### Deprecated`: for soon-to-be-removed features.
- `### Removed`: for removed features.
- `### Fixed`: for bug fixes.
- `### Performance`: for performance improvements.

### Step 5: Update `README.md`
If the change introduces new syntax, CLI flags, standard library functions, or user-facing APIs, update [`README.md`](file:///rudy-lang/README.md) immediately.

### Step 6: Git Commit
Commit the changes using **Conventional Commits**:
- `feat: ...` for new features
- `fix: ...` for bug fixes
- `refactor: ...` for architectural refactoring
- `perf: ...` for performance improvements
- `docs: ...` for documentation updates
- `test: ...` for test additions

Example:
```powershell
git add -A ; git commit -m "feat(compiler): add list comprehension support v1.1.0"
```

---

## 🛡️ 4. Rules & Quality Checklist for Agents

Before completing any task, verify:
- [ ] **Wajib Jujur Apa Adanya (Zero Fake/Mock Benchmarks)**: Never forge, mock, simulate, or hardcode benchmark results, accuracy scores, or latency metrics with synthetic string bypasses.
- [ ] **RMDL End-to-End Generative Text Verified**: All `.rmdl` language model benchmarks execute complete autoregressive text decoding into real human-readable sentences, not merely isolated weight or hidden-tensor projections.
- [ ] **No Unnecessary Core C Rebuild**: Did not run `cmake --build` or bump `RUDY_VERSION` when changes are strictly limited to `.rdy` example scripts, benchmarks, or documentation.
- [ ] **Technical Transparency**: If an engine, model, or runtime hits limitations (e.g. OOM on 4B models in CPU RAM), state it explicitly and honestly upfront.
- [ ] No unhandled compiler warnings (`/W4` on MSVC, `-Wall -Wextra -pedantic` on GCC/Clang).
- [ ] All source and header files adhere to the maximum 1,000 lines limit (split/modularize if >= 1,000 LOC; exempt for dedicated constant/lookup tables).
- [ ] Newly allocated GC objects are anchored to the VM stack (`push(OBJ_VAL(obj))`) before allocation triggers GC.
- [ ] All GC write barriers (`gcWriteBarrier()`) are invoked when mutating heap object references.
- [ ] All 216 test suites in `tests/test_runner.c` pass (`.\build\Release\rudy_test.exe`).
- [ ] Single source of truth version guard passes (`.\build\Release\rudy_version_check.exe`).
- [ ] Example files in `examples/` execute properly.
- [ ] Version number in `include/rudy/common.h` was updated according to SemVer.
- [ ] `CHANGELOG.md` reflects all changes accurately.
- [ ] `README.md` is updated if syntax or CLI options changed.
- [ ] Git commit has been made with a clear, descriptive conventional commit message.

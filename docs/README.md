# RudyLang Official Documentation

Authoritative reference manual, architectural specifications, and module guides for **RudyLang**, developed by **Rudy Hermawan** ([hrudy715@gmail.com](mailto:hrudy715@gmail.com)).

---

## 📚 Documentation Index

### 0. Project Overview & Process

| Document | Topic & Scope |
|---|---|
| [`../FEATURES.md`](../FEATURES.md) | Curated feature catalog — what Rudy ships, by subsystem. |
| [`../GRAND_PLAN.md`](../GRAND_PLAN.md) | Auditable four-phase development checklist, acceptance criteria, evidence links and blockers. |
| [`production-readiness.md`](production-readiness.md) | Production-readiness ledger: locally verified gates, open core defects and unverified safety/distribution gates. |
| [`repository-layout.md`](repository-layout.md) | Directory organization and safe archival of generated root artifacts. |
| [`inspirations.md`](inspirations.md) | Programming language inspirations, design references, interoperable ecosystems and attribution boundaries. |
| [`riset-rune-rs.md`](riset-rune-rs.md) | Catatan studi arsitektur Rune (VM stack, bytecode, disiplin kode) dan pelajarannya untuk Rudy. |
| [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) | Third-party component inventory, redistribution checklist and bundled license texts. |
| [`../SUPPORT.md`](../SUPPORT.md) | Support tiers T1/T2/T3: coverage contract and CI mapping. |
| [`../SECURITY.md`](../SECURITY.md) | Security policy: disclosure channels, response targets, JIT W^X guarantee, `.rmdl` threat model, artifact verification. |
| [`../rfcs/README.md`](../rfcs/README.md) | RFC process for semantic/syntax/API/format changes (template + index). |
| [`../MAINTAINERS.md`](../MAINTAINERS.md) | Co-maintainership charter: area-lead charters, merge rights, escalation, label taxonomy. |
| [`../GOOD_FIRST_ISSUES.md`](../GOOD_FIRST_ISSUES.md) | Standing ten-item entry queue with per-item definitions of done. |
| [`onboarding.md`](onboarding.md) | Maintainer onboarding path: build, gate inventory, skills tour, first change, RFC triggers. |
| [`showcase.md`](showcase.md) | Historical v7.256.1 feature showcase (pre-restructure README; encoding and contact refreshed). |

### 1. Core Language & Grammar
| Document | Topic & Scope |
|---|---|
| [`grammar.ebnf`](grammar.ebnf) | Canonical ISO EBNF grammar — the single source of truth for syntactic grammar rules. |
| [`grammar.md`](grammar.md) | Plain-English walkthrough of the language grammar, with cross-references to examples. |
| [`types.md`](types.md) | Type system, gradual type annotations, integer coercions, overflow, and equality semantics. |
| [`records.md`](records.md) | Compact fixed-schema `record` types with low memory overhead and linear attribute access. |
| [`dataframe.md`](dataframe.md) | High-performance columnar `DataFrame` engine with vectorized scans and zero-copy slicing. |

### 2. Concurrency, Tooling & Developer Experience
| Document | Topic & Scope |
|---|---|
| [`actor.md`](actor.md) | Lock-free isolated actor model, message mailboxes, supervisors, and channels. |
| [`build.md`](build.md) | Standalone single-binary compiler and bundler (`rudy build`). |
| [`format.md`](format.md) | Built-in zero-dependency AST code formatter (`rudy format`). |
| [`package-manager.md`](package-manager.md) | Dependency manager (`rudy pkg`), `rudy_package.json`, lockfiles, and package registry. |
| [`debugger.md`](debugger.md) | Interactive debugger (`rudy --debug`) and the `(rdb)` prompt. |
| [`profiler.md`](profiler.md) | Opcode profiler and instruction hotspot analyzer (`rudy --profile`). |
| [`coverage.md`](coverage.md) | Automated line/branch code coverage testing and gcov/lcov reporting. |
| [`tooling.md`](tooling.md) | Comprehensive CLI suite, `--disassemble`, `--dump-ast`, and benchmark runner. |

### 3. High Performance & Virtual Machine Internals
| Document | Topic & Scope |
|---|---|
| [`jit.md`](jit.md) | Just-In-Time native x86-64 machine code compiler, loop hot-counters, and tier-1 promotion. |
| [`gc.md`](gc.md) | Generational mark-and-sweep garbage collector, nursery Gen-0, old-gen, and write barriers. |
| [`opcodes.md`](opcodes.md) | 64 bytecode instruction specifications, stack effects, and super-instructions. |
| [`vm-instruction-budget.md`](vm-instruction-budget.md) | Opt-in hard cap on executed VM instructions: CLI flag, environment variable, C API, and uncatchable abort semantics. |
| [`recursion-limit.md`](recursion-limit.md) | Python-style `sys.getrecursionlimit()` / `sys.setrecursionlimit(n)` call-depth guard and `RecursionError` classification. |
| [`ffi.md`](ffi.md) | Dynamic Foreign Function Interface (`import ffi`) for loading native C `.so`/`.dll` libraries. |
| [`gpu.md`](gpu.md) | Tensor SIMD AVX2 acceleration and GPU matrix operations (`import gpu`). |
| [`webgpu.md`](webgpu.md) | GPU compute through the vendored wgpu-native runtime (WGSL, storage buffers, read-back) with a simulated fallback (`import webgpu`). |

### 4. AI, Deep Learning & LLM Runtime
| Document | Topic & Scope |
|---|---|
| [`torch.md`](torch.md) | PyTorch-compatible Tensor runtime, factory functions, CUDA acceleration, and operations. |
| [`autograd.md`](autograd.md) | Dynamic reverse-mode Automatic Differentiation DAG and `.backward()` gradient engine. |
| [`nn.md`](nn.md) | Deep learning framework (`torch.nn`, `optim`, `DataLoader`, LoRA PEFT, BitLinear, SafeTensors). |
| [`gguf.md`](gguf.md) | On-device GGUF Large Language Model inference (Qwen 2.5, LLaMA 3, 4-bit quantization). |

### 5. Universal Polyglot, Web & Mobile
| Document | Topic & Scope |
|---|---|
| [`polyglot.md`](polyglot.md) | QuickJS JavaScript/JSX bridge, Node/Bun module shims, and Dart/Flutter delegation. |
| [`wasm.md`](wasm.md) | WebAssembly (`.wasm`) binary decoder & instantiator: section table and export listing (no function invocation). |
| [`mobile.md`](mobile.md) | Mobile device bridge (platform/is_mobile real; battery, screen and haptics simulated on desktop) and Flutter message channel. |
| [`cloudflare-workers.md`](cloudflare-workers.md) | Cloudflare Workers & Serverless Edge runtime, KV, D1, R2, Vectorize, AI, Queues, Cron, CDN Cache, Durable Objects. |

### 6. Systems, Databases & Embedder SDK
| Document | Topic & Scope |
|---|---|
| [`orm.md`](orm.md) | Schema/DDL helpers, migration registry and mutable SQL QueryBuilder (CRUD runs through `sqlite3`). |
| [`psutil.md`](psutil.md) | Real-time system and process telemetry (CPU, RAM, Disks, Network, ASCII curves). |
| [`embed.md`](embed.md) | Embedding Rudy in host C/C++ applications via the `rudy_embed.h` SDK. |
| [`stdlib.md`](stdlib.md) | Master reference for all 70+ built-in standard library modules. |

---

## 🔒 Documentation Standards & Conventions

Every document in this directory adheres to the following principles:
1. **Authoritative Ground Truth**: Documentation accurately reflects the C11 source code.
2. **Runnable Rudy Examples**: Code snippets use valid Rudy syntax and can be executed with `rudy script.rdy`.
3. **Strict Modularity**: Kept concise, modular, and cross-linked with `See also` sections.
4. **Safety Disclosures**: Explicitly documents memory safety, concurrency models, and security boundaries.

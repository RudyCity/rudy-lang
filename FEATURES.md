# Rudy Feature Catalog

One-page, curated map of what **Rudy v7.256.1** ships, organized by
subsystem. Each section names its support tier (see [SUPPORT.md](SUPPORT.md))
and links the authoritative reference pages in the
[documentation index](docs/README.md). The exhaustive historical feature
lists are preserved verbatim in [docs/showcase.md](docs/showcase.md); raw
release history lives in [CHANGELOG.md](CHANGELOG.md).

---

## 1. Language Core — **T1**

The Python-style surface, implemented on a hand-written lexer + recursive-descent
compiler + stack VM, all pure ANSI C11.

- Significant-whitespace blocks, `class` OOP with inheritance and hidden-classes-lite
  attribute storage, closures, lambdas, decorators, generators, pattern matching,
  `with` context managers, multi-assignment, comprehensions
- Gradual typing: annotations, coercions, equality semantics ([docs/types.md](docs/types.md))
- Compact `record` types with flat memory layout ([docs/records.md](docs/records.md))
- Columnar `DataFrame` engine with vectorized scans ([docs/dataframe.md](docs/dataframe.md))
- Canonical grammar: [docs/grammar.ebnf](docs/grammar.ebnf) · plain-English tour ([docs/grammar.md](docs/grammar.md))

## 2. Concurrency — **T1**

- `asyncio`-style coroutines with `async`/`await`
- Lock-free isolated actor model: mailboxes, supervisors, channels ([docs/actor.md](docs/actor.md))
- OS `threading` module with locks and joins

## 3. VM & Performance Engine — **T1**

- 64-opcode bytecode set with super-instructions and fused conditional jumps
  ([docs/opcodes.md](docs/opcodes.md))
- **Trace JIT**: back-edge counters → recorded linear trace → native x86-64 loop
  with entry type guards and side-exit trampolines; `-X no-jit` / `--no-jit`
  kill-switch, `RUDY_JIT_DEBUG` diagnostics ([docs/jit.md](docs/jit.md))
- Generational mark-and-sweep GC: Gen-0 nursery, old-gen promotion, write barriers,
  `DEBUG_STRESS_GC` stress mode ([docs/gc.md](docs/gc.md))
- AVX2 256-bit SIMD elementwise kernels, 64-byte aligned in-place arithmetic ([docs/gpu.md](docs/gpu.md))
- Neural Assembly (`.rasm`): AOT compiler + SIMD AVX2 runner ([docs/neural_assembly_research.md](docs/neural_assembly_research.md))
- Opcode profiler and instruction hotspot analysis (`rudy --profile`, [docs/profiler.md](docs/profiler.md))

## 4. AI / Deep Learning Flagship — **T2**

- **PyTorch-compatible tensor engine** (`import torch`): factories, elementwise math,
  comparisons, reductions, slicing/wrangling, `torch.linalg` decompositions (QR,
  Cholesky, SVD, pinv, inv, det), 100% method dispatch ([docs/torch.md](docs/torch.md))
- **Reverse-mode autograd**: dynamic DAG, `loss.backward()`, GPU-first graph ([docs/autograd.md](docs/autograd.md))
- **`nn` framework**: Linear/Conv/Pool/RMSNorm/LayerNorm/Embedding, modern activations,
  full loss family, optimizers (SGD/AdamW), LR schedulers, `DataLoader` ([docs/nn.md](docs/nn.md))
- **CUDA acceleration**: `@`/matmul GEMM (cuBLAS opt-in f64), device elementwise,
  flash-attention route, GPU residency persistence with VRAM budget + LRU eviction
- **Quantization / compression (5 pillars)**: INT4/INT8/Q8_0 quantization, pruning,
  low-rank factorization, distillation, KV-cache quant — unified CLI
- **GGUF LLM inference**: Qwen/LLaMA-class models, `.rmdl` native format with
  strict versioning ([docs/gguf.md](docs/gguf.md), [docs/rmdl-spec.md](docs/rmdl-spec.md))
- **OpenAI-compatible serving**: `rudy serve` — chat completions, SSE streaming,
  embeddings, GPU layer offload, hardened HTTP surface ([docs/serving.md](docs/serving.md))
- **`rsi` — Recursive Self-Improvement**: autonomous multi-generation training loops,
  preference datasets, native DPO, LoRA fusion, HTML telemetry dashboards

## 5. Standard Library & Data — **T1 core / T3 drivers**

- **SQLite3** loaded at runtime (`winsqlite3.dll` / `libsqlite3`): bound `?` parameters, persistence, full SQL; in-memory subset fallback ([docs/orm.md](docs/orm.md))
- **ORM**: model CRUD (`save`/`find`/`all`/`count`/`update`/`delete`), parameterized QueryBuilder, persistent migrations with `status`/`rollback`; **real transactions** (`db.begin/commit/rollback`, savepoints) and a bounded **connection pool** (`db.pool/acquire/release/stats`) that fails closed instead of faking a commit ([docs/orm.md](docs/orm.md))
- **PostgreSQL** (v3: trust/cleartext/md5/SCRAM-SHA-256), **MySQL** (protocol 41: native + caching_sha2 fast auth), **MongoDB** (OP_MSG/BSON CRUD + SCRAM-SHA-256), **Cassandra** (CQL native v4 + SASL PLAIN) and **Redis** (RESP2 + AUTH) clients open real sockets and fall back to an in-memory simulation (flagged `simulated: True` + `connect_error`) when no server is reachable
- **Neo4j** (Bolt v4.4: HELLO/RUN/PULL, PackStream) also opens a real socket; every driver falls back to a labelled simulation when unreachable
- Ergonomic **pathlib**, in-memory `StringIO`, **HTTP requests**, **SSL/TLS** ([docs/ssl-tls.md](docs/ssl-tls.md))
- System telemetry: CPU/RAM/disk/network via `psutil` ([docs/psutil.md](docs/psutil.md))
- Codecs (`csv`, `base64`, `json`), `re` regular expressions, `hashlib`, `math`,
  `statistics`, `itertools`, `functools`, `collections`, `logging`, `copy`, `tempfile` ([docs/stdlib.md](docs/stdlib.md))

## 6. Polyglot, Web & Edge — **T3**

- Embedded **QuickJS**: `import js` / `import quickjs` (isolated runtimes), JSX transpiler for `.jsx` files and React JSX SSR ([docs/polyglot.md](docs/polyglot.md))
- Universal polyglot delegation: Node.js/Bun, Dart/Flutter toolchains
- **WebAssembly MVP runtime**: parse + instantiate + `wasm.call()` (recursion, i32/i64/f32/f64) and a bounds-checked linear-memory bridge ([docs/wasm.md](docs/wasm.md))
- Async HTTP micro-framework with SSE + OpenAPI, real socket listener via `app.listen()`, server-side sessions (HMAC-signed cookie), per-client rate limiting, multipart uploads and URL-encoded forms ([docs/web-framework.md](docs/web-framework.md))
- **Cloudflare Workers** runtime: KV, D1, R2, Queues, Durable Objects ([docs/cloudflare-workers.md](docs/cloudflare-workers.md))
- Mobile device bridge: real host battery/screen metrics, no-op haptics, no camera backend; Flutter message channel ([docs/mobile.md](docs/mobile.md))
- **WebGPU compute** via vendored wgpu-native: WGSL shaders, storage buffers and read-back; simulated fallback when no adapter/library ([docs/webgpu.md](docs/webgpu.md))
- Enterprise surface: OpenTelemetry, Prometheus, JWT/RBAC, DLQ, Redlock ([docs/enterprise.md](docs/enterprise.md))
- C **FFI** for native `.so`/`.dll` loading ([docs/ffi.md](docs/ffi.md))

## 7. Tooling & Developer Experience — **T1 tooling core / T3 edges**

- **`rudy pkg`**: manifests, PubGrub resolution, SHA-256-verified lockfile, polyglot
  delegation (`npm:`/`pip:`/`go:`/`cargo:`/`composer:`/`gem:`), publish ([docs/package-manager.md](docs/package-manager.md))
- **`rudy build`**: standalone binary bundler ([docs/build.md](docs/build.md))
- Formatter, unittest runner, coverage with gcov/lcov ([docs/format.md](docs/format.md), [docs/coverage.md](docs/coverage.md))
- Interactive **debugger** `rdb` (`rudy --debug`, [docs/debugger.md](docs/debugger.md)),
  doctor environment auditor, REPL, 14 agent skills (`rudy skills`), LSP server (stub)

---

## Support-tier cross-reference

| Section | Tier | CI gate |
|---|---|---|
| 1–3 (language, concurrency, VM) | **T1 Core** | blocking: push fast-build + PR matrix |
| 4 (AI/DL flagship) | **T2 AI flagship** | blocking: PR matrix incl. CUDA paths |
| 5 (stdlib core / DB drivers) | T1 core / T3 drivers | blocking core / best-effort drivers |
| 6 (polyglot, web, edge) | **T3 Best-effort** | non-blocking |
| 7 (tooling core / edges) | T1 core / T3 edges | blocking core / best-effort edges |

Full definitions: [SUPPORT.md](SUPPORT.md).

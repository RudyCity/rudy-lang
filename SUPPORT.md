# Support Tiers

Rudy is a single project with a wide surface. Rather than over-promising,
support is declared **honestly in three tiers**. This converts the
"master of none" criticism into a published product decision: you always
know what is held to the highest bar and what is best-effort.

> Last revised: 2026-10-26. Maintainer: **Rudy Hermawan**
> ([@RudyCity](https://github.com/RudyCity) · <hrudy715@gmail.com>).

## The three tiers

### T1 — Core (full support, blocking CI)

The language itself and everything needed to build and run it reliably.

| Component | Reference |
|---|---|
| Lexer, parser, compiler, bytecode, super-instructions | [docs/grammar.md](docs/grammar.md), [docs/opcodes.md](docs/opcodes.md) |
| VM dispatch loop, values, object model | [docs/opcodes.md](docs/opcodes.md) |
| Generational GC (nursery, write barriers, stress mode) | [docs/gc.md](docs/gc.md) |
| Trace JIT + kill-switch | [docs/jit.md](docs/jit.md) |
| AVX2 SIMD engine, in-place arithmetic | [docs/gpu.md](docs/gpu.md) |
| Language core stdlib (str/list/dict/set/io/json/math/re/...) | [docs/stdlib.md](docs/stdlib.md) |
| CLI core: run, build, format, test, doctor, REPL, `rudy pkg` | [docs/tooling.md](docs/tooling.md), [docs/package-manager.md](docs/package-manager.md) |

**Contract:** regressions here are release blockers; CI fails block the
merge. Semantic, syntax, stdlib-API and bytecode changes require an RFC
first ([rfcs/README.md](rfcs/README.md)).

### T2 — AI flagship (full support, blocking CI)

The LLM/tensor stack that differentiates Rudy — treated with the same
rigor as T1 on its own paths.

| Component | Reference |
|---|---|
| `torch` / `torch.linalg` tensor engine, autograd, `nn` | [docs/torch.md](docs/torch.md), [docs/autograd.md](docs/autograd.md), [docs/nn.md](docs/nn.md) |
| CUDA dispatch paths (GEMM, elementwise, residency budget) | [docs/gpu.md](docs/gpu.md) |
| `.rmdl` format + strict version enforcement | [docs/rmdl-spec.md](docs/rmdl-spec.md) |
| GGUF loading + on-device inference | [docs/gguf.md](docs/gguf.md) |
| `rudy serve` (OpenAI-compatible API, SSE) | [docs/serving.md](docs/serving.md) |

**Contract:** flagship repros under `benchmarks/` must stay green;
quantization/inference semantics changes require an RFC.

### T3 — Best-effort (fixes welcomed, no feature work)

Broad integrations that ship, but are not allowed to destabilize the core.

| Component | Reference |
|---|---|
| Web frameworks / async HTTP surface | [docs/web-framework.md](docs/web-framework.md) |
| React toolchain, QuickJS/JSX bridge, Node/Bun/Dart delegation | [docs/polyglot.md](docs/polyglot.md) |
| Cloudflare Workers runtime | [docs/cloudflare-workers.md](docs/cloudflare-workers.md) |
| DB drivers beyond embedded SQLite — `postgres`/`mysql`/`mongo`/`cassandra`/`redis` have real TCP wire clients (v3 simple query, MySQL protocol 41, OP_MSG/BSON, CQL v4, RESP2) with an in-memory fallback; `neo4j` (Bolt) too — and ORM edge features | [docs/orm.md](docs/orm.md) |
| Mobile / Flutter bridge (real desktop telemetry; no camera backend) | [docs/mobile.md](docs/mobile.md) |
| WASM MVP execution (`wasm.call`, linear memory); WebGPU compute through the vendored wgpu-native runtime (simulated fallback) | [docs/wasm.md](docs/wasm.md), [docs/webgpu.md](docs/webgpu.md) |

**Contract:** fixes are welcomed; internal breaking changes may land with
T3 layers temporarily lagging. T3 code must never regress T1/T2 gates.
T3 components are honest about their depth: a simulated driver or a decoder
says so in its reference page rather than advertising capability it lacks.

## How CI maps to tiers

| CI job (`.github/workflows/`) | Gates |
|---|---|
| `ci.yml` push fast-build (Linux/GCC, ~2 min) | **T1** compile + core tests |
| `ci.yml` PR matrix (Windows, macOS, ASan, fuzz, coverage) | **T1 + T2** full gates |
| `bench.yml` nightly benchmarks | perf regression *advisory* (T1 hot paths) |
| `fuzz.yml` differential fuzzing | **T1** semantic parity vs CPython |

## Reporting issues

Open a GitHub issue and use the templates — `bug_report.md` asks for the
affected **support tier**; that single field routes the report to the right
backlog. Security-relevant findings should go to the maintainer directly
rather than through a public issue.

## What "support" means here (honest SLA)

This is a single-maintainer open-source project: there are **no paid SLAs
or response-time guarantees** at any tier. The tiers define *engineering
priorities and CI strictness*, not contractual response times.

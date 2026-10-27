# The Lightest LLM Runtime

*Part 3 of "Building a Language and an LLM Runtime in C11" — a frozen model format, an OpenAI-compatible server, and one executable.*

**Status:** draft, October 2026 · **Reading time:** ~10 min · **Sources:** `docs/rmdl-spec.md`, `docs/serving.md`, `docs/build.md`, `docs/gguf.md`, `docs/EDGE_AI_RUNTIME.md`, `benchmarks/benchmark_report_tri_biological.md`

---

The current LLM deployment stack looks like this: a Python environment, a
CUDA toolkit, several gigabytes of framework wheels, a model loader, a
web framework, and a prayer that the versions agree. It works — until you
try to ship it to a machine without a package manager, an air-gapped
network, or a container you want to keep small.

RudyLang's answer is a runtime where the *whole serving story* is one
executable. This post describes the three layers that make that true —
script bundling, the HTTP serving layer, and the native `.rmdl` model
format — and then publishes the benchmark numbers, including the ones we
lose.

## Layer 1: one exe, by construction

`rudy build` produces a self-contained executable by appending the
compiled bytecode of a script to a copy of the interpreter binary, then
writing an 8-byte payload size plus the ASCII marker `RDYCTAIL` at the
end (`docs/build.md`; the bundler is `buildStandaloneExecutable` in
`src/main.c`, the self-check is `checkAndRunEmbeddedPayload` in
`src/repl.c`). At startup the interpreter reads *its own file*, checks
the trailing marker, and executes the embedded payload if present — or
behaves as a normal `rudy` if not.

The verified behavior table records a **208 KB** `hello.exe`. The whole
stdlib rides along — FFI, actors, asyncio, GPU, JIT, SQLite, regex, HTTP
— which is the zero-dependency thesis from part 1 paying off again: there
is nothing else to bundle.

## Layer 2: `rudy serve` — an OpenAI-compatible API in the interpreter

The interpreter has an HTTP serving mode:

```
rudy serve models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8000 --host 127.0.0.1
```

What it speaks (`docs/serving.md`): `/v1/chat/completions` with JSON and
SSE streaming, `/v1/completions`, `/v1/embeddings` (single string or
array), `/v1/models`, and health endpoints — the OpenAI-compatible
surface that existing clients already know how to call. Multi-model
registries route up to 8 models by the request's `"model"` field.
Operational flags include `--api-key` (Bearer auth with a timing-safe
compare), `--rate-limit`, `--gpu-layers`, `--ctx`, and `--threads`.
Inference on GGUF models is powered by llama.cpp — one of the
*runtime-optional* native dependencies from part 1: the server degrades
gracefully when it is absent.

### The hardening story: one JSON builder to rule them all

HTTP servers in C earn their bad reputation through buffer handling, so
the serving layer concentrates all of it in one place. Every response —
success or error — is rendered by a single growable buffer, `JsonBuf`,
built on two invariants:

- **Measure first, then write.** Every append runs the two-pass pattern
  (`vsnprintf(NULL, 0, ...)` to size, then render into a grown buffer).
  Truncation is structurally impossible, and there are no fixed stack
  buffers anywhere in the response path.
- **Escaping is total.** Strings pass through a full JSON escaper
  (quotes, backslashes, control characters as `\uXXXX`); numbers
  sanitize `nan`/`inf` — which have no JSON literal — to `null`;
  out-of-memory is *sticky*: a failed allocation flips a flag and every
  later append becomes a no-op, so the request still receives a
  structured 500 envelope instead of a half-written response or a hang.

The historical bug class this eliminates is documented in the reference:
silent truncation (`char err[192]`), raw interpolation of
request-derived text into JSON (a model name containing `"` once
produced invalid JSON in the error envelope), and invalid `nan` literals
crashing strict clients. Errors share one OpenAI-shaped envelope with
typed codes (`incomplete_body`, `model_not_found`, `body_size_limit`, …)
so clients can branch on failures programmatically.

## Layer 3: `.rmdl` — a frozen, packed, mmap-friendly model format

The native container is specified in `docs/rmdl-spec.md` — **frozen at
v1**, with the doc-wins rule: if code and spec disagree, the code is
fixed. The on-disk layout:

- a **64-byte header** (magic `"RMDL"`, version, section lengths),
- semicolon key-value **metadata**,
- a **layer table** of packed 113-byte entries,
- **tensor descriptors** (name, ndim, shape[8], element count, offset),
- the **weights stream** (per-tensor encoding chosen by flags),
- an optional embedded **tokenizer vocabulary**, and a 4-byte `"ENDR"`
  trailer.

Two properties matter more than the diagram. First, every struct is
`#pragma pack(push, 1)` — **zero padding anywhere** — so offsets are
exactly what the spec says they are. Second, the readers are designed for
`mmap`: all dereferences go through `memcpy` helpers
(`rmdlReadU32/U64/F32`) rather than cast pointers, which is what makes
unaligned, mapped-file access safe and keeps the zero-copy loader honest
on any host.

The format is a hub, not an island: converters exist GGUF → RMDL and
RMDL → GGUF / MLX / safetensors (`src/ai/ai_gguf_converter.c`,
`ai_rmdl_to_mlx.c`, `ai_rmdl_to_safetensors.c`), so models move between
the native engine and the broader ecosystem in both directions.

## The numbers — including the losing ones

The repo's benchmark culture is "absolute engineering honesty — zero
fake/mock bypasses," and the tri-biological evaluation report
(`benchmarks/benchmark_report_tri_biological.md`, September 2026,
Rudy v7.228.0, Windows x64, 8 threads, NVMe-backed 256 MB neuron cache)
holds to it. Real autoregressive generation, token by token, across six
task families:

| Engine | Model size | Avg latency | Throughput |
|--------|-----------|-------------|------------|
| Baseline GGUF (Q4_K_M, llama.cpp path) | 1,676.56 MB | **1,735.5 ms/prompt** | **24.17 tok/s** |
| Rudy dense native RMDL (Q4_0) | 1,350.38 MB | 30,448.0 ms/prompt | 6.41 tok/s |
| Rudy 8-topic cortex RMDL | 1,689.38 MB | (research frontier) | — |

Read that middle row again: **the native engine is currently much slower
than the llama.cpp baseline, and we publish it anyway.** The production
path today is GGUF inference; the native RMDL engine is the research
track — structured-sparsity experiments (semantic topic indexing saving a
measured 56.2% of FLOPs at the cortex level, low-rank cerebellar
routing, dendritic micro-neuron compartments) that have not yet converted
sparsity savings into end-to-end wins at this model scale.

We think publishing losing numbers is a feature. Benchmarks that only
survive publication when they win are marketing; the point of a
committed benchmark report with a stated honesty standard is that the
next iteration has a baseline to beat.

## Why "lightest" is the right frame

Put the three layers together and the deployment story compresses to:

- **one artifact to build, sign, and copy** (ties into the artifact-signing
  security posture), 
- **no runtime environment** — no venv, no wheel hell, no
  CUDA toolkit install for the CPU path,
- **from-scratch containers** that contain a single file,
- **an OpenAI-compatible API** so no client changes,
- **a frozen format** so models outlive engine refactors, with escape
  hatches to every mainstream container.

That is what "the lightest LLM runtime" means here: not the fastest (the
table above keeps us honest), but the one with the least *everything
else* — which, for edge devices, air-gapped machines, and CI runners, is
usually the deciding constraint.

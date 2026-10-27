---
marp: true
title: "The Lightest LLM Runtime"
description: "A Python-style language and model server in 140K lines of C11"
author: "Rudy Hermawan"
paginate: true
size: "16:9"
style: |
  section { font-family: 'Segoe UI', 'Helvetica Neue', sans-serif; }
  section h1 { color: #1a3a5c; }
  section h2 { color: #1a3a5c; }
  table { font-size: 0.72em; }
  code { font-size: 0.85em; }
  footer { font-size: 0.6em; color: #888; }
  blockquote { font-size: 0.85em; border-left: 4px solid #1a3a5c; }
---

<!-- Render: marp blog/talk-slides.md -o talk.html (or -o talk.pdf) -->
<!-- Speaker notes are the HTML comments on each slide (Marp presenter view). -->
<!-- All numbers are verbatim from the repo's committed benchmarks and docs. -->

# The Lightest LLM Runtime

### A Python-style language and model server in 140K lines of C11

RudyLang — github.com/RudyCity/rudy-lang

Companion blog series: `blog/` (4 parts)

<!--
Welcome. Today: what happens when the entire LLM serving stack — language,
runtime, HTTP server, model format — is one executable with zero
dependencies. 35 minutes, one live demo, and honest numbers including the
ones we lose.
-->

---

## Agenda

1. The deployment-stack problem
2. The zero-dependency thesis (the census)
3. Inside the VM: specialization, fusion, trace JIT
4. `.rmdl` + `rudy serve`: the single-exe serving stack
5. **Live demo**
6. The honest numbers
7. Fuzzing a language against CPython + takeaways

<!--
One sentence per beat. The demo is in the middle on purpose — everything
after it assumes you've seen it run.
-->

---

## The problem: everything *except* the model

A typical LLM deployment stack:

- Python environment + version solver
- Several GB of framework wheels
- CUDA toolkit install
- A web framework wrapped around a C++ backend
- A model loader with its own format zoo

**The heaviest thing about LLM deployment is not the model.**

<!--
The model is a file. Everything around it is an environment. When you try
to ship to an air-gapped machine or a from-scratch container, the
environment is what fights you.
-->

---

## The bet

**One executable.**

- Language core: pure ANSI C11, **zero third-party dependencies**
- OpenAI-compatible HTTP server *inside the interpreter*
- A frozen, packed, mmap-friendly model format (`.rmdl`)
- GGUF inference via llama.cpp — a *runtime-optional* dependency

<!--
This is RudyLang. The bet: the whole stack fits in one exe. Optional
native acceleration (CUDA, llama.cpp, NVML) degrades gracefully — the
language never requires them.
-->

---

## The census (October 2026)

| Measure | Value |
|---------|-------|
| C/H files in `src/` + `include/` | 390 |
| Lines in `src/**/*.c` | 130,918 |
| Lines in `include/**/*.h` | 9,263 |
| **Total** | **~140,000 lines of C11** |
| Third-party libs to **build** the core | **0** |
| Third-party libs to **run** the core | **0** |

Clone → `cmake -B build` → build. That is the entire install.

<!--
Counted with find + wc -l, committed in the blog post. 140K lines is
finite and flat: one person can hold the architecture, a motivated
reviewer can read all of it in a quarter.
-->

---

## What zero dependencies buys

1. **Onboarding is two commands** — no package manager for the compiler
2. **Everything is auditable** — the allocator, GC, layouts are all ours
3. **C is the universal ABI** — embeddable by every other language, free
4. **Every platform is first-class** — MSVC, gcc, clang, WASM, Workers
5. **Distribution collapses to file copy**

<!--
Every dependency you don't have is a supply-chain attack you can't have.
Point 3 is the quiet superpower: a runtime that is itself a C program is
embeddable everywhere by construction.
-->

---

## `rudy build`: one exe, by construction

```
rudy build examples/01_hello.rdy -o hello.exe   # → 208 KB
```

1. Compile the script to bytecode
2. Copy the running interpreter binary
3. Append the bytecode
4. Write footer: u64 payload size + marker `RDYCTAIL`

At startup the exe reads *itself*, checks the trailing marker, runs the
embedded payload — or behaves as plain `rudy`.

<!--
The whole stdlib rides along: FFI, actors, asyncio, GPU, JIT, SQLite,
regex, HTTP. There is nothing else to bundle — that's the zero-dependency
thesis paying off.
-->

---

## The honest price

C is unsafe. We pay in **test infrastructure**, not in dependencies:

- ASan/UBSan builds in the dev loop
- **221 test suites** (~25 s, gates every change)
- **Differential fuzzer against CPython** (part 4)
- `DEBUG_STRESS_GC` for pathological collection timing

When *not* to do this: package-ecosystem products on day one, teams
without sanitizer CI, design-heavy iteration with dozens of contributors.

<!--
The trade in one sentence: C's unsafety is a tax paid in CI minutes and
harness code, not in runtime dependencies. If you can't pay it in CI, you
pay it in CVEs.
-->

---

## Why C11 — not "C"

The 2011 revision is a different language:

- `stdint.h` fixed-width integers
- `_Static_assert`
- Designated initializers
- `_Thread_local`, `_Atomic`
- Compiles clean under MSVC, gcc, clang

<!--
C11 gets you modern idioms without C++'s complexity budget. The missing
memory-safety net is exactly the price from the previous slide.
-->

---

# Inside the VM

*153 opcodes, specialization, fusion, and a trace JIT*

<!--
Section 2. Three layers: specialize the top of the distribution, fuse
the hot pairs, JIT the loops — with one generic path that defines
semantics for everything else.
-->

---

## Layer 0: a single-byte ISA

- Every instruction is **one byte** from the `OpCode` enum
- **153** distinct `OP_*` mnemonics (counted by grep)
- Fixed operand shapes: u16 pool index, u8 slot, u16 jump offset
- `docs/opcodes.md` is authoritative — *doc wins*: code and doc disagree,
  the **code** is fixed

<!--
A flat ISA with fixed operands is what makes every later optimization
possible: dispatch is a switch over one byte, no variable-length
encoding anywhere.
-->

---

## Layer 1: `OP_GET_LOCAL_0..7`

```c
// include/rudy/core/opcode.h, top of the local-access group
OP_GET_LOCAL_0,
// ...
OP_GET_LOCAL_7,
```

A local read normally costs: fetch opcode → fetch/decode u8 slot operand.

Slots 0–7 (loop counters, accumulators, receivers) become **operand-free
single-byte instructions**. The generic `OP_GET_LOCAL` stays for the tail.

<!--
Rule of thumb: specialize the top of the usage distribution, keep one
generic truth. The compiler picks the specialized form whenever the slot
fits; observable behavior is identical.
-->

---

## Layer 1b: the fusion family

| Opcode | Fuses |
|--------|-------|
| `OP_INCR_LOCAL` / `OP_DECR_LOCAL` | read-modify-write in one dispatch |
| `OP_INCR_LOOP` | counter increment + loop back-edge |
| `OP_GET_GLOBAL_SLOT` / `OP_SET_GLOBAL_SLOT` | precomputed global slot vs name lookup |
| `OP_CONCAT_LOCAL` | string concat into a local, no stack traffic |

**Every dispatch you remove beats making the remaining ones clever.**

<!--
Fusing `i += 1` with the back-edge costs one enum entry and saves two
full dispatches per iteration of every counted loop in every program.
-->

---

## Layer 2: object fast paths — measured

| Workload | Before | After | vs CPython |
|----------|--------|-------|------------|
| Method-call dispatch (gen-guarded MIC) | — | 62.9 ms | 1.50x |
| + generation guard + `OP_INVOKE` fast path | — | **53.2 ms** | **1.72x** |
| Fan-out bench (old 1-entry memo) | ~46.8 ms (thrash) | **37.2 ms** (hashed MIC) | 1.62–1.71x |

Also: instance layout went fixed 64-slot blob (~1.6 KB/instance) →
**exact-fit heap arrays** ("hidden classes lite").

Deliberate *non*-optimization: attribute reads stay on the inline scan —
at ≤4 fields a pointer-compare scan is already optimal.

<!--
Numbers verbatim from benchmarks/README.md. Knowing where NOT to add
machinery is part of the design.
-->

---

## Layer 3: the trace JIT — mechanism

1. **Count back-edges** at `OP_LOOP` / `OP_INCR_LOOP` — at 128 hits the
   recorder arms
2. **Record one linear iteration** — allow-list opcodes only; calls,
   collections, exception edges reject the loop *permanently* (sticky)
3. **Static type validation** — every value type-stable across the
   back edge (fixpoint)
4. **Lower to x86-64** — entry guards, native operand stack, baked
   globals guarded by `vm.globalsVersion`, rotated `INCR_LOOP` traces
5. **Side-exit on guard miss** — flush native stack to VM stack at the
   exact resume `ip`

<!--
The allow-list + sticky rejection means no half-supported traces: a loop
either compiles fully or never gets recorded again.
-->

---

## Trace JIT — safety and numbers

- Guard miss → side-exit trampoline: **byte-identical VM state**, as if
  the interpreter ran every iteration
- Traces dropped on `freeObject(OBJ_FUNCTION)` and on any global
  define/set-miss (`vm.globalsVersion` bump)
- Kill-switch: `-X no-jit` / `--no-jit`

**loop10m: 415 ms → 112 ms (~3.7x)** — suite 221/221 green,
differential fuzz **100/100 with the JIT live**.

<!--
A JIT is a VM design constraint, not a bolt-on: side-exits require that
interpreter state be exactly recoverable at any instruction boundary —
which forces clean stack discipline everywhere.
-->

---

# One exe serving models

*`rudy serve` + `.rmdl` v1*

<!--
Section 3. The serving story: OpenAI-compatible API inside the
interpreter, and a frozen packed model format.
-->

---

## `rudy serve`: the OpenAI-compatible surface

```
rudy serve models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8000
```

| Method | Path | Notes |
|--------|------|-------|
| POST | `/v1/chat/completions` | JSON + SSE streaming |
| POST | `/v1/completions`, `/v1/embeddings` | legacy + vector search |
| GET | `/v1/models`, `/health` | registry, uptime |

Flags: `--api-key` (timing-safe Bearer), `--rate-limit`, `--gpu-layers`,
`--ctx`; multi-model registry routes up to **8 models** by request field.

<!--
Existing OpenAI clients work unchanged. GGUF inference via llama.cpp is
runtime-optional — the server degrades gracefully when absent.
-->

---

## The hardening story: one JSON builder

Every response — success *or* error — is rendered by one growable
buffer (`JsonBuf`):

- **Measure first, then write** (`vsnprintf(NULL, 0, ...)`) — truncation
  is *structurally impossible*; **no fixed stack buffers** in the
  response path
- **Total escaping** — control chars as `\uXXXX`; `nan`/`inf` → `null`
- **Sticky OOM** — failed allocation flips a flag; the request still
  gets a structured 500 envelope, never a hang or half-written JSON

Eliminated bug class: `char err[192]` silent truncation, raw
interpolation of request text (a model name with `"` once produced
invalid JSON), invalid `nan` literals.

<!--
All response-path buffer handling concentrated in one place with two
invariants. The historical bug class is documented in docs/serving.md.
-->

---

## `.rmdl` v1 — frozen, packed, mmap-first

```
RmdlHeader (64 B) → Metadata → Layer table (113 B/entry)
→ Tensor descriptors → Weights stream → [Vocab] → "ENDR"
```

- Every struct `#pragma pack(push, 1)` — **zero padding anywhere**
- Readers dereference via `memcpy` helpers (`rmdlReadU32/U64/F32`) —
  safe on unaligned mmap
- **Frozen spec, doc-wins**: code and spec disagree → the code is fixed
- Hub, not island: converters GGUF→RMDL and RMDL→GGUF / MLX /
  safetensors

<!--
Offsets are exactly what the spec says. Frozen at v1 so models outlive
engine refactors.
-->

---

## The numbers — including the losing ones

*Tri-biological evaluation, Sept 2026, v7.228.0, 8-thread x64, NVMe mmap*

| Engine | Size | Latency | Throughput |
|--------|------|---------|------------|
| Baseline GGUF (Q4_K_M, llama.cpp) | 1,676.56 MB | **1,735.5 ms/prompt** | **24.17 tok/s** |
| Rudy dense native RMDL (Q4_0) | 1,350.38 MB | 30,448.0 ms/prompt | 6.41 tok/s |
| Rudy 8-topic cortex RMDL | 1,689.38 MB | research frontier | — |

**The native engine is currently much slower — and we publish it anyway.**

Production path today = GGUF. Native RMDL = research track (cortex topic
indexing measured at 56.2% FLOP savings; not yet an end-to-end win).

<!--
Read that middle row again. Benchmarks that only survive publication
when they win are marketing. A committed report with a stated honesty
standard gives the next iteration a baseline to beat.
-->

---

## LIVE DEMO

1. `cmake -B build && cmake --build build --config Release`
2. `rudy build examples/01_hello.rdy -o hello.exe` → `ls -l` (**208 KB**)
3. `rudy serve qwen2.5-0.5b...gguf --port 8000` →
   `curl localhost:8000/v1/chat/completions -d '{...}'`
   … then request an unknown model → structured JSON error envelope
4. `python tools/dev/fuzz_parity_p36.py` — the no-args gate, live

<!--
Keep a prebuilt copy as fallback. The deliberate break in step 3 shows
the truncation-impossible error path. Step 4: "every failure is an
artifact we can commit."
-->

---

# Fuzzing a language against CPython

*When your spec is a reference implementation*

<!--
Section 4. A Python-style language has no ISO spec — its real spec is
CPython's behavior. Argue with users, or adopt the only oracle the world
accepts.
-->

---

## The harness in one paragraph

`tools/dev/fuzz_parity_p36.py` — ~200 lines, stdlib only:

- Generates random programs from the **shared Rudy/Python subset**
  (8 statement kinds: int arithmetic, floor-div/mod, strings, lists,
  dicts, min/max/abs)
- Runs each on `rudy.exe` and local CPython
- Normalizes both stdout streams (`True`/`False` → `true`/`false`)
- Demands **exact token-for-token equality**; exit 0 only when every
  program agrees
- **No args = the CI gate** (deterministic seeds → failures are replayable)

<!--
The subset is the whole game: every generated construct is, by
construction, something both runtimes intend to match. Divergence is
signal, not noise — no suppression list, no known-diff ledger.
-->

---

## Design decisions worth stealing

1. **Shared-subset generation** — divergence is signal, not noise
2. **Deterministic seeds** — failures are artifacts, not anecdotes
3. **Normalize the borders, compare the interior** — booleans only
4. **No args in CI** — a gate that requires tuning is a gate nobody runs
5. **One file, zero dependencies** — the whole maintenance budget

<!--
Total effort for the first version: an afternoon. It has paid for itself
many times over.
-->

---

## Track record

| Repro | Bug class caught |
|-------|------------------|
| `repro_p28_ki11_dict_order.rdy` | dict iteration/insertion order |
| `repro_p29_ki12_int64_wrap.rdy` | int64 wraparound semantics |
| `repro_ki23_oneline_if.rdy` | one-line `if` parsing |
| `repro_t40_blockcomment.rdy` | block-comment lexing edge |
| `repro_t41_string_slashstar.rdy` | `/*` inside string literals |
| `repro_t42_arrow.rdy` | `->` token handling |

The **two-layer net**: fuzz finds the *class*, repro freezes the
*instance* — suites stay small because repros dedupe by root cause.

<!--
Each repro is a committed script printing *_result = PASS/FAIL. Fifty
fuzzer hits sharing one bug become one repro.
-->

---

## Recipe box

1. Pick the **oracle** (what users treat as the spec)
2. Define the **shared subset** (divergences out by construction)
3. **Seeded RNG** — every failure replayable
4. Normalize only the **documented border**
5. Compare token streams; **non-zero exit** on any divergence
6. **No-args run = CI gate**; pin every bug as a committed repro

<!--
This generalizes to any language with a reference implementation — which
is most of them.
-->

---

## Three takeaways

1. **Zero dependencies is a distribution strategy** — onboarding,
   auditing, signing, and edge deployment become file operations
2. **Specialize the top of the distribution, keep one generic truth** —
   opcode specialization, fusion, and a guarded trace JIT can coexist
   with a clean interpreter core
3. **When your spec is a reference implementation, fuzz against it** —
   and pin every failure as a committed repro

<!--
If you remember one thing: the language is the easy part; distribution
is the moat.
-->

---

## Links

- Repo: **github.com/RudyCity/rudy-lang** (Apache-2.0)
- Blog series: `blog/` — four posts, every number sourced
- Good-first-issue queue: `GOOD_FIRST_ISSUES.md` (10 items)
- Benchmark reproducibility: `benchmarks/run.py`, `benchmarks/README.md`

**Terima kasih — questions?**

<!--
Slides reuse the committed benchmark tables verbatim; sources are in the
blog posts. The deck itself is Marp markdown in the repo:
blog/talk-slides.md.
-->

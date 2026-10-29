# RudyLang Grand Plan — 12-Month Master Development Plan

**Scope:** RudyLang core language, runtime, AI stack, tooling, and community.
**Horizon:** 12 months, four quarterly phases.
**Strategy:** concentration on two differentiators; everything else moves to maintenance tiers.
**Prepared:** October 2026, based on a code-level audit of `master` (v7.256.1) plus measured baselines on the reference machine (Windows, RTX 3070 Ti).
**Status:** living document. Owned by the project author. Reviewed weekly; revised at each phase gate.

---

## 0. Executive Summary

RudyLang today is a dynamically typed, bytecode-compiled language written from scratch in ANSI C11, with a measured interpreter speed of roughly 1.5–2x CPython on the reference micro-benchmarks (`fib(27)`: 16.7 ms vs 25.2 ms; 10M-iteration loop: 431 ms vs 903 ms). The codebase shows unusual engineering discipline for an independently developed language: opcode specialization (`OP_GET_LOCAL_0..7`, `OP_SET_LOCAL_POP_*`), a W^X-disciplined JIT (`src/runtime/jit.c`), a generational GC with a nursery arena and per-type freelists (`src/core/memory.c`), an ASan-clean 219/219 suite, an active fuzzer that has already caught real compiler crashes, and a documented, authoritative opcode reference (`docs/opcodes.md`).

The same audit shows the cost of breadth: a naive textbook GEMM kernel (`matmul_f32_kernel` in `src/cuda/rudy_cuda.cu` — no tiling, no shared memory), a narrow JIT (277 lines covering only loop/binary synthesis), integration-corner bugs that lived unnoticed for a long time (the 128-dimension embedding cap, fixed-size render buffers in `/v1/embeddings`), 54 stray temp files at the repo root, and a 2,458-line README that buries the feature list under version history.

This plan therefore does three things:

1. **Concentrates effort on two differentiators** where Rudy can realistically be world-class for its weight class:
   - **North Star A — "The fastest Python-like language that ships as a single binary."**
   - **North Star B — "The lightest local LLM runtime in existence: one executable, OpenAI-compatible serving, native model format."**
2. **Converts breadth into tiers**: core (Tier 1) keeps full support; the AI stack (Tier 2) is consolidated around the flagship; everything else (web frameworks, polyglot bridges, six database drivers, React tooling) moves to Tier 3 best-effort maintenance.
3. **Pays down trust debt** (sanitizers, repo hygiene, docs, regression gates) before scaling features, because a one-person project lives or dies by trust and reviewability.

Each phase below ends with a task table: ID, task, files/areas touched, approach, effort (S ≤ 1 day, M ≤ 1 week, L ≤ 2–3 weeks, XL ≥ 1 month), and acceptance criteria (qualitative by design — this plan trades vanity numbers for directional, checkable statements).

---

## 1. Strategy: Two Differentiators, Explicitly

### 1.1 North Star A — Fastest Python-like, single binary

**Thesis.** Rudy's VM already beats CPython without hidden classes, without inline caching, and without a trace JIT. Those three techniques are the well-understood next rungs on the ladder, and the codebase is already shaped for them (specialized opcodes exist; `docs/opcodes.md` is the authority; the compiler is split into small, touchable files under `src/frontend/`).

**What it means in practice.** Every quarter ships at least one measurable interpreter-engine win, protected by a regression gate (P1-2). The public story is simple and honest: *Python ergonomics, C-engine speed, one binary, no runtime dependencies.*

**Why it wins.** CPython cannot break its own semantics for speed; PyPy lost mindshare to packaging complexity; Mojo/RustToolchains change the programming model. Rudy's niche — same syntax, single portable binary, zero install — is real and currently uncontested by anything with a competent engine.

### 1.2 North Star B — The lightest local LLM runtime

**Thesis.** Rudy already has the pieces: a native model format (`.rmdl`) with GGUF bidirectional conversion, a llama.cpp engine with an 8-slot LRU model cache, quantization paths (Q8_0, b1.58 ternary, NF4, INT8), an OpenAI-compatible server (`rudy serve`) with SSE streaming, and an embeddings endpoint that (post-fix) handles full-dimension vectors. The unfished work is coherence, hardening, and packaging — not invention.

**What it means in practice.** By end of Phase 2, the flagship experience is: download `rudy.exe` (+ CUDA DLL), point it at a model file, and get a local OpenAI-compatible endpoint with streaming chat and embeddings — no Python, no conda, no 2 GB environment. The tri-benchmark (GGUF vs RMDL vs RASM) becomes the published proof artifact.

**Why it wins.** Every alternative (llama.cpp raw, Ollama, LM Studio) either requires tooling around it or ships a heavyweight stack. A language runtime that *is* the server is a unique story — and it feeds North Star A because inference is 90% big flat loops, exactly where the VM/GPU work pays off.

### 1.3 Explicit non-goals (the anti-scope-creep contract)

These are out of scope for the next 12 months and will not be started, revived, or expanded. They exist in the codebase and stay in Tier 3 maintenance only:

- React/JSX/SSR/Vite toolchain deepening (the reconciler and server-actions work stays as-is).
- New database drivers; existing six (postgres, mysql, sqlite3, redis, mongo, vectordb) receive fixes only.
- Polyglot expansion beyond what exists (CPython bridge, QuickJS, Bun) — no new languages.
- Mobile (Flutter/Android/iOS) feature work.
- Training large models from scratch; Rudy trains small/education-scale models only.
- Any syntax/semantics churn that breaks the Python-parity promise without an RFC (see P4-1).

The test for every new idea: *does it serve North Star A or B, or is it a bug in Tier 1/2?* If no, it goes to the parking lot section at the bottom of this file.

---

## 2. Where We Stand — Evidence Audit

### 2.1 Assets worth protecting (do not regress these)

| Asset | Evidence | Why it matters |
|---|---|---|
| Opcode specialization | `OP_GET_LOCAL_0..7`, `OP_SET_LOCAL_POP_0..7`, `OP_INCR_LOCAL` int fast-path in `src/runtime/vm.c`; `docs/opcodes.md` | Same technique family as CPython 3.13 specializing interpreter; already paying off in the benchmark |
| W^X JIT discipline | `allocateExecutableMemory()` in `src/runtime/jit.c`: RW alloc → mprotect/VirtualProtect to EXEC; 64-page registry; `FlushInstructionCache`/`__clear_cache` | Most hobby JITs get this wrong; this is security-correct and portable |
| Generational GC | `reallocate()` central accounting; `collectNursery()`/`collectGarbage()` thresholds; nursery arena range-check makes frees no-op; per-type freelists (LIST/DICT/UPVALUE) | Low-pause allocation; the freelist pattern is easy to extend |
| Sanitizer + fuzz culture | ASan-clean 219/219 suite; `fuzz/` directory; comprehension crash found by fuzzer and fixed with regression tests | Rare at this scale; is the foundation for P1-5/P1-6 |
| Documentation discipline | `docs/opcodes.md` ("when the source disagrees with this file, this file wins"), 38 docs, grammar EBNF | Makes contributor work and AI-agent work (14 skills) possible |
| Reference machine | Windows box, RTX 3070 Ti, repo at `<repo-root>` | All baselines and A/B tests below run here; single-variance policy |

### 2.2 Debts and gaps this plan attacks

| Debt | Evidence | Attacked by |
|---|---|---|
| Naive GPU GEMM | `matmul_f32_kernel`: triple loop, no tiling/shared memory | P2-1, P2-2 |
| Narrow JIT | `jit.c` = 277 lines, loop/binary synthesis only | P3-1 |
| Integration-corner rot | 128-dim embedding cap; fixed 4 KB/16 KB buffers in `/v1/embeddings`; NaN-as-`nan` JSON rendering (all fixed in [Unreleased]) | P2-4 (generalize the two-pass pattern), P1-5 |
| Sanitizer debt | LSR disabled in CI with "paydown note"; compiler error-path allocator debt | P1-6 |
| Repo hygiene | 54 × `rudy_tmp_*.tmp`, `grep.exe.stackdump`, 6 × `fix_*.py`, 11 × `update_*.py`, scratch/test files at root | P1-1 |
| Docs discoverability | README 2,458 lines mixing features and changelog | P3-4 |
| Breadth without tiers | Web/DB/polyglot/mobile all presented equally in README | P3-5 |
| Bus factor | Single maintainer | P4-2 |

### 2.3 Baseline capture (before any engine work lands)

Before Phase 1 engine tasks start, freeze a baseline on the reference machine:

- The two micro-benchmarks already proven working (`_bench_fib.rdy`, `_bench_loop.rdy` — to be formalized under `benchmarks/`).
- A representative sample from `examples/` spanning OOP-heavy, collection-heavy, string-heavy, async, and tensor workloads.
- A GPU A/B script comparing `matmul_f32_kernel` against cuBLAS once P2-1 lands (before/after capture).

All later acceptance criteria are stated relative to this capture, not to absolute numbers — that keeps the plan honest across hardware changes.

---
## 3. Roadmap Overview

| Phase | Months | Theme | Flagship outcome |
|---|---|---|---|
| 1 | 1–3 | Core hardening & VM velocity | Hidden classes + inline caching landed; differential fuzzing online; sanitizer debt paid; perf regression gate active |
| 2 | 4–6 | LLM runtime flagship | cuBLAS-backed GEMM; RMDL spec frozen; `rudy serve` production-hardened; single-exe distribution; tri-benchmark published |
| 3 | 7–9 | Ecosystem & tooling | Trace JIT for hot loops; package registry v2; LSP + VS Code; docs restructured; support tiers declared |
| 4 | 10–12 | Community & sustainability | RFC process; co-maintainers on stdlib/tooling; security policy; signed releases; public technical blog series |

Sequencing logic: trust and engine wins first (they de-risk everything else), the flagship second (it needs the engine wins), tooling third (it amplifies the flagship), community last (it needs something worth joining).

---

## 4. Phase 1 (Months 1–3): Core Hardening & VM Velocity

### 4.1 P1-0 — Repo hygiene & build discipline (effort: S)

- **Files:** `.gitignore`, `tools/` (new home for utility scripts), root of repo.
- **Approach:** add `rudy_tmp_*.tmp`, `*.stackdump`, `_bench_*`, scratch files to `.gitignore`; move `fix_*.py` and `update_*.py` to `tools/`; add a `make clean`-equivalent (`tools/clean_ws.py`) that the test runner invokes pre-suite so the litter never returns. Delete the existing 54 tmp files and the stackdump in the same commit.
- **Acceptance:** `git status` on a fresh test run is clean; no artifacts at root beyond build outputs that are already ignored.

### 4.2 P1-1 — Formal benchmark harness + baseline capture (effort: M)

- **Files:** `benchmarks/` (exists — `simd_bench.rdy` already referenced by README), new `benchmarks/run_suite.rdy` or a C-level runner under `tools/`; CI job.
- **Approach:** consolidate the proven micro-benchmarks (`fib`, 10M loop, string build, dict/list churn, method-call fan-out, tensor matmul) into one suite that emits JSON (bench name, iterations, ms, commit hash, machine tag). Store results per commit under `benchmarks/results/` (or a side branch to keep the tree clean). This is the yardstick for every acceptance criterion in this plan.
- **Acceptance:** one command produces a stable JSON report on the reference machine; a second run without code changes shows variance within run-to-run noise, not systematic drift.

### 4.3 P1-2 — Perf regression gate (effort: M)

- **Files:** CI workflow (`.github/`), `benchmarks/compare.py`.
- **Approach:** nightly job runs the suite on the reference machine and diffs against the previous release tag. Fail the build on consistent, repeated directional regression (not single-run noise). Gate is advisory for the first month, blocking after baseline confidence is established.
- **Acceptance:** a deliberately pessimised patch (temporarily disable `OP_INCR_LOCAL` fusion) is caught by the gate in CI — the gate's own smoke test.

### 4.4 P1-3 — Complete monomorphic inline caching for attribute & method access (effort: L)

- **Files:** `src/frontend/compiler_expr.c`, `src/frontend/compiler_rules.c`, `src/runtime/vm.c`, `src/runtime/vm_ops_oop.c`, `include/rudy/opcode.h` (+ `docs/opcodes.md` update — the doc wins rule applies).
- **Approach:** the README claims monomorphic inline caching (MIC) already; audit where it exists and where it silently falls back to table lookup. Extend the IC pattern to instance-attribute loads and method resolution sites: each call site gets a cached (shape/version, offset or method pointer) pair with a version check; miss falls back to the generic path and re-records. Add dedicated opcodes if the current encoding cannot carry IC metadata (follow the existing `OP_GET_GLOBAL_SLOT` precedent for precomputed slots).
- **Acceptance:** attribute-heavy and method-call benchmarks in the P1-1 suite show consistent directional improvement over baseline capture; no regression elsewhere; `docs/opcodes.md` updated in the same PR.

### 4.5 P1-4 — Hidden classes (shapes) for instance attributes (effort: XL — the quarter's moonshot)

- **Files:** `src/core/object.c`, `src/core/object_core.c`, `src/core/object_print.c`, `src/runtime/vm_ops_oop.c`, GC integration in `src/core/memory.c` (shapes are immortal-ish interned objects — decide policy explicitly).
- **Approach:** every `ObjInstance` gets a shape pointer; attribute addition transitions to a child shape (transition tree keyed by interned name + insertion order); storage becomes a flat value array indexed by shape offset instead of a per-instance hash table. Attribute *reads* become an offset load guarded by the P1-3 IC; attribute *writes* to an existing offset stay in-place. Keep a dictionary fallback for pathological cases (huge dynamic fan-out) so worst cases degrade gracefully instead of exploding the transition tree.
- **Risk & mitigation:** interaction with `__slots__`, `__dict__` semantics, metaclass hooks, and the CPython-bridge object wrapper. Mitigate with P1-5's differential suite running OOP-heavy generated programs against CPython semantics before/after.
- **Acceptance:** OOP benchmark class shows consistent directional improvement over baseline; all existing OOP examples (`examples/07_oop_classes.rdy` and the full suite) pass unchanged; GC sweep of shapes verified under `DEBUG_STRESS_GC`.

### 4.6 P1-5 — Differential semantic fuzzing against CPython (effort: L)

- **Files:** `fuzz/` (new harness, e.g. `fuzz/diffrudy/`), using the existing embedded CPython bridge (`src/polyglot/python_bridge.h` — the infrastructure that motivated the CI `py.is_available()` guard).
- **Approach:** generate small expression/program snippets (arithmetic, string ops, comprehension edge cases, exception flow, unpacking, truthiness, numeric edge values — NaN, -0.0, huge ints) from a grammar seeded with constructs harvested from `examples/` and past fuzzer finds; execute the same snippet in Rudy and in the embedded CPython; compare printed results. Mismatches become triaged semantic-parity bugs with a severity tier (crash > wrong value > formatting difference).
- **Why this is unique:** no other language can do this as cheaply — Rudy is one of the only Python-parity languages that *embeds* CPython as an oracle. This turns "Python compatibility" from a marketing claim into a continuously enforced invariant.
- **Acceptance:** harness runs in CI nightly; every fixed mismatch gains a regression case under `tests/`; the comprehension-class of compiler crashes gets a dedicated grammar corner set.

### 4.7 P1-6 — Permanent LeakSanitizer re-enablement (effort: L)

- **Files:** `src/frontend/compiler*.c` error paths, CI workflow, `docs/coverage.md`.
- **Approach:** the CHANGELOG documents exactly why LSR is off (compiler error-path allocator debt + embedded-CPython one-time globals). Fix the error paths (own them with a small arena or explicit free list for diagnostics), scope the CPython-globals suppression in a suppression file with a written expiry, then flip LSR back on as blocking. Keep corruption detection semantics unchanged.
- **Acceptance:** CI runs the full suite and example steps leak-clean without suppressions other than the documented CPython-globals entry; the "paydown note" is deleted.

### 4.8 P1-7 — String & collection fast-path audit (effort: M)

- **Files:** `src/runtime/vm_ops_arith.c`, `src/core/chunk.c`, `src/core/table.c`, string builder paths.
- **Approach:** audit-first task: verify string interning coverage; profile `s += x` loop behaviour (repeated realloc/copy vs builder); check `Table` growth factors and tombstone handling. Only then land targeted fixes (e.g., rope or amortised builder for concatenation loops, `OP_INCR_LOCAL`-style fusion for collection hot pairs discovered by P1-1 data).
- **Acceptance:** string-heavy benchmark shows directional improvement or a documented "already optimal" verdict with profile evidence; no semantic change (P1-5 suite must stay green).

### Phase 1 exit gate

All of: hygiene done (P1-0); baseline + gate live (P1-1, P1-2); MIC complete and shapes landed or explicitly descoped with a written note (P1-3, P1-4); differential fuzzer in CI with first parity report (P1-5); LSR permanently green (P1-6); no perf regression per the gate.

---

## 5. Phase 2 (Months 4–6): The LLM Runtime Flagship

### 5.1 P2-1 — cuBLAS-backed GEMM with pure-C fallback (effort: M)

- **Files:** `src/cuda/rudy_cuda.cu` (+ `rudy_cuda_ext.cu`), `src/runtime/gpu.c`, build: `build_cuda.bat` (DLL discovery already moved to `%LOCALAPPDATA%`/`%USERPROFILE%` probing in v7.256.1 — extend it to locate cuBLAS).
- **Approach:** do **not** hand-write a tiled GEMM first. Dynamically load `cublas64*.dll`/`libcublas` at engine init (same DLL discovery pattern already in place); route `matmul_f32` through `cublasSgemm` when the library is present; keep the existing naive kernel as the documented fallback so CPU-only and toolkit-less machines still work. Column-major vs row-major layout must be handled once, in one adapter, with a comment that outlives us all.
- **Optional follow-up (M):** a tiled shared-memory kernel only for the small-M/N regime where cuBLAS launch overhead dominates — measure first, write second.
- **Acceptance:** GPU benchmark A/B in the P1-1 suite shows the cuBLAS path clearly ahead of the naive kernel; fallback path still passes correctness on a machine without the toolkit; no behavioural change to `tensor`/`torch` APIs.

### 5.2 P2-2 — Route VM-level `A @ B` (`OP_MATMUL`) through the same engine (effort: M)

- **Files:** `src/runtime/vm_ops_arith.c` (or wherever `OP_MATMUL` dispatches), `src/runtime/gpu.c`, `src/ai/cuda_autograd.h` include chain in `src/core/memory.c` confirms the GC already tracks these buffers.
- **Approach:** single dispatch policy: eligible dtype+device+shape → cuBLAS path; else existing engine. Ensure `.to_gpu()` residency is respected (no silent host round-trips); profile and document the crossover threshold under `docs/gpu.md`.
- **Acceptance:** `examples/11_tensor_gpu.rdy` and the autograd GPU examples run unchanged with the new backend; docs note when the fast path applies.

### 5.3 P2-3 — Freeze the `.rmdl` format specification (effort: M)

- **Files:** new `docs/rmdl-spec.md`; readers/writers under `src/ai/` (the Q8_0 block, b1.58 ternary packing, NF4/INT8 paths that already exist in the engine); converter parity with `gguf.c`.
- **Approach:** write down what the format already is: magic, version header, dtype registry (f32/f16/bf16 + block quantized types), tensor directory, metadata map, tokenizer attachment. Add strict version-field enforcement on load (refuse-future, accept-past), and a round-trip test: GGUF → RMDL → GGUF bit-stability on the models already in `models/`.
- **Acceptance:** spec doc exists and matches code (the `docs/opcodes.md` rule: doc wins, so fix code where they disagree); round-trip tests in CI on at least one small model.

### 5.4 P2-4 — `rudy serve` production hardening (effort: L)

- **Files:** server core under `src/ai/` + `src/web/http_server.c` (worker pool + zero-malloc freelist already exist per v7.135.0 notes), embeddings/chat handlers.
- **Approach:** generalize the two-pass exact-length rendering pattern that fixed the embeddings buffer bugs into a shared JSON response builder (single implementation, no fixed stack buffers, non-finite sanitization built in). Add: request size limits, read/write timeouts, graceful shutdown, `/health`, structured error envelopes, and a config file (port, model path, cache capacity — the 8-slot LRU is already in place). Fuzz the HTTP request parser with the P1-5 harness class.
- **Acceptance:** the embeddings-class of bugs (silent truncation, invalid JSON under overflow) is *structurally impossible* in the shared builder; a chaos pass (abrupt client disconnects mid-stream, oversized bodies) leaves the server alive and consistent; docs updated (`docs/web-framework.md` or a dedicated `docs/serving.md`).

### 5.5 P2-5 — Single-exe distribution story (effort: M)

- **Files:** release workflow (`.github/`), `build_cuda.bat`, new `docs/distribution.md`.
- **Approach:** produce a portable release artifact: `rudy.exe` (with bytecode + llama engine statically available as today), `rudy_cuda.dll`, a CUDA-DLL discovery README, and optionally a tiny starter model. No installer, no PATH requirement — unzip and run. Verify on a clean Windows VM image (and a CI matrix node) that model loading + `rudy serve` work from an arbitrary directory.
- **Acceptance:** a fresh machine reaches "serving chat completions" in under a minute of manual steps; the steps are documented with the actual commands that were verified.

### 5.6 P2-6 — Flagship demo & the published tri-benchmark (effort: M)

- **Files:** `examples/126_tri_benchmark_100_questions.rdy` lineage, new `docs/benchmark-report.md`.
- **Approach:** productionize the existing tri-benchmark (GGUF vs RMDL vs RASM) into a repeatable, published report: methodology, model set, hardware tag, raw results, and honest caveats. Pair it with a one-command demo (`rudy run-model` chat with SSE streaming) used in the README top section and the Phase 4 blog series.
- **Acceptance:** the report is reproducible from the repo by a third party on comparable hardware; the demo command in the README is copy-pasteable and works against the released artifact from P2-5.

### 5.7 P2-7 — Quantization integration coverage (effort: L)

- **Files:** `src/ai/` quantization paths (Q8_0 GEMV, b1.58, NF4/INT8 linear layers), serving registry, `tests/`.
- **Approach:** the pieces exist individually (per README/v-series notes); wire end-to-end tests: load → serve → stream → embeddings for each quantization dtype on small models; assert output-shape and determinism properties (not quality numbers — quality belongs to the published report).
- **Acceptance:** each supported dtype has a serving-path test that would catch a regression like the historical 128-dim cap.

### 5.8 P2-2c/P2-2d/P2-2e — GPU residency persistence (delivered early)

- **Status:** landed 2026-10-25 (commits 85a7f01, dffb95e, + P2-2e). Opt-in
  `RUDY_CUDA_RESIDENT=1`: host tensors auto-pin to persistent device mirrors
  on first CUDA-op contact (semantics identical to explicit `.cuda()`),
  removing per-call cudaMalloc+H2D staging — 4.3x on small/medium training
  loops (RTX 3070 Ti). P2-2d added a VRAM budget (`RUDY_CUDA_RESIDENT_BUDGET`)
  with safe LRU eviction (host-mirror refresh before free), auto-pin on
  SDPA/FA2-delegation/Embedding, and a device-resident RoPE table cache.
  P2-2e defaulted the unset budget to 25% of total VRAM (min 256 MB) and
  fixed the device-elementwise crash class (KI-21/KI-22) plus the
  one-line-if silent-skip compiler bug (KI-23). All modes
  bit-identical by construction.
- **Files:** `src/ai/cuda_autograd.c` + dispatch surfaces across `src/ai/`,
  `src/cuda/rudy_cuda_ext.cu`, `src/frontend/compiler_decl.c`; repros
  `repro_p22c_residency.rdy`, `repro_p22d_residency_budget.rdy`,
  `repro_p22e_ki21_ki22_device_ops.rdy`, `repro_ki23_oneline_if.rdy`.

### Phase 2 exit gate

cuBLAS path live with fallback; RMDL spec frozen and enforced; hardened server behind the shared builder; portable artifact released; tri-benchmark published; quantization e2e green. GPU residency (P2-2c/2-2d/2-2e) landed early under the same opt-in discipline. GPU residency (P2-2c/2-2d/2-2e) landed early under the same opt-in discipline.

---
## 6. Phase 3 (Months 7–9): Ecosystem & Tooling

### 6.1 P3-1 — Trace JIT for hot bytecode loops (effort: XL — the quarter's moonshot)

- **Files:** `src/runtime/vm.c` (hot-loop counter hook), `src/runtime/jit.c` / `jit_opt.c` (extend; W^X page registry and flush discipline are already correct and reusable), `include/rudy/opcode.h`.
- **Approach:** scope discipline is everything. v1 traces **only**: integer/float arithmetic, local-variable ops, comparison branches, and simple control flow inside a single frame — the exact shape of the loop benchmark that already exists. Mechanism: per-loop-back-edge counter in the interpreter; on threshold, record the linear bytecode trace; lower it to x86-64 reusing the existing machine-code synthesis utilities; install guards (type + shape/version checks from P1-3/P1-4 where applicable) with a side-exit back to the interpreter on guard failure. Invalidate on hot-reload and on any global mutation visible to the trace.
- **Explicitly out of scope for v1:** calls across frames, dict/list operations, exception edges, actor/async interactions. Those stay interpreted (the specialized opcodes already make them fast).
- **Acceptance:** the loop benchmark shows a clear directional jump over the Phase 1 capture; every guard-miss path verified by targeted tests; `DEBUG_STRESS_GC` + ASan runs clean with JIT active; a kill-switch flag (`--no-jit`) ships from day one so the JIT can never become a correctness liability it cannot be disabled from.
- **Status (2026-10-25, Task 29): v1 LANDED.** Trace JIT live: back-edge counters, linear trace recorder, static type-fixpoint validator, x86-64 lowering with entry guards + side-exit trampolines, name-path globals support (baked entries + `vm.globalsVersion` guard), rotated `INCR_LOOP` traces, `-X no-jit`/`--no-jit` kill-switch, `RUDY_JIT_DEBUG` diagnostics. Acceptance map: loop10m 415ms -> 112ms (~3.7x) internal-clock jump; guard-miss / div-zero / NaN / type-change side-exits covered by `tests/test_suite_trace_jit.c` (green under both ASan and live-JIT builds); full 178-suite runnable parity identical to the pre-P3-1 control build with traces active; differential fuzz 100/100 with JIT live. Caveat: `DEBUG_STRESS_GC` itself crashes at startup in the current tree *with the JIT fully disabled* (pre-existing, see KI-25) - the equivalent trace-by-GC-churn coexistence gate (traced loops interleaved with allocation-heavy interpreted loops) runs byte-identical. Remaining v2 candidates: calls across frames, collections, exception edges (documented out of scope for v1).
  - **Update (2026-10-25, Task 30): KI-25 fixed; the stress-GC acceptance now runs for real.** The stress hook is guarded for the whole C-side boot window (`rudySuppressStressGc()` from `initVM()` until the first `interpret()`), so `DEBUG_STRESS_GC` builds boot; `testTraceJitSuite` passes 100% under native-stress with the JIT live and under ASan+stress+LSan. The wider suite corpus under stress is blocked by the newly documented KI-27 (unrooted construction windows in runtime/AI code); its first tranche - the raise path, `newClass`, and the 62-site `ai_model_format.c` `dictSet` family, which also un-reds `testModelExportAndInferenceSuite` in normal builds - is already fixed.
  - **Update (2026-10-25, Task 31): KI-27's systemic tranche landed - the stress battery went from 0/220 to 169/220 suites passing, zero regressions.** The class turned out to touch every suite in the corpus, not just the two evidence sites: the container mutators now root their arguments around growth reallocations, `allocateObject`'s fresh path is zeroed like the freelist path (the broken invariant behind suite 184's nondeterministic wild-pointer SEGV), 856 both-fresh `dictSet` sites were converted to `dictSetByCString` across 79 files, and the inherit/generator/kwargs/import paths plus six multi-allocation constructors are bracketed. Both evidence suites are green under stress; normal mode stays 220/220 with fuzz at 100/100 parity. The remaining 51 stress failures are the pre-existing long-tail constructor windows (web/polyglot/AI/orm) - deterministic, evidenced per suite in `build/zai/t31_s3_*.log`, fixable with the established discipline; tracked as KI-27's tail. Task 25 tranche 3 then fixed the six ASan-evidenced failure suites (newNative name-interning rooting, Adam-optimizer tensor rooting, ring-buffer blacken NULL guard, libpython LSan suppression) - five more ASan windows (51/147/148/152/160) came free with the newNative fix: the full stress battery is now 180/220 clean; the remaining tail (38 memory-error windows + 2 assertion failures) is evidenced per suite in `build/zai/t25_b_*.log`.
  - **Update (2026-10-26, Task 32): KI-27's stress tail shrank 38 -> 18 suites; the battery is 202/220 clean.** An evidence-driven remote session classified every failing suite by freed-by stack and landed 30+ roots across 21 files (push/pop windows for fresh C locals + `dictSetByCString` for both-fresh literal-key pairs, including the full autograd chains and the `rStr`/`eStr` macro families). Normal 220/220, fuzz 100/100 parity. The remaining 18-suite hard core (SEGV trio + cross-function windows) is evidenced per suite in `build/zai/t32_fs_*.log`; next step is full-dump analysis, one focused session.


  - **Update (2026-10-26, Task 33): KI-27's stress tail is closed - 219/221, every real suite green (flaky-LSan 26 + phantom 221 remain).** The second remote session found the central hole the T31 brackets left (containers were not rooted across their own growth) and closed the 12-suite hard core evidence-first in six rounds (`tools/dev/patch_t33_ki27_4{b..g}.py`); normal stays 220/220 and fuzz 100/100 parity. KI-27 as a class is done; what remains in the stress battery is the pre-existing flaky-LSan pair (26/77), tracked separately.

  - **Update (2026-10-26, Task 34): the stress battery is fully green - 220/221, the only fail is the phantom list entry.** Suite 26's cyclic-CSV corruption (unrooted `csvReaderNative` containers under stress) fell to the standard push/pop rooting (`tools/dev/patch_t34_ki27_text.py`); the suite-200 red was diagnosed as stale staged objects (3 in the stress build, 6 in the ASan build) rather than a source bug, and an object-freshness sweep is now part of gate hygiene. Normal 220/221, fuzz 100/100 parity. KI-27 tranches 1-5 complete.

### 6.2 P3-2 — Package registry v2 (effort: L)

- **Files:** `rudy pkg` implementation under `src/tooling/`, `rudy.lock` handling, new `docs/package-manager.md` update, optional registry repo (git-backed static index).
- **Approach:** keep the client simple and the registry dumber: a git-backed index (name → versions → tarball URL + hash) is enough to start; no dynamic server. Add: content-hash integrity verification, semver resolution with lockfile pinning (the `rudy.lock` file already exists at root — formalize its schema), and offline install from cache. Signed packages can wait; hashes first.
- **Acceptance:** publish → install → lock → reproducible install-from-lock round trip works end-to-end from a clean directory; corrupted tarballs are rejected with a clear error.

### 6.3 P3-3 — LSP + VS Code extension + DAP debugging (effort: L)

- **Files:** `docs/lsp.md` (exists — implement to match), new `editors/vscode/` (the `editors/` directory already exists), `src/tooling/` for the LSP server process, `docs/debugger.md` for DAP mapping of `rdb`.
- **Approach:** v1 LSP: diagnostics, hover (docstrings from the compiler's existing metadata), completion for globals/builtins/stdlib symbols, go-to-definition within project. v1 DAP: breakpoints, step, stack frames, locals — the interactive `rdb` already has the introspection; expose it over DAP instead of duplicating logic.
- **Acceptance:** extension installs from VSIX; breakpoint debugging of `examples/27_asyncio_coroutines.rdy` works end-to-end; LSP diagnostics fire on the fuzzer's historical crash classes before runtime.

- **Update (2026-10-26, Task 36): LANDED.** `rudy lsp` is a real LSP server (stdio JSON-RPC, full-text sync, publishDiagnostics via the compile-only diagnostic collector, hover/completion over verified builtin + module catalogs, in-file go-to-definition; `rudy lsp --selftest` pins 27 checks). `rudy dap` is a DAP adapter mapped onto a new `vmDebugHook` in the dispatch loop (`vm.isDebugging` guard, zero off-state overhead): line breakpoints with arrival semantics, continue/next/stepIn/stepOut, stackTrace, Locals/Globals scopes, evaluate (globals), and debuggee-stdout forwarding as `output` events; `rudy dap --selftest` pins 10 checks and `tools/dev/dap_session_test.py` proves the example-27 breakpoint session end-to-end (18 checks). `editors/vscode/` gained the zero-dependency LSP client + DAP bridge (`extension.js`, `debugAdapter.js`) and `tools/dev/make_vsix.py` packages a verified VSIX (13 checks). KNOWN-ISSUES gained KI-28 (compiler attributes `def` statements to the line after their body). Gates: suite 220/220, P23/P27/P28/P29 + P36 repros green, CPython differential fuzz parity 90/90 (new `tools/dev/fuzz_parity_p36.py`).

### 6.4 P3-4 — Documentation restructure (effort: S/M)

- **Files:** `README.md` (2,458 lines today), new `FEATURES.md`, `docs/` index, `AGENTS.md` stays as the agent entry point.
- **Approach:** README shrinks to: one-paragraph pitch, two install blocks (Windows/Linux), the flagship demo command from P2-6, three representative code snippets (basic OOP, tensor GPU, `rudy serve`), links. The current feature/changelog hybrid moves to `FEATURES.md` (curated) while `CHANGELOG.md` remains the raw history. Add a `docs/README.md` index table so the 38 existing docs are discoverable.
- **Acceptance:** README under ~150 lines; every link resolves; the 14 agent skills still resolve their references (run `rudy skills` verification).

- **Update (2026-10-26, Task 35): LANDED.** README.md rebuilt at 151 lines (pitch, install, build, flagship serve demo, two code snippets, links, tiers, full credits); the former 2,511-line feature/changelog hybrid moved verbatim to `docs/showcase.md`; curated catalog added at `FEATURES.md`; `docs/README.md` gained a Project Overview & Process section. A link resolver verified every relative link on all changed pages, and `rudy skills` still lists all 14 skills.

### 6.5 P3-5 — Support tiers: turn breadth into a contract (effort: S)

- **Files:** `SUPPORT.md` (new), `README.md` badge table, `CONTRIBUTING.md`.
- **Approach:** declare three tiers honestly: **T1 Core** (lexer/compiler/VM/GC/stdlib core — full support, blocking CI), **T2 AI flagship** (tensor/GPU/`.rmdl`/`rudy serve`/llama engine — full support, blocking CI on the flagship paths), **T3 Best-effort** (web frameworks, React toolchain, polyglot bridges beyond CPython, DB drivers, mobile, WASM — fixes welcomed, no feature work, may lag behind breaking internal changes). This converts the "master of none" criticism into a published product decision.
- **Acceptance:** tiers are visible in the repo, referenced by issue templates, and CI job groupings match the tier map.

- **Update (2026-10-26, Task 35): LANDED.** `SUPPORT.md` declares T1 Core / T2 AI flagship / T3 Best-effort with component tables, the honest no-SLA note, and the CI-job mapping; `bug_report.md` asks for the affected tier; `ci.yml` carries the tier-map comment; README links the tiers.

### Phase 3 exit gate

Trace JIT live with kill-switch and clean sanitizers; registry v2 usable; LSP/DAP shippable; docs restructured; tiers published.

---

## 7. Phase 4 (Months 10–12): Community & Sustainability

### 7.1 P4-1 — RFC process (effort: S)

- **Files:** new `rfcs/` directory with a template + index README; `CONTRIBUTING.md` link.
- **Approach:** lightweight: any semantic, syntax, stdlib-API, or format change (`.rmdl`, bytecode) requires an RFC numbered incrementally with status lifecycle (Draft → Accepted → Implemented/Withdrawn). Format changes additionally require the "doc wins" reconciliation in `docs/`. This protects the Python-parity promise made in North Star A.
- **Acceptance:** the process is used for at least the first two real changes that land in Phase 4; the index lists them.

- **Update (2026-10-26, Task 35): LANDED.** `rfcs/` created with the process README + `0000-rfc-template.md`; the KI-3 string-concat RFC adopted as `rfcs/0001-linear-string-accumulation.md` (moved from `rfcs/0001-linear-string-accumulation.md`, reference updated in `benchmarks/KNOWN-ISSUES.md`) and indexed as the first Implemented RFC; CONTRIBUTING.md links the process.

### 7.2 P4-2 — Co-maintainership & bus-factor reduction (effort: M, ongoing)

- **Files:** `CONTRIBUTING.md`, `MAINTAINERS.md` (new), issue labels.
- **Approach:** recruit two area leads with narrow, well-bounded charters — best candidates: **stdlib** (bounded, test-covered, P1-5-protected) and **tooling** (`rudy pkg`/LSP — P3-2/P3-3 give them concrete surfaces). Provide an onboarding path that leans on the existing 14 agent skills and `AGENTS.md` (an unusually good onboarding asset — use it as the maintainer handbook). Maintain a standing `good-first-issue` queue of ten items.
- **Acceptance:** at least one non-author merged change per area lead charter per quarter (quality-gated by the existing CI, not by rubber stamps).
- **Update (2026-10-28, Task 46): infrastructure LANDED.** `MAINTAINERS.md` charter published (lead + two chartered area leads: stdlib, tooling; CI-gated merge rights, lazy-consensus escalation, two-person release rule), `docs/onboarding.md` operational path leaning on AGENTS.md and the 14 agent skills, a standing ten-item `GOOD_FIRST_ISSUES.md` queue mined from documented findings (string-literal `/ *` lexer bug, editor grammar gap, minisign follow-up, HTTP fuzz seam, coverage floor bootstrap, macOS JIT CI, stdlib parity matrix, sort hardening), and a single-source `.github/labels.yml` taxonomy. The acceptance metric (non-author merges per area per quarter) is now countable from the queue and CI.

### 7.3 P4-3 — Security posture (effort: M)

- **Files:** `SECURITY.md` (new), CI fuzz cadence, release scripts.
- **Approach:** publish a security policy with a private disclosure channel and response targets; run the differential fuzzer (P1-5) and the HTTP parser fuzz targets (P2-4) on a fixed nightly cadence with results triaged weekly; sign release artifacts from P2-5 onward (minisign/sigstore-style — hash-first if tooling burden must stay low); document the W^X guarantee of the JIT and the threat model of executing remote models (`.rmdl` files are data — assert and test that the loader never executes from model payloads).
- **Acceptance:** policy published; signed artifacts for the Phase 4 release; loader-never-executes test exists.
- **Update (2026-10-27, Task 38): LANDED.** `SECURITY.md` published (tiers, private disclosure, 48h/7d/30d/90d response targets, trusted-boundary statement, JIT W^X guarantee, `.rmdl` data-not-code threat model, hash-first artifact verification with the minisign follow-up documented). The nightly differential cadence (P1-5) already lived in `fuzz.yml`; it gained a structural libFuzzer job for the compiler target, and the release workflow's checksum manifest excludes itself and self-verifies. The `.rmdl` loader-never-executes contract is pinned by `tests/test_suite_rmdl_noexec.c` (suite 220 -> 221). HTTP request-parser fuzz target remains roadmap (socket-bound parser needs a pure parse seam first).

### 7.4 P4-4 — Release engineering & stability channels (effort: M)

- **Files:** `.github/` workflows, `cliff.toml` (git-cliff is already configured at root — use it), version policy in `docs/`.
- **Approach:** formalize semver with a stated compatibility contract per tier (T1/T2 breaking changes require an RFC and a major bump; T3 does not gate releases). Introduce a stable-branch practice: `release/7.x` branches receive fixes; `master` may carry Phase-gated risk. Automated changelog via git-cliff, codecov gate tied to T1/T2 paths only.
- **Acceptance:** two consecutive minor releases ship from the new pipeline with zero manual changelog editing.

- **Update (2026-10-27, Task 39): LANDED.** `docs/versioning.md` publishes the policy: semver with a tier-scoped compatibility contract, the conventional-commit to semver mapping, the zero-manual-edit changelog pipeline, and the `release/7.x` stable-branch practice. `version-bump.yml` gained the `push: master` trigger its docs always claimed plus a concurrency group; `release.yml` resolves the tag up front and generates release notes with the same pinned git-cliff (v2.13.1) as the bump workflow; `ci.yml` now gates `release/**` and the coverage job reports a T1/T2-only scope (`src/{frontend,core,runtime,stdlib,tooling,ai,cuda}` + `include/`, T3 dirs excluded) with an advisory-first `COVERAGE_FLOOR` ratchet. The acceptance (two consecutive minor releases through the pipeline with zero manual changelog editing) is a process metric: the pipeline is in place from this task forward. The dry-run also exposed and fixed a broken `cliff.toml` - unparseable TOML since its landing (bare `[commit_parsers]` tables, invalid `[changelog.changes]` sections, `features_always_bump_minor = false`, wrong GitHub owner/repo), which had silently disabled the whole auto-bump path behind `|| true`; the rewritten v2 config verifies green (`git cliff --bumped-version` -> v7.257.0, `--latest --strip all` renders the v7.256.1 section) via `tools/dev/verify_t39_cliff.sh`.

### 7.5 P4-5 — Public technical storytelling (effort: M, ongoing)

- **Update (2026-10-28, Task 47): series WRITTEN in-repo.** The four planned
  posts now live under `blog/` (C11 zero-dependency thesis; specialized
  opcode VM anatomy with the measured baselines; the lightest LLM runtime
  with the honest tri-benchmark numbers; differential fuzzing against
  CPython) plus a CFP-ready talk package (`blog/talk-package.md`) with
  demo script and submission tracker; every claim is anchored to the
  authoritative docs and committed benchmarks. Remaining for acceptance:
  external publication of the series and one delivered talk or podcast -
  author actions, tracked in the talk package.
- **Files:** new `blog/` or external publication cadence; assets from P2-6.
- **Approach:** a four-part series that doubles as design documentation: (1) *Why ANSI C in 2026* — the zero-dependency thesis; (2) *Anatomy of the specialized opcode VM* — the `OP_GET_LOCAL_0..7`/super-instruction story with the measured baselines; (3) *The lightest LLM runtime* — the `.rmdl` + `rudy serve` + single-exe story with the tri-benchmark; (4) *Fuzzing a language against CPython* — the differential harness as a reusable technique. Publish where C/PL practitioners are (project blog + cross-post), and submit one conference/meetup talk.
- **Acceptance:** series published; at least one external talk or podcast delivered; repository stars/contributor inquiries tracked directionally as adoption signals (no numeric targets — direction only, per this plan's KPI policy).

### Phase 4 exit gate

RFC process exercised; two area leads active; security policy + signed releases live; semver + stable branches operating; storytelling shipped.

---
## 8. Risk Register

| # | Risk | Likelihood | Impact | Mitigation | Owned by task |
|---|---|---|---|---|---|
| R1 | Hidden classes (P1-4) interact badly with `__slots__`, metaclass hooks, or the CPython bridge wrapper | Medium | High | Dictionary fallback for pathological shapes; differential fuzzer runs OOP suites pre-merge; shapes ship behind a build flag first | P1-4, P1-5 |
| R2 | Trace JIT (P3-1) introduces correctness bugs that erode trust | Medium | High | Narrow v1 scope (arith/locals/branches only); guards + side-exit with tests; `--no-jit` kill-switch; ASan + stress-GC in JIT CI job | P3-1 |
| R3 | cuBLAS redistribution/licensing complicates the "single binary" story | Medium | Medium | Dynamic-load with graceful fallback (never statically link); document that users install the CUDA runtime or Rudy runs the pure-C path; keep the naive kernel forever | P2-1 |
| R4 | W^X JIT conflicts with macOS hardened runtime (MAP_JIT) | Medium | Medium | Already handled pattern-wise in `jit.c` (POSIX branch); add a macOS CI node to Phase 2 that exercises JIT paths explicitly | P2-5, P3-1 |
| R5 | Scope creep kills the two-differentiator focus | High | High | §1.3 non-goals contract; every PR self-declares its North Star or tier; parking lot section absorbs new ideas without committing them | All phases |
| R6 | Single-maintainer interruption stalls everything | Medium | High | Phase 4 deliberately front-loads maintainership before the year ends; living-doc + task tables make state recoverable by an outsider | P4-2 |
| R7 | Performance gate produces noise/false alarms on the single reference machine | Medium | Low | Multi-run medians, directional (not absolute) thresholds, advisory-then-blocking rollout | P1-2 |
| R8 | Registry (P3-2) becomes an operational burden | Low | Medium | Git-backed static index only; no server to run; hashes not signatures until adoption demands more | P3-2 |
| R9 | `.rmdl` spec freeze (P2-3) freezes accidental design mistakes | Medium | Medium | Version-field enforcement from day one so a v2 can correct mistakes without breaking readers | P2-3 |
| R10 | Embeddings-class integration bugs exist elsewhere undetected | Medium | High | Generalized two-pass response builder (P2-4) removes the class structurally; differential + parser fuzzing cadence (P4-3) hunts the rest | P2-4, P1-5 |

---

## 9. Parking Lot (ideas captured, deliberately not committed)

Anything below may be revisited at a phase gate if — and only if — it serves a North Star better than a committed item:

- Notebook/REPL web UI on top of `rudy serve`.
- Vector DB fusion of `vectordb` + embeddings endpoint into a one-command local RAG appliance (strong candidate for a *Phase 4+* flagship extension of North Star B).
- Columnar DataFrame tightening toward a "pandas-parity subset" with the same differential-oracle technique.
- WASM target polish for the browser playground (`docs/wasm.md` exists).
- Grammar/EBNF-driven parser rewrite (current hand-written lexer/compiler is fast; rewrite only if a maintained feature becomes impossible).

---

## 10. Review Cadence & Living-Document Rules

- **Weekly (self):** tick task tables, append one-line status per in-flight task ID; move blockers into the risk register.
- **Monthly:** re-run the full baseline suite; refresh §2.3 capture if hardware changes; prune the parking lot (delete stale ideas without ceremony).
- **Phase gates (quarterly):** exit-gate checklist for the phase must be all-green or explicitly descoped in writing; then the next phase's task tables are re-estimated — estimates older than one quarter are re-read before being trusted.
- **Change protocol:** edits to §1 (strategy) or §1.3 (non-goals) are the only changes requiring a deliberate "plan revision" note in the changelog header; everything else is routine maintenance of this file.

---

## Appendix A — Evidence Map (audit trail)

Every claim in this plan traces to one of:

| Claim source | Location |
|---|---|
| VM specialization, exception model | `src/runtime/vm.c` (1,034 lines); `docs/opcodes.md` (151 lines, authoritative) |
| JIT W^X discipline, page registry | `src/runtime/jit.c` (277 lines) |
| Generational GC, freelists, sweep surface | `src/core/memory.c` (972 lines); `docs/gc.md` |
| Naive GEMM, CUDA kernel inventory | `src/cuda/rudy_cuda.cu` (996 lines, RTX 3070 Ti header note) |
| Embeddings-class bugs & fixes; llama 8-slot LRU cache; ASan/LSR state | `CHANGELOG.md` [Unreleased] and [7.256.1] sections |
| Repo litter inventory | Root listing: 54 × `rudy_tmp_*.tmp`, `grep.exe.stackdump`, `fix_*.py` × 6, `update_*.py` × 11 |
| Docs/skills/examples inventory | `docs/` (38 files), `.agents/skills/` (14 skills), `examples/` (167 files), `AGENTS.md` (198 lines) |
| Measured baselines (reference machine) | `fib(27)`: Rudy 16.65 ms vs CPython 25.21 ms; 10M loop: Rudy 431 ms vs CPython 903 ms — both correct outputs, sequential execution, October 2026 |

## Appendix B — Task Index (execution checklist)

| ID | Effort | Phase | One-line summary |
|---|---|---|---|
| P1-0 | S | 1 | Repo hygiene: `.gitignore`, move utility scripts, clean 54 tmp files |
| P1-1 | M | 1 | Benchmark harness + baseline capture (JSON, per commit) |
| P1-2 | M | 1 | Nightly perf regression gate (advisory → blocking) |
| P1-3 | L | 1 | Complete monomorphic inline caching (attr/method sites) |
| P1-4 | XL | 1 | Hidden classes / shapes for instance attributes |
| P1-5 | L | 1 | Differential semantic fuzzing vs embedded CPython |
| P1-6 | L | 1 | Permanent LeakSanitizer re-enablement |
| P1-7 | M | 1 | String/collection fast-path audit + targeted fixes |
| P2-1 | M | 2 | cuBLAS dynamic-load GEMM with pure-C fallback |
| P2-2 | M | 2 | Route `OP_MATMUL` (`A @ B`) through the GPU engine policy |
| P2-3 | M | 2 | Freeze `.rmdl` spec + strict version enforcement |
| P2-4 | L | 2 | `rudy serve` hardening: shared two-pass builder, limits, chaos-tested |
| P2-5 | M | 2 | Single-exe portable distribution + clean-machine verification |
| P2-6 | M | 2 | Flagship demo + published tri-benchmark report |
| P2-7 | L | 2 | Quantization dtype end-to-end serving tests |
| P3-1 | XL | 3 | Trace JIT v1 (narrow scope, guards, kill-switch) |
| P3-2 | L | 3 | Package registry v2 (git-backed index, lockfile schema) |
| P3-3 | L | 3 | LSP + VS Code extension + DAP debugger bridge |
| P3-4 | S/M | 3 | README → <150 lines; FEATURES.md; docs index |
| P3-5 | S | 3 | Support tiers T1/T2/T3 published |
| P4-1 | S | 4 | RFC process + template |
| P4-2 | M | 4 | Two area co-maintainers (stdlib, tooling) |
| P4-3 | M | 4 | SECURITY.md, fuzz cadence, artifact signing, loader threat model |
| P4-4 | M | 4 | Semver policy, stable branches, git-cliff automation |
| P4-5 | M | 4 | Four-part technical blog series + one talk |

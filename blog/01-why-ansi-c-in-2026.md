# Why ANSI C in 2026

*Part 1 of "Building a Language and an LLM Runtime in C11" — the zero-dependency thesis.*

**Status:** draft, October 2026 · **Reading time:** ~9 min · **Sources:** `README.md`, `docs/build.md`, `docs/wasm.md`, `docs/cloudflare-workers.md`, repository census (grep, October 2026)

---

Choosing C11 for a brand-new language runtime in 2026 reads, at first
glance, like nostalgia — or masochism. Rust exists. Zig exists. Go would
gladly take the job. Every job posting says memory safety, and every
conference talk says rewrite it in something with a borrow checker.

This post is the argument for why we did it anyway, why the language core
of RudyLang is pure C11 with **zero third-party dependencies**, and what
that decision buys that a safer, fancier language cannot. It is also an
honest accounting of the price.

## The census first

Before any thesis, the facts. As of October 2026, the language core of
RudyLang — compiler, bytecode VM, standard library, tensor engine, JIT,
serving layer — is:

| Measure | Value | How counted |
|---------|-------|-------------|
| C/H files in `src/` + `include/` | 390 | `find src include -name '*.c' -o -name '*.h' \| wc -l` |
| Lines in `src/**/*.c` | 130,918 | `xargs wc -l` |
| Lines in `include/**/*.h` | 9,263 | `xargs wc -l` |
| **Total** | **~140,000 lines of C11** | sum of the two above |
| Third-party libraries required to build the core | **0** | clone → `cmake` → build |
| Third-party libraries required to *run* the core | **0** | a static exe and nothing else |

The core language — significant-whitespace parsing, OOP, closures,
decorators, generators, pattern matching, actors, asyncio, FFI, SQLite,
regex, HTTP, a WASM interpreter, a tensor/autograd stack, and an x86-64
trace JIT — fits in ~140K lines with no dependencies. Optional
acceleration (CUDA, llama.cpp, NVML) is *runtime-optional*: the README
says it plainly — "Platform-specific acceleration and integrations use
optional native dependencies; not every feature is available on every OS
or backend." The language never requires them to exist.

## What zero dependencies actually buys

**1. Onboarding is two commands.** There is no package manager for the
compiler itself, no lockfile, no `node_modules` of transitive trust, no
version solver, no deprecation drama. Clone, `cmake -B build`, build. That
is the whole story on Windows (MSVC), Linux (gcc/clang), and macOS. Every
dependency you don't have is a supply-chain attack you can't have, a
version conflict you can't hit, and an install step your user can't fail.

**2. The whole thing is auditable.** 140K lines is a lot, but it is
*finite and flat*: one person can hold the architecture in their head,
and a motivated reviewer can read all of it in a quarter. Compare that
with a runtime that arrives with 300 transitive npm crates or a Python
environment whose total dependency LOC nobody has ever summed. When the
GC has a bug, there is nowhere for it to hide — the allocator is ours,
the write barrier is ours, the object layouts are ours.

**3. C is the only universal ABI.** This is the quiet superpower. C11
interops with everything that exists: every OS API, every FFI, every
debugger, every profiler, every scripting binding, every microcontroller
toolchain. When Rudy embeds SQLite, calls NVML, hosts WASM modules, or
links llama.cpp, it is doing the thing the entire computing world was
already built to support. A language runtime that is itself a C program
is embeddable by *every* other language for free.

**4. Everything is a first-class target.** The same C11 core that builds
on the desktop also produced a WASM interpreter written in C11 so Rudy
can *run* WASM modules (`docs/wasm.md`), and runs on Cloudflare Workers
(`docs/cloudflare-workers.md`). C compilers exist for more platforms than
any other language's compiler — including the ones that don't have Rust
toolchains yet.

**5. Distribution collapses to file copy.** The `rudy build` subcommand
appends compiled bytecode to a copy of the interpreter with an
`RDYCTAIL` footer (`docs/build.md`) and produces a standalone executable
— the verified behavior table records a 208 KB `hello.exe`. No installer,
no runtime download, no virtual environment. For the LLM serving story in
part 3 of this series, that becomes "one exe serves an OpenAI-compatible
API," and for edge deployments it becomes "a container with a single
static file."

## Why C11 and not "C"

The label matters. C11 — the 2011 revision — is a different language from
the K&R-flavored C people fear: `stdint.h` fixed-width integers,
`_Static_assert`, designated initializers, `_Thread_local`, `_Atomic`,
anonymous structs. Rudy's core uses modern C idioms and compiles clean
under MSVC, gcc, and clang. What C11 does *not* have is a memory safety
net — which brings us to the price.

## The honest price

C is unsafe. We don't pretend otherwise; we pay for the deficit in test
infrastructure instead:

- **Sanitizer builds in the loop.** AddressSanitizer/UBSan builds run the
  suite; several historical bugs (documented in the repo's benchmark
  KNOW-ISSUES lineage) were caught by ASan builds rather than by humans.
- **221 test suites.** The full suite runs in about 90 seconds and gates
  every change; suites are added as deterministic repros, not vibes.
- **A differential fuzzer against CPython** (part 4 of this series)
  generates random programs in the shared Rudy/Python subset and demands
  byte-identical normalized output. It has caught dictionary-ordering,
  integer-wraparound, and parsing bugs — the class of bug that unit tests
  miss because nobody thought to write them.
- **GC stress mode** (`DEBUG_STRESS_GC`) to force collections at
  pathological points, because GC bugs are timing bugs.

That is the trade in one sentence: **C's unsafety is a tax paid in CI
minutes and harness code, not in runtime dependencies.** Whether that
trade is right depends on what you're building — see below.

## When you should *not* do this

To keep the thesis honest, the counterargument:

- If your product is a *package ecosystem* — you need ten thousand
  libraries on day one — building in C gives you the worst starting
  position imaginable. Rudy cheats by being Python-shaped, so the
  pedagogical surface is familiar while the standard library is native.
- If your team cannot afford sanitizer CI and a fuzzing harness, C's
  tax will be paid in CVEs instead. The infrastructure isn't optional;
  it *is* the memory safety strategy.
- If you need to iterate on language design daily with dozens of
  contributors, Rust's tooling (cargo, rustdoc, clippy) pays for itself.

## The thesis, compressed

The language is the easy part; distribution is the moat. A runtime that
compiles from source with zero dependencies, runs everywhere a C compiler
exists, copies as a single file, and can be read end-to-end by one
committed person is a *product* decision, not an aesthetic one. That is
why the core of RudyLang is ANSI C11 in 2026 — and why the next three
posts in this series are all, in one way or another, consequences of this
choice: a VM designed for specialization (part 2), a model runtime that
ships as one exe (part 3), and a correctness strategy where CPython is
the spec (part 4).

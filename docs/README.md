# RudyLang Documentation

Reference documentation for Rudy v7.5+.

| File | Topic |
|------|-------|
| [`grammar.ebnf`](grammar.ebnf)       | Canonical ISO EBNF grammar — the source of truth for syntax. |
| [`grammar.md`](grammar.md)           | Plain-English walkthrough of the grammar, with cross-references to examples. |
| [`build.md`](build.md)               | `rudy build` standalone bundler — verified ground truth. |
| [`opcodes.md`](opcodes.md)           | Per-opcode reference with stack effects. |
| [`gc.md`](gc.md)                     | Generational mark-and-sweep GC tuning guide. |
| [`jit.md`](jit.md)                   | JIT thresholds, promotion rules, x86-64 calling convention. |
| [`gpu.md`](gpu.md)                   | Tensor engine and `gpu.*` module. |
| [`actor.md`](actor.md)               | Actor model semantics and message ordering. |
| [`coverage.md`](coverage.md)         | How to run and read gcov/lcov coverage locally. |
| [`debugger.md`](debugger.md)         | `rudy --debug` and the `(rdb)` interactive prompt. |
| [`profiler.md`](profiler.md)         | `rudy --profile` opcode histogram. |
| [`package-manager.md`](package-manager.md) | `rudy pkg`, `rudy_package.json`, lock file, registry protocol. |
| [`types.md`](types.md)               | Type system, coercions, integer overflow, equality. |
| [`ffi.md`](ffi.md)                   | `import ffi` C foreign-function interface and safety model. |
| [`format.md`](format.md)             | `rudy format` built-in auto-formatter. |
| [`stdlib.md`](stdlib.md)             | Comprehensive Standard Library reference (`itertools`, `collections`, `math`, `toml`, `heapq`, `ipaddress`, `bz2`, `lzma`, `shlex`, `mimetypes`, `cookies`). |
| [`tooling.md`](tooling.md)           | CLI tooling, test runner, doc generator, benchmarks, `--disassemble`, and `--dump-ast`. |

## Conventions

Every doc file in this directory:

* Is **authoritative** — if a doc contradicts the source, the doc wins
  and a `docs:` PR should fix the source.
* Includes a **See also** section at the end linking to related files,
  source headers, and example scripts.
* Calls out **Limitations** explicitly (no aspirational features).
* Documents **safety** for any module that touches the OS, filesystem,
  network, or FFI.

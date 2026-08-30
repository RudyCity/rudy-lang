# Rudy Fuzzing

This directory contains the **libFuzzer harness** for the Rudy
compiler. The fuzzer's job is to find crashes, hangs, and
undefined behavior in the parser, the AST builder, the code
generator, and the constant pool.

> **Scope:** The fuzzer exercises `compile()` only. It does
> **not** execute the bytecode. Running arbitrary bytecode is
> unsafe by design (the VM has `OP_TRY` / `OP_RAISE` but no
> memory isolation), and a "crash" in the VM under fuzzer
> input is not a meaningful test of the language.

## What is being tested

* The **lexer** — tokenization of arbitrary byte sequences.
* The **parser** — Pratt operator precedence, indentation
  handling, error recovery.
* The **code generator** — opcode emission, constant
  deduplication, jump patching.
* The **type checker / resolver** — local scope tracking,
  upvalue resolution, superclass wiring.

## What is NOT being tested

* The **VM dispatch loop** — see the scope note above.
* The **GC** — `collectGarbage()` is called on `freeVM()`, but
  fuzzer inputs rarely exercise the GC. A separate
  GC-targeted fuzzer is a roadmap item.
* The **JIT** — not linked into the fuzzer.
* The **bundler** — `rudy build` is a CLI tool with a
  different input model (a file path, not bytes).

## Quick start

### Build

```sh
./fuzz/build.sh
```

This produces `fuzz/build/compile_fuzzer`. Requires Clang 14+
on Linux (or macOS).

### Run for 60 seconds

```sh
./fuzz/build.sh run 60
```

The fuzzer:

1. Starts with the corpus in `fuzz/seed/`.
2. Mutates the corpus to find new coverage.
3. Reports new coverage in real time.
4. Exits after 60 seconds and prints a coverage summary.

### Run forever (until you Ctrl-C)

```sh
./fuzz/build/compile_fuzzer fuzz/seed/ -artifact_prefix=fuzz/build/
```

## After a crash

When libFuzzer finds a crash, it writes a reproducer file to
the artifact prefix (default: `./crash-<hash>`). To triage:

```sh
./fuzz/build/compile_fuzzer crash-<hash>
```

This re-runs the crash with full sanitizer output. The output
will look like:

```
==12345==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x...
READ of size 4 at 0x...
    #0 0x... in parsePrecedence (src/compiler.c:1234)
    #1 0x... in expression (src/compiler.c:567)
    ...
```

Steps to fix:

1. `git add` the reproducer (so the test is preserved).
2. Write a regression test in `tests/test_runner.c` that
   calls `interpret(repro_contents)` and asserts it does
   **not** crash.
3. Fix the bug in `src/compiler.c`.
4. Confirm the regression test fails before the fix and
   passes after.
5. Confirm the fuzzer no longer finds the same crash.

## CI integration

The `fuzz` job in `.github/workflows/ci.yml` runs the
harness for 60 seconds on every push to master and on every
PR. On crash, the reproducer is uploaded as a workflow
artifact. The CI uses the same build script (`fuzz/build.sh`).

## Seed corpus

The `fuzz/seed/` directory contains three small `.rdy`
files that exercise the lexer's hot paths:

| File             | What it covers |
|------------------|----------------|
| `hello.rdy`      | Identifiers, string literals, `print` |
| `control_flow.rdy` | `for` loops, `if`/`else`, `def`, function calls |
| `classes.rdy`    | Class declaration, methods, attribute access |

A fuzzer with a richer seed corpus finds bugs faster. If
you find a new class of inputs that triggers a bug, **add
the minimal reproducer to the seed directory** so future
fuzz runs are more efficient.

## Tuning

Useful libFuzzer flags:

| Flag | Effect |
|------|--------|
| `-max_total_time=600` | Run for 10 minutes. |
| `-max_len=4096` | Cap input size to 4 KB (default 1 KB). |
| `-jobs=4 -workers=4` | Parallel fuzzing on 4 cores. |
| `-print_final_stats=1` | Print coverage at the end. |
| `-use_value_profile=1` | Track which input bytes affect which branches (slower but more thorough). |

A typical development loop:

```sh
./fuzz/build.sh                              # build
./fuzz/build/compile_fuzzer fuzz/seed/ \
    -max_total_time=300 -print_final_stats=1 # fuzz for 5 min
```

## See also

* `fuzz/compile_fuzzer.c` — the harness.
* `fuzz/build.sh` — the build script.
* `tests/test_runner.c` — the unit tests that any
  fuzzer-found crash should be added to as a regression.
* `.github/workflows/ci.yml` — the `fuzz` job.

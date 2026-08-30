# Rudy Coverage — Local Workflow

This document explains how to **run coverage locally** for
debugging and how to **read the report** that the CI generates.

> **Authority:** This file documents the workflow in
> `.github/workflows/ci.yml` and the gcov/lcov setup it uses. When
> the workflow disagrees with this file, the workflow wins.

## What gets measured

The CI coverage job instruments **only the C source under `src/` and
`include/`**. It does **not** instrument:

* `tests/` — the test files themselves (we want to know if our
  tests cover our code, not whether the tests are themselves
  tested).
* `examples/` — these are smoke tests, not unit tests. Counting
  them in the coverage report would inflate the numbers.
* Third-party headers and system headers — automatically filtered
  by `lcov --remove '/usr/*'`.

## Local workflow

### 1. Configure with coverage flags

```sh
cmake -B build-cov \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_FLAGS="--coverage -O0 -g" \
  -DCMAKE_EXE_LINKER_FLAGS="--coverage"
```

`--coverage` is a shorthand for `-fprofile-arcs -ftest-coverage` (gcc/
clang). It produces `.gcno` files at build time and `.gcda` files
at runtime. The `.gcda` files are what `lcov` reads.

### 2. Build and run

```sh
cmake --build build-cov -- -j
./build-cov/rudy_test
# Optionally run examples
for f in examples/*.rdy; do ./build-cov/rudy "$f" >/dev/null; done
```

### 3. Capture and report

```sh
lcov --capture --directory build-cov --output-file coverage.info

# Strip out system headers
lcov --remove coverage.info '/usr/*' '*/CMakeFiles/*' --output-file coverage.info

# Human-readable HTML report
genhtml coverage.info --output-directory coverage-html
# Open coverage-html/index.html in your browser
```

## Reading the HTML report

Open `coverage-html/index.html`. The top-level table lists each
**directory** (we only have one: `src/`). Click into it to see
**per-file** coverage. Each file shows:

* **Line coverage** (default) — `%` of executed lines.
* **Function coverage** — `%` of functions that were called at
  least once.
* **Branch coverage** (when enabled with `--rc lcov_branch_coverage=1`)
  — `%` of `if`/`while`/`?:` branches taken.

The **per-file view** color-codes lines:

* 🟢 **Green** — covered.
* 🔴 **Red** — uncovered.
* 🟡 **Yellow** — partially covered (a branch was missed).

## Reading the CI summary

The CI prints a coverage summary at the end of the job. The
relevant lines look like:

```
=== Coverage summary ===
Filename                        Lines    Exec  Branch
src/vm.c                        1200     843   612/832
src/compiler.c                  1850    1502   920/1100
...
```

`Exec` is the number of lines that were executed at least once.
`Branch` is `taken/not-taken`. **Line coverage is what the badge
shows on codecov.io.**

## What 80% means in this codebase

The `.codecov.yml` target is set to **80% line coverage**. This is
a stretch goal — the current value is below that on purpose. The
target is the "green" threshold; the actual percentage will be
yellow or red until the test suite grows.

Why 80%? It's the conventional number in the C systems world
(Rust, Go, and the Linux kernel all use similar or higher targets
in their CI). For an interpreter with tight integration between
the parser, the compiler, the VM, the GC, and the stdlib, 80% is
realistic *but* requires deliberate test-writing. Pushing for 90%+
usually means writing tests for the `print("error: ...")` paths
in the error handlers, which is busy work.

## Adding coverage for a new file

1. Add a new file under `src/`.
2. **No additional setup is required** — the `--coverage` flag
   applies to every translation unit in the build.
3. Run the local workflow above.
4. The new file will appear in `coverage-html/src/`. The first
   number you'll see is its coverage with the *current* test
   suite. To raise it, add a `test*` function in
   `tests/test_runner.c`.

## What is NOT measured

* **The bundler** (`buildStandaloneExecutable` in `src/main.c`).
  It is exercised by the new `testStandaloneBundler` (added in
  v7.4.0), so it will be green.
* **The JIT** — it is conditionally compiled in
  (`RUDY_JIT_X86_64`). The CI build uses gcc without that flag, so
  the JIT code shows as "not instrumented", not as "uncovered".
* **The GPU module** — same conditional compilation story. The
  functions exist in the source tree but are only compiled when
  the GPU feature is enabled.

## Debugging: coverage says a function is uncovered but I just tested it

Common causes:

1. **The test didn't actually reach that code path.** Add a
   `print()` (or use a debugger) to confirm the test reaches the
   line.
2. **The test failed silently.** A `print()` followed by a return
   is "covered" — only the lines **before the return** are
   counted.
3. **The function is conditionally compiled.** Coverage of `#ifdef
   RUDY_JIT_X86_64` blocks depends on whether the flag is set at
   build time.
4. **The test exited before gcda files were flushed.** Coverage
   data is written when the process exits cleanly. If the test
   segfaults, the `.gcda` file for the last function is missing
   or stale.

## See also

* `.github/workflows/ci.yml` — the `coverage` job.
* `.codecov.yml` — the codecov configuration.
* `docs/build.md` — why the bundler is the only test that
  actually spawns a subprocess.
* `docs/ffi.md` — the FFI tests are the trickiest to cover
  because the test fixture must be C code.

# Contributing to RudyLang

Thank you for your interest in Rudy! This document is the **60-second
guide** for new contributors. The full engineering rules live in
[`AGENTS.md`](AGENTS.md) — please read it before opening a PR.

> **TL;DR** — fork, branch, write code that follows `AGENTS.md` §2,
> run the test suite, open a PR.

> **Before you build** — check [SUPPORT.md](SUPPORT.md) for what is held to the highest bar (T1 Core / T2 AI flagship vs best-effort T3), and read [rfcs/README.md](rfcs/README.md) first if your change touches language semantics, stdlib APIs, or a file format.

## What to work on

| Difficulty | Where to look |
|------------|---------------|
| **Easy**   | Pick a mapped item from [GOOD_FIRST_ISSUES.md](GOOD_FIRST_ISSUES.md) (label `good first issue`). Common: add a test for a builtin in `tests/test_runner.c`, fix a typo in `docs/`, add an example script. |
| **Medium** | Issues labeled `help wanted`. Common: implement a new opcode, add a new builtin, write a doc page that fills a gap in `docs/`. |
| **Hard**   | Anything touching the GC, the VM dispatch loop, the JIT, or the FFI bridge. These need a design discussion **before** code. |

If you don't see an issue for the thing you want to build, **open one
first**. A 5-line "I want to add X" issue is much cheaper to redirect
than a 500-line PR.

## The 5-minute "good first issue"

Pick any builtin in `src/stdlib/` that does not yet have a
regression test in `tests/test_runner.c`. Add a 20-line `test*` function
that calls it and asserts the return value. Run `rudy_test`. Open a PR.
That's it.

## Maintainers & area routing

RudyLang runs a co-maintainership charter with two chartered area leads
(**stdlib** and **tooling**). What may be merged without asking, what
needs an RFC, and how decisions escalate are defined in
[MAINTAINERS.md](MAINTAINERS.md). In practice:

- Touching only `src/stdlib/` (or `src/tooling/`, `editors/`, `tools/`)?
  Your PR is reviewed by that area lead.
- Touching semantics, syntax, stdlib APIs, or a file format? Expect the
  `rfc-needed` label and read [rfcs/README.md](rfcs/README.md) first.
- First contribution? Start from [GOOD_FIRST_ISSUES.md](GOOD_FIRST_ISSUES.md).
- Joining as a maintainer? [docs/onboarding.md](docs/onboarding.md) is the path.

## PR workflow

```
1. Fork the repo
2. git checkout -b my-feature
3. Write code, write tests
4. cmake -B build -DRUDY_WERROR=ON
5. cmake --build build --config Release
6. ./build/Release/rudy_test   # ALL 37+ test suites must pass
7. Run examples/01..29 to smoke-check
8. git add -A
9. git commit -m "feat: ..."
10. git push origin my-feature
11. Open a PR using the template
```

## Mandatory pre-PR checks (per AGENTS.md §2)

- [ ] **Build is clean.** `cmake -B build -DRUDY_WERROR=ON && cmake
      --build build --config Release` produces zero warnings.
- [ ] **All tests pass.** `./build/Release/rudy_test` reports "ALL
      N TEST SUITES PASSED SUCCESSFULLY!" with N ≥ the count in
      `CHANGELOG.md`.
- [ ] **All examples run.** No new regression in
      `examples/0?_*.rdy` through `examples/29_*.rdy`.
- [ ] **Version bumped if user-visible.** If your change adds,
      removes, or alters a public API, bump `RUDY_VERSION` in
      `include/rudy/common.h` (SemVer: PATCH for fixes, MINOR for
      features, MAJOR for breaking changes).
- [ ] **CHANGELOG.md updated.** Add an entry under the new version
      using the `### Added` / `### Changed` / `### Fixed` sections.
- [ ] **README.md updated** if you changed CLI flags, syntax, or
      stdlib API.
- [ ] **Conventional commit message.** `feat:`, `fix:`, `refactor:`,
      `perf:`, `docs:`, `test:`. The body should explain **why**, not
      **what** (the diff already shows the what).
- [ ] **Untrusted-length checklist** for changes to a container parser
      (`src/ai/**` loaders and converters, `src/tooling/pkg_registry.c`,
      `src/ai/nn_extra.c` SafeTensors, ONNX/MLX importers):
      - every count/size/offset read from the file passes through
        `include/rudy/core/safe_arith.h` before it reaches
        `malloc`/`calloc`/`memcpy` or becomes a loop bound;
      - no pointer into a buffer survives a `realloc` of that buffer
        (store offsets, re-derive the pointer);
      - a new parser reuses the existing bounded reader rather than
        starting a parallel one;
      - a hostile-input fixture exists for every new header field and is
        registered in `tests/security/p0_regressions.rdy` and
        `tests/fixtures/security/README.md`.

## Code style

The C source uses:

* **C11** with `<stdio.h>`, `<stdlib.h>`, `<string.h>`, `<math.h>`,
  `<time.h>`, `<stdbool.h>`, `<stdint.h>`. No external dependencies.
* **camelCase** for functions and local variables.
* **PascalCase** for structs and types.
* **UPPER_SNAKE_CASE** for macros and enum members.
* **Two-space indentation.** No tabs.
* **All heap allocations through `reallocate()`** and the
  `ALLOCATE` / `GROW_ARRAY` / `FREE_ARRAY` macros.
* **GC safety:** when storing a newly-allocated `Obj*` in a table or
  parent object, `push(OBJ_VAL(obj))` first, do the store, then
  `pop()`. The 5-dim sweep in `AGENTS.md` §"POST_CHANGE_INTEGRITY"
  will catch violations, but a one-time review is faster.

## Adding a new doc

`docs/README.md` is the index. To add a new doc:

1. Write the file under `docs/` (e.g. `docs/my-new-topic.md`).
2. Add a row to the table in `docs/README.md` with a one-line
   description.
3. Cross-reference the related source files in a "See also" section
   at the bottom of your new doc.
4. If the doc describes a new **opcode** or **builtin**, link to it
   from `docs/opcodes.md` or `docs/ffi.md` (or whichever existing doc
   is closest).

## The 5-dim sweep

Before you push, mentally run the 5-dim sweep from
[`AGENTS.md`](AGENTS.md#post_change_integrity):

* **GAP_SCAN** — uncovered paths, missing imports.
* **MISSING_CHECK** — error handling, validation, types, tests.
* **BOTTLENECK_DETECT** — sync-in-async, N+1, memory leaks, unbounded
  operations.
* **CROSS_REF_VALIDATE** — callers, consumers, config refs, dead code.
* **REGRESSION_SURFACE** — adjacent modules, contract breaks,
  side-effects.

If you find something in the sweep, fix it before pushing. If the
sweep reveals a problem you can't fix in scope, open a separate PR
for the fix.

## Reporting bugs

Use the **bug report** issue template. Include:

* Rudy version (`RUDY_VERSION` from `include/rudy/common.h`)
* OS and CPU architecture
* A 5-line script that reproduces the bug
* The actual output vs. the expected output
* Full stdout and stderr

## Suggesting features

Use the **feature request** issue template. The maintainers
particularly want to see:

* The **use case** (what are you trying to do?)
* Why existing features don't solve it (which ones did you try?)
* A **proposed syntax** (even rough) — this dramatically increases
  the chance the feature gets built
* An **example** of how a user would write the new feature

## Reporting doc typos

Use the **docs typo** issue template. Minimal: file path, line
number, current text, suggested text. PRs that fix typos are merged
on sight.

## License

By submitting a contribution, you agree that your contribution is licensed
under the [Apache License, Version 2.0](LICENSE), unless explicitly agreed
otherwise. Do not include third-party code without documenting its license,
source, and any required notices.

## See also

* [`AGENTS.md`](AGENTS.md) — the engineering rules
* [`MAINTAINERS.md`](MAINTAINERS.md) — the co-maintainership charter
* [`GOOD_FIRST_ISSUES.md`](GOOD_FIRST_ISSUES.md) — the standing entry queue
* [`docs/README.md`](docs/README.md) — the documentation index
* [`CHANGELOG.md`](CHANGELOG.md) — release history
* [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) — the PR checklist

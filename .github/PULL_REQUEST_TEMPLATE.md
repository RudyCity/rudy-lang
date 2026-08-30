---
name: Pull request
about: Submit a code, doc, or test change
title: ''
---

## What does this PR do?

One-paragraph description. Link to the relevant issue with
"Closes #N" or "Fixes #N" if applicable.

## Type of change

- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New feature (non-breaking change that adds functionality)
- [ ] Breaking change (fix or feature that would cause existing
      behavior to change)
- [ ] Documentation / docs only
- [ ] Test only
- [ ] Refactor (no behavior change)

## Mandatory pre-PR checks (per AGENTS.md §2)

- [ ] **Build is clean with `-Werror`.**
      `cmake -B build -DRUDY_WERROR=ON && cmake --build build --config Release`
      produces zero warnings.
- [ ] **All tests pass.** `./build/Release/rudy_test` reports
      "ALL N TEST SUITES PASSED SUCCESSFULLY!" with N ≥ the
      count in `CHANGELOG.md`.
- [ ] **All examples run.** No regression in
      `examples/0?_*.rdy` through `examples/29_*.rdy`.
- [ ] **Version bumped** (if user-visible change).
      `RUDY_VERSION` in `include/rudy/common.h` was updated.
- [ ] **CHANGELOG.md updated** with an entry under the new
      version using the `### Added` / `### Changed` / `### Fixed`
      sections.
- [ ] **README.md updated** if CLI flags, syntax, or stdlib API
      changed.
- [ ] **Conventional commit message.** `feat:`, `fix:`,
      `refactor:`, `perf:`, `docs:`, or `test:`.

## 5-dim sweep

The maintainers will run the 5-dim sweep from
[`AGENTS.md`](AGENTS.md#post_change_integrity). You can save them
time by confirming you've thought about each dimension:

- [ ] **GAP_SCAN** — No uncovered paths, missing imports, or
      stubs.
- [ ] **MISSING_CHECK** — Error handling, validation, and types
      are present where they matter.
- [ ] **BOTTLENECK_DETECT** — No sync-in-async, N+1, memory leaks,
      or unbounded operations.
- [ ] **CROSS_REF_VALIDATE** — Callers, consumers, and config refs
      are consistent.
- [ ] **REGRESSION_SURFACE** — Adjacent modules still work; no
      contract breaks or side-effects.

## Test plan

How did you test this? Which scripts did you run? What did the
output look like?

## Related issues

Link any related issues or PRs.

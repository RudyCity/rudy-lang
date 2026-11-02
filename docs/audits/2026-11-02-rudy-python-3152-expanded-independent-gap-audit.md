# Rudy Lang CPython 3.15.2 — Expanded Compatibility Audit (2026-11-02)

## Verified execution

- Native Windows binary: `build/Release/rudy.exe`, pinned CPython 3.15.2 oracle.
- Main differential manifest `tests/python_compat/cases.json`: **239 PASS / 0 FAIL / 0 bridged** (independently rerun, exit 0).
- Python compatibility unittest: **82 PASS / 0 FAIL**.
- Expanded, *disjoint* smoke `tools/python_compat/expanded_smoke_20261102.py`: **7 PASS / 9 FAIL** across 16 previously untested features. Raw source and stdout/stderr comparison: `docs/audits/python-compat-expanded-smoke-20261102.json`.
- Therefore **full CPython conformance is NOT certified (G0 NO-GO)** despite green main differential.

## Expanded failures, prioritized

| Priority | Independent failing case | Gap and required correction |
|---|---|---|
| P0 | dict_iteration_mutation | Iterator must detect dictionary size changes and raise RuntimeError instead of yielding stale next item |
| P1 | zip_strict_mismatch | Implement `zip(strict=True)` with unequal-length detection and ValueError; verify keyword argument binding |
| P1 | generator_send | Add `generator.send(value)` with correct suspended frame injection and generator protocol |
| P1 | mro_diamond | Class hierarchy `__mro__` must include root `object`; verify C3 on harder diamonds |
| P1 | lambda_keyword_only | Implement star separator, keyword-only parameters and defaults in lambda parsing, local slots and invocation |
| P1 | fstring_debug | Implement Python f-string debug `{x=}` preserving expression spelling, conversion and format specs |
| P1 | exception_group | Implement `ExceptionGroup`, `except*` splitting and rethrow according to CPython semantics |
| P1 | unicode_surrogate_escape | Account for CPython isolated surrogate codepoints without invalid UTF-8, explicitly define surrogate representation |
| P2 | numeric_identity_fresh | Preserve CPython allocation identity for separately boxed integer objects; current unboxed int path equates values for `is` |

## Already passing additional probes

- Partial consumption of zip/enumerate across distinct iterators.
- Lazy map/filter iterating a list extended before consumption.
- Captured closure variable before assignment throws catchable NameError.
- List comprehension does not leak loop variable.
- Match guard execution.
- Other existing 239 cases remain green.

## Repository safety and release gate

At audit time, unrelated concurrent changes are underway in `master` across compiler, VM, object model, import system, LFM3 source, and Python fixture manifest. Do not run reset/clean/stash or commit those changes. The 239-pass source may include **uncommitted** type-alias and lazy-import changes; it is not yet a clean-revision release certificate.

Recommended next batch: first isolate and fix mutation-detection iterator tests with scoped regression; then keyword-aware strict zip, generator.send, MRO, parser syntax, and exception groups. Run native full regression, sanitizer/GC stress, JIT, Windows and Linux conformance and a larger independent corpus before any G0 GO.

## Subsequent scoped commit

The M9 type alias and lazy-import source, tests, and 239-case proof were committed on master as `dc3b76f`. The unrelated LFM3 and modified I/O files were not included. This appendix and the separate expanded 16-case audit are retained in a follow-up documentation commit. G0 remains NO-GO.

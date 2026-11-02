# Rudy Lang CPython 3.15.2 — M11 Generator Resume / send (2026-11-02)

## Implemented natively

- `generator.send(value)` is routed through the native generator method dispatcher. It resumes a suspended yield expression with the supplied value.
- Ordinary `next(generator)` resumes with `None`. First non-None `send` raises catchable `TypeError`; completion raises `StopIteration`.
- The generator frame is preallocated at function invocation, so unstarted status is based on `ipOffset == 0`, **not** `frameSlots == NULL`.
- Compiler no longer appends `OP_NONE` after normal `OP_YIELD`, which previously overwrote the sent value. Generator-comprehension and yield-from paths discard the unneeded resume result with `OP_POP`, avoiding operand-stack leaks and protecting legacy .rdy behavior.

## Verified

- Windows native Release build PASS.
- Pinned CPython 3.15.2 main differential **239/239 PASS**, 0 skipped / bridged.
- Python compatibility unittest **85/85 PASS**, including 7 generator send/next parity examples.
- Rudy Modern Expressions smoke `MODERN_EXPRESSIONS_TEST_PASS`.
- Additional `yield from [1, 2]` smoke outputs `[1, 2]`.
- Independent 16-case expanded smoke **11 PASS / 5 FAIL** (earlier 10/16), with generator.send now PASS.
- Reproduction and raw evidence: `tests/python_compat/test_m11_generator_send.py`, `docs/audits/python-compat-m11-direct-check.json`, `docs/audits/python-compat-expanded-smoke-20261102.json`.

## Still pending

- Generator `.throw()`, `.close()`, `yield from` delegation of `send()/throw()/close()`, `GeneratorExit`, exception state across suspended frames, GC stress.
- Five expanded independent failures: isolated surrogate codepoint support, CPython numeric allocation identity, lambda keyword-only syntax, f-string debug syntax and ExceptionGroup/except*.
- A fully green 239-case manifest does not certify CPython 3.15.2. Full gate remains **G0 NO-GO**.

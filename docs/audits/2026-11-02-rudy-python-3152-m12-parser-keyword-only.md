# Rudy Lang CPython 3.15.2 — M12 Parser and Keyword-only Binding Audit (2026-11-02)

## Changes made

- f-string debug `f'{expression=}'` evaluates the expression and retains the expression spelling, using `repr()` by default. The existing `f'{x==y}'` comparison path remains intact.
- Bare-star keyword-only lambda parameters `lambda a, *, b=2: ...` supported natively, including required keyword-only arguments, default values, explicit overrides and catchable TypeError for missing or extra positional parameters.
- Native `ObjFunction` gains `kwOnlyStart` and per-parameter default indices; direct opcode call fast paths now defer to the checked argument binder when a lambda needs keyword-only semantics. Exception routing for direct calls preserves Python try/except behavior.

## Verified

- Windows Release build: PASS.
- Official pinned CPython 3.15.2 differential: **253 PASS / 0 FAIL**, including 14 added f-string/lambda fixtures; 0 skipped/bridged/timeouts. Evidence `docs/audits/python-compat-m12-expanded-direct-check.json`.
- Python compatibility unittest: **86 PASS / 0 FAIL**; targeted M12 tests all pass.
- Rudy Modern Expressions `MODERN_EXPRESSIONS_TEST_PASS`.
- Expanded independent 16-case smoke: **13 PASS / 3 FAIL**. Raw `docs/audits/python-compat-expanded-smoke-20261102.json`.

## Unverified and open gaps

- Numeric allocation identity (unboxed int `is`), surrogate Unicode codepoints in native string values, and full `ExceptionGroup`/`except*` remain nonconforming in independent smoke.
- Lambda `*args`/`**kwargs`, positional-only markers, arbitrary expression defaults, complex f-string `!r` and formatting mini-language are not fully certified.
- Full native C test suite, JIT, GC stress, cross-OS correctness, Python stdlib/grammar coverage require independent gates.
- **G0 NO-GO** for full CPython 3.15.2 compatibility. A 253/253 manifest is only a narrow regression certificate.

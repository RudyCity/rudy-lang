# Rudy Lang CPython 3.15.2 — M10 correctness remediation (2026-11-02)

## Scope

In-place source changes on `G:\project\rudy-lang` branch `master`, without new worktree, reset, or push.

1. **Dict/set iterator-size invariant:** native collection iterators capture initial container cardinality and raise catchable `RuntimeError` if it changes during `next()`. Existing-value replacement remains legal.
2. **Python class root identity and C3 MRO:** create a GC-rooted builtin `object` class. Strict Python declarations without explicit bases emit `OP_INHERIT 0`, thereby entering the existing C3 implementation with the root object. Explicit `class A(object)` uses the same root. Rudy .rdy no-base behavior is preserved.
3. **Strict zip:** native `zip(strict=True)` keyword recognition, length mismatch `ValueError` during iteration, and safe stack-unwind handling when an error arises inside `list(zip(...))`. `strict=False` keeps shortest-sequence behavior.

## Verification

- Windows native Release `rudy` build: PASS.
- CPython 3.15.2 main differential corpus: **239 PASS / 0 FAIL / 0 skipped / 0 bridged**.
- Python compatibility unit tests: **84/84 PASS**, including M10 collection mutation and strict zip/MRO parity.
- Existing Rudy Modern Expressions smoke: PASS.
- Expanded independent corpus: **10 PASS / 6 FAIL** of 16 probes (previous 7/16); the improved cases are dictionary mutation, diamond MRO root and strict zip mismatch. Evidence `docs/audits/python-compat-expanded-smoke-20261102.json`.
- Per-case primary evidence: `docs/audits/python-compat-m10-direct-check.json`.

## Still open — CPython conformance is G0 NO-GO

- Isolated Unicode surrogate representation, numeric allocation identity for unboxed integers, `generator.send`, keyword-only lambdas, f-string debug syntax, `ExceptionGroup/except*`.
- Dict mutation with balanced remove+insert can require an additional key-set/version invariant beyond cardinality; this batch certifies size changes, not all mutations.
- `zip(strict=True)` error messages and non-standard iterable error cases have not been exhaustively fuzzed; full `zip` keyword semantics should have further stress coverage.
- CPython coverage is much larger than 239 differential cases. Complete native regression (225+ suites), Windows/Linux/JIT/GC-stress testing and broader stdlib/grammar audits still required.
- Other LFM3/native AI work remains separately staged or dirty and is not part of this batch.

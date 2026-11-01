# M0 Audit — CPython 3.15.2 versus Rudy Native

**Date:** 2026-11-01 (Asia/Jakarta)
**Decision:** M0 PARTIAL / G0 NO-GO (Full conformance not yet certified; 40 active semantic gaps).

- **Oracle Binary:** CPython 3.15.2 at `C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe`
- **Oracle Binary SHA256:** `d4e19e9a33268fb0ce575a24ab2d4b85972524f1933df008a6befc14dce19fbd`
- **Oracle Pinned Archive SHA256:** `d012f3aa29cf07436dae8aea1fec0fd195c2612a0b059b1f915ae0afb9ad1f62`
- **Rudy Native Binary:** `G:\project\rudy-lang\build\Release\rudy.exe`
- **Rudy Native Binary SHA256:** `7769530b7f27a94507f2a09a064f8ffac1137984ff83e340010364f12f46005e`
- **Differential Cases Executed:** 127
  - **PASS:** 87
  - **FAIL:** 40
  - **UNSUPPORTED:** 0
  - **TIMEOUT:** 0
  - **SKIPPED:** 0

## Production & Inventory Scope

- **CPython PEG Grammar Productions:** 278 rules, 663 production alternatives (Source SHA256: `36722c947a268326f585c12c1be2b7be62cb8034ad0ccebc85807b41795a30e6`)
- **Grammar Rule Coverage:** 70/278 rules (25.18%) tested by differential manifest (208 unverified)
- **CPython Builtin API Signatures:** 149 builtins inventoried (53 inspectable callable signatures, 91 non-introspectable builtins/types with documented limitations)
- **CPython Standard Library Modules:** 296 modules mapped (`268` importable in isolated embed, `7854` public members, `3309` inspectable signatures, `925` non-introspectable)
- **Rudy Source Declarations:** 105 lexer tokens, 153 bytecode opcodes, 53 registered globals in `builtin_core.c`

Every inventory entry is UNVERIFIED until individually verified by differential test. Name presence in source is NOT semantic parity.

## Root Causes of Observed Gaps

1. **Arbitrary Precision Arithmetic (P0):** Rudy's `VAL_INT` is 64-bit signed integer (`int64_t`). Calculations exceeding $2^{63}-1$ overflow or clamp.
2. **Boolean / Number Subtyping (P0):** Python booleans are an exact subtype of integer (`True + 1 == 2`, `True == 1`, `hash(True) == hash(1)`). Rudy treats booleans as distinct types.
3. **Unicode Codepoint Indexing (P0):** Rudy strings index by byte offset instead of UTF-8 codepoints. Multi-byte characters (emoji, accented characters) return corrupted or partial bytes.
4. **Strict Dialect Boundaries (P0):** Rudy currently permits non-Python syntax (`??`, `|>`, `?.`, `??=`, `=>`) unconditionally. In strict Python mode, these must raise `SyntaxError`.
5. **Compiler Crash on Orphan `yield` (P0):** Top-level `yield` outside function causes compiler assertion failure / segfault (exit code 139) instead of clean `SyntaxError`.
6. **Invalid Parameter Ordering (P0):** Function definition with non-default parameter after default parameter (`def f(a=1, b): pass`) compiles without raising `SyntaxError`.
7. **Eager Iterator Materialization (P1):** Builtins `zip()` and `enumerate()` eagerly materialize into lists rather than returning lazy iterator instances.
8. **Missing Iterator Protocols (P1):** Builtin `iter()` and `next()` functions and `StopIteration` exception propagation are incomplete.
9. **Missing Python 3.15 Features (P1):** `frozendict` (PEP 814), `sentinel` (PEP 661), and `lazy import` (PEP 810) are not yet implemented.

## Evidence & Artifacts

- **Differential Runner:** `tools/python_compat/differential_runner.py`
- **Baseline JSON Evidence:** `docs/audits/python-compat-m0-baseline.json`
- **Grammar Rule Inventory:** `docs/python-compat/python-3152-grammar-rule-inventory.json`
- **Builtin & Stdlib Matrix:** `docs/python-compat/python-3152-compatibility-matrix.json`
- **Semantic Gap Ledger:** `docs/python-compat/semantic-gap-ledger.md`

## Next Batch Recommendation

Since G0 certification is NO-GO (40 discrepancies remaining), M1 must NOT be certified prematurely. The smallest next blocker batch is:
1. **Remediate compiler crash on orphan yield** (`grammar_negative_yield_outside_func`) to ensure compiler robustness.
2. **Implement strict dialect flag** (`--python`) to reject Rudy-specific operators in Python mode.
3. **Remediate invalid parameter order compilation** (`grammar_negative_invalid_parameters`).

No C source files were altered in M0. All dirty files in the workspace were preserved.

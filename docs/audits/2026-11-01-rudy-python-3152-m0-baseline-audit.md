# M0 Audit — CPython 3.15.2 versus Rudy Native

**Date:** 2026-11-01 (Asia/Jakarta)
**Decision:** M0 PARTIAL / G0 NO-GO (Full conformance not yet certified; 31 active semantic gaps remaining).

- **Oracle Binary:** CPython 3.15.2 at `C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe`
- **Oracle Binary SHA256:** `d4e19e9a33268fb0ce575a24ab2d4b85972524f1933df008a6befc14dce19fbd`
- **Oracle Pinned Archive SHA256:** `d012f3aa29cf07436dae8aea1fec0fd195c2612a0b059b1f915ae0afb9ad1f62`
- **Rudy Native Binary:** `G:\project\rudy-lang\build\Release\rudy.exe`
- **Rudy Native Binary SHA256:** `622d0b33211a8ceb5e761b323169eb51eb6f2ef52f50b74953f4a729f87afd5f`
- **Differential Cases Executed:** 131 (+4 differential call ordering fixtures)
  - **PASS:** 100 (improved from 87 baseline)
  - **FAIL:** 31 (reduced from 40 baseline)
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

## Remediated in Current Batch

1. **Strict Python Dialect Flag (`--python`) & `.py` File Autodetection:**
   - Implemented `--python` CLI flag and automatic file-context detection (`.py`).
   - Rejects Rudy-only syntax extensions (`??`, `??=`, `?.`, `|>`, `=>`) as compile-time `SyntaxError: Rudy operator '...' is disabled in strict Python mode.`
   - Default Rudy mode (`.rdy` files and direct CLI without `--python`) preserves 100% of Rudy language features unchanged.
   - Prevents stale global compiler state by clean scoped compiler initialization and explicit getters/setters.
2. **Call-Site Argument Ordering Diagnostics:**
   - Enforces compile-time argument order validation in `argumentList` (`compiler_core.c`).
   - `f(a=1, 2)` raises `SyntaxError: positional argument follows keyword argument` (exit code 65, `DIAG_CAT_SYNTAX`).
   - `f(**kw, 2)` raises `SyntaxError: positional argument follows keyword argument unpacking`.
   - Preserves valid Python 3.15 calls, including `f(1, *[2, 3])` and positional arguments following `*args`.
3. **Statement Boundary Loop & Control Diagnostics:**
   - Enforces compile-time `SyntaxError` classification in `compiler_stmt_control.c` and `diagnostic.c`:
     - `break` outside loop -> `SyntaxError: 'break' outside loop`
     - `continue` outside loop -> `SyntaxError: 'continue' not properly in loop`
     - `return` outside function -> `SyntaxError: 'return' outside function`

## Root Causes of Remaining Gaps (31 FAIL)

1. **Arbitrary Precision Arithmetic (P0):** Rudy's `VAL_INT` is 64-bit signed integer (`int64_t`). Calculations exceeding $2^{63}-1$ overflow or clamp.
2. **Boolean / Number Subtyping (P0):** Python booleans are an exact subtype of integer (`True + 1 == 2`, `True == 1`, `hash(True) == hash(1)`). Rudy treats booleans as distinct types.
3. **Unicode Codepoint Indexing (P0):** Rudy strings index by byte offset instead of UTF-8 codepoints. Multi-byte characters return partial bytes.
4. **Eager Iterator Materialization (P1):** Builtins `zip()` and `enumerate()` eagerly materialize into lists rather than returning lazy iterator instances.
5. **Missing Iterator Protocols (P1):** Builtin `iter()` and `next()` functions and `StopIteration` exception propagation are incomplete.
6. **Missing Python 3.15 Features (P1):** `frozendict` (PEP 814), `sentinel` (PEP 661), and `lazy import` (PEP 810) are not yet implemented.

## Evidence & Artifacts

- **Differential Runner:** `tools/python_compat/differential_runner.py`
- **Baseline JSON Evidence:** `docs/audits/python-compat-m0-baseline.json`
- **Grammar Rule Inventory:** `docs/python-compat/python-3152-grammar-rule-inventory.json`
- **Builtin & Stdlib Matrix:** `docs/python-compat/python-3152-compatibility-matrix.json`
- **Semantic Gap Ledger:** `docs/python-compat/semantic-gap-ledger.md`

## Next Batch Recommendation

Since G0 certification is NO-GO (31 discrepancies remaining), M1 and full Python conformance must NOT be claimed.
Next prioritized work:
1. **M2 Numeric/BigInt & Boolean Subtyping:** Address tagged integer heap path for BigInt arithmetic and Python boolean arithmetic equivalence (`True + 1 == 2`).
2. **M2 Unicode Codepoint Model:** UTF-8 codepoint indexing and slicing in string object methods.

# M0 Audit — CPython 3.15.2 versus Rudy Native

**Date:** 2026-11-01 (Asia/Jakarta)
**Decision:** M2-A NUMERIC FOUNDATION COMPLETED / G0 NO-GO (Full conformance not yet certified; 26 active semantic gaps remaining).

- **Oracle Binary:** CPython 3.15.2 at `C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe`
- **Oracle Binary SHA256:** `d4e19e9a33268fb0ce575a24ab2d4b85972524f1933df008a6befc14dce19fbd`
- **Oracle Pinned Archive SHA256:** `d012f3aa29cf07436dae8aea1fec0fd195c2612a0b059b1f915ae0afb9ad1f62`
- **Rudy Native Binary:** `G:\project\rudy-lang\build\Release\rudy.exe`
- **Differential Cases Executed:** 139 (131 baseline + 8 new M2-A fixtures)
  - **PASS:** 113 (improved from 100)
  - **FAIL:** 26 (reduced from 31)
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

## Remediated in Current Batch (M2-A Native Numeric Semantics)

1. **Python Boolean Numeric Subtyping:**
   - Implemented exact Python bool-as-integer semantics: `True + 1 == 2`, `1 + True == 2`, `True - True == 0`, `False - 1 == -1`, `True * 5 == 5`, `True // 2 == 0`, `True % 2 == 1`, `True << 2 == 4`, `True & 1 == 1`, `~True == -2`, `-True == -1`, `+True == 1`.
   - Cross-type equality in `valuesEqual` (`src/core/value.c`): `True == 1`, `False == 0`, `True == 1.0`, `False == 0.0`, `True != 0.0`. Preserved global `IS_NUMBER` / `AS_NUMBER` macros unchanged to prevent union punning / AI ABI corruption.
   - Builtin introspection: `isinstance(True, int) == True`, `issubclass(bool, int) == True`, `issubclass(bool, (int, str)) == True` in `src/stdlib/builtin_reflect.c`.
2. **Hash Invariant & Dict Key Coalescing:**
   - Enforced $a == b \implies \text{hash}(a) == \text{hash}(b)$ across `bool`, `int`, and whole-number `float` (`hash(True) == hash(1) == hash(1.0)` and `hash(False) == hash(0) == hash(0.0)`) in `include/rudy/core/object.h` (`hashValue`) and `src/stdlib/builtin_reflect.c` (`builtinHash`).
   - Dict key matching in `src/core/object_core.c` (`dictKeyMatches`) enables cross-type slot deduplication: `{True: 'T', 1: 'I', 1.0: 'F'}` yields `len == 1` with subsequent lookups resolving correctly.
3. **Builtin `divmod` Canonical Tuple Contract:**
   - Resolved duplicate collision where `builtin_reflect.c` overwrote `builtin_core.c` with a list-returning stub.
   - Core `builtinDivmod` in `src/stdlib/builtin_core.c` now returns canonical tuple `(q, r)` with int64 floor division, modulo with sign matching divisor, boolean operand support, `INT64_MIN / -1` overflow guard, and `ZeroDivisionError` on zero divisor.
4. **Small Int Constant Folding & Overflow UB Guards:**
   - Handled negative exponent power in constant folding and runtime VM (`compiler_expr.c` and `vm_ops_arith.c`), folding `2 ** -2` to `0.25`.
   - Folded unary operators on booleans (`+True == 1`, `-True == -1`, `~True == -2`).
   - Guarded integer power casting for exponents $\ge 63$ to eliminate MSVC undefined behavior while deferring arbitrary precision BigInt to M2-B.

## Root Causes of Remaining Gaps (26 FAIL)

1. **Arbitrary Precision Arithmetic (P0, Deferred M2-B):** Rudy's `VAL_INT` is 64-bit signed integer (`int64_t`). Exponents and large literals (`bigint_power_100`, `bigint_decimal_literal`) require heap-allocated `ObjBigInt`.
2. **Unicode Codepoint Indexing (P0, Milestone M3):** Rudy strings index by byte offset instead of UTF-8 codepoints (`string_unicode_index`, `unicode_string_len`, `unicode_multi_byte_slice`, `unicode_identifier_variable`, `unicode_escape_sequence`, `unicode_casefold`).
3. **Eager Iterator Materialization & Protocols (P1, Milestone M5):** `enumerate()` and `zip()` return lists instead of lazy iterators; `iter()`, `next()`, `map()`, and `StopIteration` protocol require full implementation.
4. **Parser / Grammar Extensions (P1, Milestone M4):** Set comprehensions (`{x for x in ...}`), lambda multi-arg defaults, and type alias statements (`type X = ...`).
5. **Scopes, Builtins & Collections (P1/P2, Milestone M6/M7):** `builtin_id_identity`, `collections_set_ops`, `scope_negative_unbound_local`, and `exception_negative_attribute_error`.
6. **Data Model & MRO (P1, Milestone M8):** `__str__` vs `__repr__` differentiation and C3 MRO linearization.
7. **Python 3.15 Extensions (P1, Milestone M9):** `frozendict` (PEP 814), `sentinel` (PEP 661), and `lazy import` (PEP 810).

## Evidence & Artifacts

- **Differential Runner:** `tools/python_compat/differential_runner.py`
- **Baseline JSON Evidence:** `docs/audits/python-compat-m0-baseline.json`
- **Grammar Rule Inventory:** `docs/python-compat/python-3152-grammar-rule-inventory.json`
- **Builtin & Stdlib Matrix:** `docs/python-compat/python-3152-compatibility-matrix.json`
- **Semantic Gap Ledger:** `docs/python-compat/semantic-gap-ledger.md`
- **Targeted M2-A Regression Suite:** `tests/python_compat/test_m2a_regression.py` (18/18 PASS)

## Next Batch Recommendation

Since G0 certification is NO-GO (26 discrepancies remaining), full Python conformance must NOT be claimed.
Next prioritized work:
1. **M2-B Arbitrary Precision BigInt (`ObjBigInt`):** Introduce heap-allocated multiprecision integer container for values exceeding $[-2^{63}, 2^{63}-1]$, integrating Karatsuba multiplication, division, string conversion, and transparent promotion from `VAL_INT`.
2. **M3 Unicode Codepoint Model:** Implement UTF-8 codepoint indexing and slicing in string object methods.

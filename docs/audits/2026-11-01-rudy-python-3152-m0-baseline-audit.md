# M0 Audit — CPython 3.15.2 versus Rudy Native

**Date:** 2026-11-01 (Asia/Jakarta)
**Decision:** M9 SENTINEL AND FROZENDICT BASIC SEMANTICS COMPLETED / G0 NO-GO (2 active fixture gaps remain).

- **Oracle Binary:** CPython 3.15.2 at `C:\Users\USER\AppData\Local\Temp\rudy-cpython3152-oracle\embedded\python.exe`
- **Oracle Binary SHA256:** `d4e19e9a33268fb0ce575a24ab2d4b85972524f1933df008a6befc14dce19fbd`
- **Oracle Pinned Archive SHA256:** `d012f3aa29cf07436dae8aea1fec0fd195c2612a0b059b1f915ae0afb9ad1f62`
- **Rudy Native Binary:** `G:\project\rudy-lang\build\Release\rudy.exe`
- **Differential Cases Executed:** 229 (223 previous + 6 M9 sentinel/frozendict fixtures)
  - **PASS:** 227 (improved from 219)
  - **FAIL:** 2 (reduced from 4)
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

## Remediated in Prior Batches (M1 and M2-A Native Numeric Semantics)

1. **Python Boolean Numeric Subtyping:**
   - Implemented exact Python bool-as-integer semantics: `True + 1 == 2`, `1 + True == 2`, `True - True == 0`, `False - 1 == -1`, `True * 5 == 5`, `True // 2 == 0`, `True % 2 == 1`, `True << 2 == 4`, `True & 1 == 1`, `~True == -2`, `-True == -1`, `+True == 1`.
   - Cross-type equality in `valuesEqual` (`src/core/value.c`): `True == 1`, `False == 0`, `True == 1.0`, `False == 0.0`, `True != 0.0`. Preserved global `IS_NUMBER` / `AS_NUMBER` macros unchanged to prevent union punning / AI ABI corruption.
   - Builtin introspection: `isinstance(True, int) == True`, `issubclass(bool, int) == True`, `issubclass(bool, (int, str)) == True` in `src/stdlib/builtin_reflect.c`.
2. **Hash Invariant & Dict Key Coalescing:**
   - Enforced $a == b \implies \text{hash}(a) == \text{hash}(b)$ across `bool`, `int`, and whole-number `float` (`hash(True) == hash(1) == hash(1.0)` and `hash(False) == hash(0) == hash(0.0)`) in `include/rudy/core/object.h` (`hashValue`) and `src/stdlib/builtin_reflect.c` (`builtinHash`).
   - Dict key matching in `src/core/object_core.c` (`dictKeyMatches`) enables cross-type slot deduplication: `{True: 'T', 1: 'I', 1.0: 'F'}` yields `len == 1` with subsequent lookups resolving correctly.
3. **Builtin `divmod` Canonical Tuple Contract:**
   - Resolved duplicate collision where `builtin_reflect.c` overwrote `builtin_core.c` with a list-returning stub.
   - Core `builtinDivmod` in `src/stdlib/builtin_core.c` returns canonical tuple `(q, r)` with floor division, modulo with sign matching divisor, boolean operand support, `INT64_MIN / -1` overflow guard, and `ZeroDivisionError` on zero divisor.
4. **Small Int Constant Folding & Overflow UB Guards:**
   - Handled negative exponent power in constant folding and runtime VM (`compiler_expr.c` and `vm_ops_arith.c`), folding `2 ** -2` to `0.25`.
   - Folded unary operators on booleans (`+True == 1`, `-True == -1`, `~True == -2`).

## Remediated in Current Batch (M2-B Arbitrary Precision BigInt)

1. **`ObjBigInt` Multiprecision Architecture (`include/rudy/core/bigint.h`, `src/core/bigint.c`):**
   - Implemented 30-bit limb representation (`MP_DIGIT_BITS = 30`) with an inline buffer (`MP_INLINE_CAP = 4`, up to 120 bits inline) avoiding heap allocation for modest integers, expanding to dynamically allocated digits for larger magnitudes.
   - Fixed GC heap validation ceiling checks in `src/core/memory.c` (`validateObjects` and `freeObjects`) ensuring `OBJ_BIGINT` (type 43) is safely freed without heap-corruption aborts.
2. **Dynamic 64-bit Overflow Promotion & Unboxing:**
   - Integrated overflow detection in `vm.c` and `vm_ops_arith.c` (`OP_ADD`, `OP_SUBTRACT`, `OP_MULTIPLY`, `OP_SHIFT_LEFT`, `OP_POWER`, `OP_FLOOR_DIVIDE`, `OP_MODULO`).
   - Results fitting within `[INT64_MIN, INT64_MAX]` automatically demote to small integer unboxed `VAL_INT`, while values overflowing 64 bits seamlessly promote to `OBJ_BIGINT`.
   - Repaired `bigIntToInt64()` 3-limb overflow bug ensuring $10^{20}$ and large shifts preserve multiprecision representation rather than truncating to 64 bits.
3. **Multi-Limb Arithmetic, Division & Modulo:**
   - Implemented schoolbook limb addition, subtraction, Karatsuba-compatible multiplication, and Knuth-style multi-limb division and modulo (`divModMagnitudes`).
   - Exact Python sign conventions: quotients floor towards $-\infty$ and remainders match the divisor's sign across all sign quadrants.
   - Exponentiation by squaring (`bigIntPower`) capable of computing `2**100`, `10**40`, and large powers without floating-point precision loss.
4. **Arbitrary Precision Two's Complement Bitwise Logic:**
   - Implemented bitwise `&`, `|`, `^`, and `~` with two's complement sign-extension for negative BigInts using De Morgan's identities, with full GC value stack protection on intermediate allocations.
5. **Literal Parsing & String Formatting:**
   - Extended compiler number parsing (`compiler_expr.c`) so decimal literals $> 18$ digits and prefixed (`0x`, `0o`, `0b`) integers exceeding `INT64_MAX` parse directly into `ObjBigInt`.
   - Base-10 string formatting in `bigIntToString()` and `object_print.c` emitting canonical string representations for display and introspection.

## Historical M2-B gaps (24 FAIL prior to M3-A)

1. **Unicode Codepoint Indexing (P0, Milestone M3):** Rudy strings index by byte offset instead of UTF-8 codepoints (`string_unicode_index`, `unicode_string_len`, `unicode_multi_byte_slice`, `unicode_identifier_variable`, `unicode_escape_sequence`, `unicode_casefold`).
2. **Eager Iterator Materialization & Protocols (P1, Milestone M5):** `enumerate()` and `zip()` return lists instead of lazy iterators; `iter()`, `next()`, `map()`, and `StopIteration` protocol require full implementation.
3. **Parser / Grammar Extensions (P1, Milestone M4):** Set comprehensions (`{x for x in ...}`), lambda multi-arg defaults, and type alias statements (`type X = ...`).
4. **Scopes, Builtins & Collections (P1/P2, Milestone M6/M7):** `builtin_id_identity`, `collections_set_ops`, `scope_negative_unbound_local`, and `exception_negative_attribute_error`.
5. **Data Model & MRO (P1, Milestone M8):** `__str__` vs `__repr__` differentiation and C3 MRO linearization.
6. **Python 3.15 Extensions (P1, Milestone M9):** `frozendict` (PEP 814), `sentinel` (PEP 661), and `lazy import` (PEP 810).

## Evidence & Artifacts

- **Differential Runner:** `tools/python_compat/differential_runner.py`
- **Baseline JSON Evidence:** `docs/audits/python-compat-m0-baseline.json`
- **Grammar Rule Inventory:** `docs/python-compat/python-3152-grammar-rule-inventory.json`
- **Builtin & Stdlib Matrix:** `docs/python-compat/python-3152-compatibility-matrix.json`
- **Semantic Gap Ledger:** `docs/python-compat/semantic-gap-ledger.md`
- **Targeted M2-A Regression Suite:** `tests/python_compat/test_m2a_regression.py` (18/18 PASS)
- **Targeted M2-B Regression Suite:** `tests/python_compat/test_m2b_regression.py` (13/13 PASS)

## Next Batch Recommendation

Since G0 certification is NO-GO (2 discrepancies remaining), full Python conformance must NOT be claimed.
Next prioritized work:
1. **M3 Unicode Codepoint Model:** Implement UTF-8 codepoint indexing and slicing in string object methods, unicode identifiers in the lexer, and unicode escape sequences.

## M3-A Direct Implementation Checkpoint — 2026-11-02

- Native Windows Release build: exit 0.
- Dedicated native vs CPython Unicode tests: 13 new tests; 66/66 total unittest PASS.
- Native differential vs pinned CPython 3.15.2: 132 PASS / 21 FAIL of 153, 0 skipped/timeouts (runner exit 1 due to remaining gaps).
- M3-A UTF-8 codepoint index/slice/len: 3 former P0 cases fixed; all 9 added Unicode cases PASS.
- Windows Unicode -c input fixed by UTF-16 argv conversion to UTF-8.
- Modern Expressions regression PASS; git diff --check exit 0. Full 225 native suite regression not rerun.
- M3-B work remains: Unicode identifiers with XID+NFKC, Unicode escapes and full casefold; malformed UTF-8 validation and non-ASCII Windows file paths are not certified.
- Per-case evidence: docs/audits/python-compat-m3a-direct-check.json.
- G0 NO-GO remains.

## M3-B direct implementation checkpoint — 2026-11-02

- Native Windows Release build exit 0. Python compatibility unittest **72/72 PASS**. Modern Expressions PASS; diff check PASS.
- CPython 3.15.2 pinned differential: **158 PASS / 18 FAIL** of 176, zero skipped/timeout/unsupported. Differential runner exit 1 because of 18 open mismatches.
- Resolved former P0 Unicode identifier, former P2 Unicode escape and casefold; 23 new fixtures verified.
- Added exact UTF-8 literal buffer allocation accounting fix for decoded escapes and concatenation.
- Unicode 17.0 full casefold and XID tables generated from pinned CPython oracle; NFKC via existing MIT-licensed QuickJS.
- Isolated surrogates, non-ASCII Windows filesystem paths, malformed UTF-8 source diagnostics, f-string escapes and obscure Unicode NFKC version drift remain unverified.
- Full native 225-suite regression not rerun. Full Python conformance G0 NO-GO.
- Evidence: docs/audits/python-compat-m3b-direct-check.json.

## M4-A Indentation Error Diagnostic Checkpoint — 2026-11-02

- Added native diagnostic category IndentationError (E0002), recognizing missing body indent and unexpected indent/unindent/dedent.
- Old grammar_negative_invalid_indent now PASS plus 3 new negative fixture cases.
- Windows Release rudy build exit 0; Python compatibility unittest 73/73 PASS; 179-case CPython 3.15.2 differential **162 PASS / 17 FAIL**, zero timeouts, skipped or unsupported.
- Differential process exit 1 reflects 17 remaining mismatches, not build failure. Full 225-suite native regression was not run.
- Remaining known P0 unbound-local scope; P1 15 grammar/iteration/object model; P2 1 AttributeError propagation. Full CPython compatibility G0 NO-GO.
- Evidence: docs/audits/python-compat-m4a-direct-check.json.

## M7-A Scope/Attribute Exception Implementation — 2026-11-02

- Native Windows Release build exit 0; unittest 75/75 PASS; native CPython3.15.2 differential **172 PASS / 15 FAIL** of 187, zero skipped or timeout, Modern Expressions PASS.
- Historical P0 scope_negative_unbound_local PASS, historical P2 exception_negative_attribute_error PASS. Eight additional regression fixtures PASS.
- Implemented VAL_UNBOUND/OP_UNBOUND for Python locals and catchable UnboundLocalError on premature reads; NameError for unassigned closure captures. AttributeError missing primitive attribute detection, with synthetic type().__name__ fallback kept.
- JIT/serialization paths, full 225 registered native suite, complex closures, cross-platform parity and wide grammar/stdlib coverage remain unverified.
- 0 known P0 or P2 FAIL in this limited fixture suite; 15 P1 FAIL remain. G0 NO-GO.
- Evidence: docs/audits/python-compat-m7a-direct-check.json.

## M6/M8 Native Repr Dispatch and Set-to-List Iteration — 2026-11-02

- Windows Release native build exit 0; CPython 3.15.2 native differential 191 total, **179 PASS / 12 FAIL**, no skips or timeouts; Python compatibility unittest **76/76 PASS**, Modern Expressions PASS.
- Fixed repr(instance) dispatch to honor __repr__ ahead of __str__, including TypeError when __repr__ does not return a string.
- Implemented list(set) conversion in core builtins; set union/intersection operators were already correct, their list output path was the actual mismatch. Existing set-comprehension fixture now PASS.
- Three old P1 fixture failures resolved, four new edge fixtures all PASS. No P0 or P2 FAIL within this limited test corpus.
- Native full-suite, JIT and cross-OS parity not certified; 12 P1 fixture mismatches remain, plus extensive unverified grammar/stdlib support. G0 NO-GO.
- Evidence docs/audits/python-compat-m6m8-direct-check.json.

## M6-B Identity Operator Implementation — 2026-11-02

- Native OP_IS/OP_IS_NOT distinct from OP_EQUAL/OP_NOT_EQUAL, preventing list/dict structural equality from incorrectly implying identity.
- Old builtin_id_identity PASS; added 4 strict Python identity fixtures PASS.
- Windows Release native build exit 0, CPython 3.15.2 differential **184 PASS / 11 FAIL** of 195, 0 skips/timeouts; Python compatibility unittest 77/77 PASS, Modern Expressions PASS.
- Unboxed numeric PyObject allocation identity not reproduced: integer identity value-equivalent approximation, floating values not guaranteed. Full JIT, serialized bytecode ABI and 225-suite regression not certified.
- 11 remaining P1 fixture mismatches; full Python 3.15.2 G0 remains NO-GO.
- Evidence docs/audits/python-compat-m6b-direct-check.json.

## M5-A Native Iterator Runtime — 2026-11-02

- GC-traced native ObjIterator with supported collection/enumerate/zip modes, retained source references and cursor; direct iter/next/list consuming iterators now lazy.
- New native iterator types expose enumerate/zip names in type() reflection; Python StopIteration/default and unicode string iteration verified.
- Legacy compiler for-loops still materialize finite iterator input through OP_ITER for backward compatibility; **not streaming for loops**. Infinite streams and large iterables therefore remain a correctness/performance gap.
- Windows Release build exit 0; pinned CPython 3.15.2 differential 211 cases **204 PASS / 7 FAIL**, 0 skipped/timeout/unsupported; unittest **78/78 PASS**, Modern Expressions PASS.
- 16 new edge differential fixtures and 4 historic iterator cases PASS. 7 remaining P1 mismatches plus unverified grammar/stdlib/JIT/GC stress. Full CPython compatibility G0 NO-GO.
- Evidence docs/audits/python-compat-m5a-direct-check.json.

## M4/M5 Native Lambda and Lazy Map/Filter Checkpoint — 2026-11-02

- Fixed lambda literal default parameters and keyword ordering diagnostics; native lazy map/filter implemented as GC-marked ObjIterator callbacks.
- Windows Release build exit 0; pinned CPython 3.15.2 differential **215 PASS / 5 FAIL of 220**, zero unsupported/timeouts/skips; unittest **79/79 PASS**, Modern Expressions PASS.
- 2 old FAIL now PASS and 9 new fixtures pass. G0 remains NO-GO for full Python 3.15.2.
- Known limitations: lambda defaults restricted to existing literal parser; map currently accepts one iterable; GC stress and full native 225 suite not verified.
- Evidence docs/audits/python-compat-m4m5-direct-check.json.

## M8 Native MRO and Tuple Slice Checkpoint — 2026-11-02

- __mro__ reflects class MRO as immutable tuple; tuple slicing implemented with signed stride and bounds normalization.
- Windows Release native build PASS; CPython3.15.2 differential 219/223 PASS (4 FAIL), unittests 80/80 PASS; no skips or timeouts.
- Remaining 4 P1 failures are CPython 3.15 feature deltas; broad conformance remains G0 NO-GO. Complete native regression/GC/JIT stress not certified.
- Evidence docs/audits/python-compat-m8-mro-direct-check.json.

## M9 Named Sentinel and Frozen Mapping Checkpoint — 2026-11-02

- Native sentinel object creation, unique identity, GC-marked name; frozendict type/mapping constructor, frozen update guards and repr/str.
- Fixed optimized OP_SET_INDEX/OP_SET_INDEX_POP exception-stack-unwind crash when frozendict assignment raises TypeError; verified caught exception.
- Windows Release build PASS, CPython3.15.2 differential 227 PASS / 2 FAIL of 229, 0 skipped, 0 timeout, 81 Python compatibility unittests PASS.
- Remaining type alias and lazy import feature cases; additional hashability, pickling, GC stress and full 225-suite regression are pending. Overall G0 NO-GO.
- Evidence docs/audits/python-compat-m9-object-direct-check.json.

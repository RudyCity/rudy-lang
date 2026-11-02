# Rudy Native versus CPython 3.15.2 — M0/M9 Committed Type Alias and Lazy Import Discrepancy Ledger

**Status: OPEN / M9 TYPE ALIAS AND LAZY IMPORT IMPLEMENTATION COMMITTED; full compatibility NOT certified (G0 NO-GO).**
**Test Execution:** 239 cases executed across official CPython 3.15.2 and Rudy native (`build/Release/rudy.exe`).
- **PASS:** 239
- **FAIL:** 0
- **UNSUPPORTED:** 0
- **TIMEOUT:** 0
- **SKIPPED:** 0

**Deficit Triage:** 0 failing cases in the **239-case main manifest**. Independent expanded coverage exposes **9 additional nonconformances** across 16 new probes. Complete CPython conformance is not certified.

## Remediated Discrepancies (Milestones M1, M2-A, M2-B, and M3-A)

| Case ID | Category | Status | Remediated Mechanism |
|---|---|---|---|
| `python_bool_int` | numbers | PASS | Boolean Python integer subtyping in arithmetic opcodes and AST folding (`True + 1 == 2`) |
| `numeric_bool_subtraction` | numbers | PASS | Integer evaluation for boolean operands in subtraction (`True - True == 0`, `False - 1 == -1`) |
| `bool_dict_key_equivalence` | objects | PASS | Dict key hashing equivalence (`hash(True) == hash(1) == hash(1.0)`) and slot coalescing |
| `builtin_isinstance_subclass` | builtins | PASS | Native type reflection in `issubclass(bool, int)` and tuple-of-classes resolution |
| `builtin_divmod` | builtins | PASS | Canonical tuple return `(q, r)`, sign-matching floor/mod, removed duplicate reflect collision |
| `numeric_bool_arithmetic_combinations` | numbers | PASS | Full matrix of arithmetic, bitwise shifts, and bitwise logic on bool operands |
| `numeric_bool_float_equality` | numbers | PASS | Cross-type numeric equality (`True == 1.0`, `False == 0.0`) in `valuesEqual` |
| `numeric_hash_invariants` | numbers | PASS | Float whole-number normalized hashing invariant matching int and bool hashes |
| `dict_key_coalesce_full` | objects | PASS | In-place key coalescing for `{True: 'a', 1: 'b', 1.0: 'c'}` yielding `len == 1` |
| `divmod_extended_cases` | builtins | PASS | Negative integer floor division and modulo matching CPython 3.15.2 sign invariants |
| `numeric_divmod_zero_division` | numbers | PASS | Explicit `ZeroDivisionError` on zero divisor in native `builtinDivmod` |
| `issubclass_bool_int_tuple` | builtins | PASS | Recursive tuple-of-classes checking for `issubclass(bool, (int, str))` |
| `negative_floor_modulo_extended` | numbers | PASS | Floor division and modulo with asymmetric signs (`-13 // 4 == -4`, `13 // -4 == -4`) |
| `rudy_specific_nullish` | strict_dialect | PASS | Rejected as `SyntaxError` in `--python` / `.py` mode; Rudy `.rdy` behavior unchanged |
| `rudy_specific_pipeline` | strict_dialect | PASS | Rejected as `SyntaxError` in `--python` / `.py` mode; Rudy `.rdy` behavior unchanged |
| `rudy_specific_nullish_assign` | strict_dialect | PASS | Rejected as `SyntaxError` in `--python` / `.py` mode; Rudy `.rdy` behavior unchanged |
| `rudy_specific_optional_chaining` | strict_dialect | PASS | Rejected as `SyntaxError` in `--python` / `.py` mode; Rudy `.rdy` behavior unchanged |
| `rudy_specific_arrow_func` | strict_dialect | PASS | Rejected as `SyntaxError` in `--python` / `.py` mode; Rudy `.rdy` behavior unchanged |
| `grammar_negative_invalid_arguments` | grammar | PASS | Compile-time `SyntaxError: positional argument follows keyword argument` |
| `grammar_negative_break_outside_loop` | grammar | PASS | Compile-time `SyntaxError: 'break' outside loop` |
| `grammar_negative_continue_outside_loop` | grammar | PASS | Compile-time `SyntaxError: 'continue' not properly in loop` |
| `grammar_negative_return_outside_func` | grammar | PASS | Compile-time `SyntaxError: 'return' outside function` |
| `bigint_power_100` | numbers | PASS | Milestone M2-B arbitrary-precision BigInt promotion on int64 overflow; exponentiation by squaring |
| `bigint_decimal_literal` | numbers | PASS | Milestone M2-B arbitrary-precision BigInt literal parsing for decimal, hex, oct, and bin |
| `bigint_arithmetic_cross_limb` | numbers | PASS | Milestone M2-B multi-limb cross-carry addition, subtraction, and multiplication across 30-bit limbs |
| `bigint_multi_limb_divmod` | numbers | PASS | Milestone M2-B Knuth-style multi-limb floor division and modulo across all sign quadrants |
| `bigint_bitwise_twos_complement` | numbers | PASS | Milestone M2-B arbitrary-precision two's complement bitwise AND, OR, XOR with infinite sign extension |
| `bigint_negative_zero_div` | numbers | PASS | Milestone M2-B division and modulo by zero guard emitting ZeroDivisionError for BigInt operands |
| `bigint_negative_shift` | numbers | PASS | Milestone M2-B negative shift count validation emitting ValueError for BigInt operands |


## M3-B remediated Unicode cases

- Former failing Unicode identifier variable case: PASS via generated XID tables and NFKC normalization.
- Former Unicode escape sequence case: PASS via fixed-width UTF-8 scalar escape encoding.
- Former Unicode casefold case: PASS via Unicode 17.0 full casefold mapping.
- 23 new M3-B Unicode/NFKC fixtures added and verified; still 18 unrelated discrepancies.

## P0 Discrepancies — Core Language Blockers (0 Remaining in Fixture Suite)

P0 discrepancies directly violate fundamental Python language invariants (arbitrary precision range, unicode indexing, and compiler stability).

| Case ID | Category | CPython 3.15.2 | Rudy Native | Target Milestone | Description / Cause |
|---|---|---|---|---|---|

## P1 Discrepancies — Major Standard Semantics (2 Remaining)

P1 discrepancies involve missing builtin types, lazy iterator protocols, object model dunders, set operators, and Python 3.15 additions.

| Case ID | Category | CPython 3.15.2 | Rudy Native | Target Milestone | Description / Cause |
|---|---|---|---|---|---|
| `grammar_type_alias_stmt` | grammar | `MyInt` | `RuntimeError (70)` | M4 (PEP 695 Type Alias) | `type X = ...` statement parsing |
| `python_315_lazy_import_syntax` | python_315 | `4.0` | `NameError (70)` | M9 (PEP 810 lazy import) | `import defer` syntax |

## P2 Discrepancies — Diagnostic & Edge Semantics (0 Remaining in Fixture Suite)

P2 discrepancies include exception subclassing and diagnostic category nuances.

| Case ID | Category | CPython 3.15.2 | Rudy Native | Target Milestone | Description / Cause |
|---|---|---|---|---|---|

## Remediation Roadmaps by Milestone

- **M2-B (Arbitrary Precision BigInt - COMPLETED):** Introduced heap-allocated `ObjBigInt` (`OBJ_BIGINT`) dynamic promotion on int64 overflow; 30-bit limbs, Knuth-style multi-limb division/modulo, Karatsuba-compatible multiplication, binary exponentiation, two's complement bitwise logic, and decimal/prefixed literal parsing. Certified 7/7 differential fixtures PASS.
- **M3 (Unicode & String Semantics):** UTF-8 codepoint indexing, slicing, length, unicode identifiers, escape sequences, and casefolding.
- **M4 (Grammar & Syntax Expansion):** Set comprehensions, lambda multi-arguments, PEP 695 type alias statements, and IndentationError classification.
- **M5 (Lazy Iteration & Protocols):** True lazy `zip` and `enumerate` iterators; `iter()` and `next()` builtins; `StopIteration` protocol.
- **M6 (Collections & Builtins):** Set bitwise operations, `id()` object identity preservation.
- **M7 (Scopes & Exceptions):** UnboundLocalError detection and AttributeError wrapping.
- **M8 (Data Model & C3 MRO):** Complete `__str__` vs `__repr__` and C3 MRO linearization.
- **M9 (Python 3.15 Delta):** `frozendict` (PEP 814), `sentinel` (PEP 661), `lazy import` (PEP 810).

A PASS in this fixture suite is NOT a general compatibility certificate. G0 decision remains strictly NO-GO.

## M3-A Unicode codepoint and Windows CLI checkpoint (2026-11-02)

- 153 strict-mode CPython 3.15.2 native differential cases: 132 PASS / 21 FAIL / 0 SKIPPED / 0 TIMEOUT.
- Three prior P0 gaps now PASS: string_unicode_index, unicode_string_len, unicode_multi_byte_slice.
- Nine new Unicode cases PASS: unicode_len_mixed, unicode_len_combining, unicode_index_multi, unicode_index_negative, unicode_slice_forward, unicode_slice_reverse, unicode_slice_negative_step, unicode_slice_clamped, unicode_slice_empty.
- Windows wmain UTF-16 to UTF-8 argv conversion corrects Unicode source passed to -c; file-based UTF-8 input also verified.
- Release build PASS, 66/66 Python compatibility unittests PASS, Modern Expressions PASS, git diff --check PASS.
- Remaining P0: unicode_identifier_variable and scope_negative_unbound_local. P1 15, P2 4 still remain.
- Unicode XID/NFKC identifiers, escape decoding, casefold, malformed source encoding, and Windows non-ASCII filesystem paths remain unverified.
- Evidence: docs/audits/python-compat-m3a-direct-check.json. Full language conformance remains G0 NO-GO.

## M3-B implementation checkpoint — 2026-11-02

- 176 CPython 3.15.2 strict native differential cases: **158 PASS / 18 FAIL / 0 UNSUPPORTED / 0 TIMEOUT / 0 SKIPPED**.
- Known gap triage: **1 P0** unbound local, **15 P1**, **2 P2** (IndentationError class and AttributeError handling).
- Unicode XID and full casefold generated from pinned CPython 3.15.2 Unicode 17.0; NFKC from existing MIT-licensed QuickJS Unicode library.
- Unicode string literals and raw/adjacent escape handling verified. Isolated UTF-16 surrogates remain outside native UTF-8 scalar representation.
- Windows Release build exit 0, Python compatibility unittest 72/72 PASS, Modern Expressions PASS, diff check PASS.
- Not certified: malformed UTF-8 file error handling, obscure QuickJS Unicode NFKC version differences, f-string escape behavior, Windows non-ASCII file paths, or full 225-suite native regression.
- Per-case evidence: docs/audits/python-compat-m3b-direct-check.json. Full CPython compatibility still G0 NO-GO.

## M4-A IndentationError diagnostics checkpoint — 2026-11-02

- Fixed previously failing grammar_negative_invalid_indent P2 case; 3 additional indent-negative differential fixtures pass for if, class and unexpected extra indentation.
- Added DIAG_CAT_INDENTATION to native diagnostic classifier, with dedicated E0002 and Python IndentationError display. Compiler still reports the original source context.
- 179 CPython 3.15.2 strict native differential cases: **162 PASS / 17 FAIL** / 0 skipped, unsupported, or timeout.
- Windows Release build PASS, Python compatibility unittest **73/73 PASS**, diff check PASS.
- Remaining 17 gaps: 1 P0 scope-before-assignment (UnboundLocalError), 15 P1 data model/iterator/parser, 1 P2 AttributeError propagation.
- Evidence: docs/audits/python-compat-m4a-direct-check.json. G0 remains NO-GO; wider grammar and stdlib certification still required.

## M7-A Scope and Attribute Exception Checkpoint — 2026-11-02

- Pinned CPython 3.15.2 differential: **172 PASS / 15 FAIL** of 187, zero skipped, unsupported or timeout; 8 new scope/attribute cases PASS, two old failures fixed.
- Native Python strict-mode predeclared locals now use VAL_UNBOUND via OP_UNBOUND instead of None. Reads raise catchable UnboundLocalError; upvalue free-variable reads raise NameError. Assigned None, explicit global declarations and closures tested.
- Native AttributeError catchable for integer, string, list and class instance missing attributes, with existing synthetic type().__name__ behavior preserved. Existing raise-from fixture remains PASS.
- Windows Release build PASS, Python compatibility unittests 75/75 PASS, Modern Expressions PASS, git diff check PASS.
- Full native registered regression not completed owing to concurrently busy rudy_test.exe. JIT and serializer correctness for the new opcode, closure unbound edge cases, GC stress and broad CPython grammar/stdlib parity require independent validation.
- 0 P0/P2 failures ONLY within the limited 187-case differential suite; 15 P1 gaps remain. Overall G0 NO-GO.
- Per-case evidence: docs/audits/python-compat-m7a-direct-check.json.

## M6/M8 Native Set Iteration and Repr Checkpoint — 2026-11-02

- Fixed builtin list(set) collection conversion by iterating occupied set entries. Existing set union and intersection VM operators were already correct, but list(set) silently yielded empty, which also caused the old set-comprehension fixture to fail.
- Native repr(instance) now calls the instance __repr__ method ahead of __str__; validates a string return, throws TypeError for invalid return type, preserves existing string repr quoting.
- Historic P1 cases now PASS: collections_set_ops, grammar_set_comprehension, datamodel_dunder_str_repr.
- 4 new strict CPython parity fixtures added, all PASS, including repr-only, invalid repr return, empty set and set->list conversion.
- Pinned CPython3.15.2 differential **179 PASS / 12 FAIL of 191**, 0 skipped, timeout or unsupported. Python compatibility unittest **76/76 PASS**, Windows Release build PASS, Rudy Modern Expressions PASS.
- 12 P1 cases remain: 2 grammar, 5 iteration, 1 identity, 1 class MRO and 3 Python 3.15 feature cases. No P0/P2 failure in the limited manifest. Full native 225-suite regression, fuzzing and broader API compatibility remain uncertified. G0 NO-GO.
- Evidence docs/audits/python-compat-m6m8-direct-check.json.

## M6-B Native Object Identity Checkpoint — 2026-11-02

- Added bytecode OP_IS and OP_IS_NOT, preserving object reference identity distinct from structural or numeric equality. Chained comparisons support identity expressions without lowering to equality or calling __eq__.
- CPython 3.15.2 differential: **184 PASS / 11 FAIL of 195 cases**, 0 skipped, unsupported or timeout. One old builtin_id_identity P1 mismatch fixed; four additional aliasing, singleton and chained-identity fixtures PASS.
- Windows Release rudy native build PASS, Python compat unittest **77/77 PASS**, Rudy Modern Expressions PASS, git diff check PASS.
- Limitation: Rudy currently represents most ints/floats as unboxed Value numbers, so exact CPython PyObject allocation identity for non-singleton numeric objects is **NOT** guaranteed. Current integer identity uses value equality as a documented approximation; floats default non-identical. Boxed numeric identity or materialized object handles required before certification.
- Existing Ruby/Rudy .rdy identity behavior for values may change to reference identity; regression smoke exercised, full native 225-suite and JIT specialization unverified. Full G0 NO-GO.
- Evidence docs/audits/python-compat-m6b-direct-check.json. Remaining 11 fixture mismatches: grammar, iterators, class MRO, and Python 3.15 feature deltas.

## M5-A Native Lazy Iterator Checkpoint — 2026-11-02

- Implemented GC-traced ObjIterator native runtime object with collection, enumerate, and zip modes. Iterator holds source references and explicit cursor; no eager materialization for direct iter()/next()/list(iterator).
- Reworked builtins iter(), next(), enumerate(), zip() for supported collections, generator-backed zip, StopIteration and default argument. Items may legitimately be None; exhaustion uses a separate boolean state.
- 16 newly added fixtures cover independent cursors, mutable list iteration, unicode character iteration, zip uneven/empty, enumerate start, StopIteration default and existing legacy for-loop compatibility.
- The old for/yield-from compiler still lowers to indexed length/getitem. Its OP_ITER path temporarily materializes ObjIterator into a list to preserve finite-loop compatibility. M5-B MUST implement streaming loop lowering before full laziness claims. This can consume memory or hang on infinite iterables.
- Windows Release rudy build PASS; pinned CPython 3.15.2 strict differential **204 PASS / 7 FAIL** of **211 cases** (no skipped, timeout, unsupported). 4 previously failing iterator fixtures now PASS; all 16 added fixtures PASS; Python compatibility unittest **78/78 PASS**, Modern Expressions PASS, git diff check PASS.
- Remaining 7 P1 fixture mismatches: grammar_lambda_multi_args, grammar_type_alias_stmt, iterator_map_filter, datamodel_mro_inheritance, python_315_frozendict, python_315_sentinel, python_315_lazy_import_syntax.
- Missing/uncertified: lazy map/filter; typed iterator protocol on user classes; full iterator invalidation semantics, zip(strict=True), itertools; GC stress; full native 225-suite, JIT and cross-OS parity; comprehensive grammar/stdlib coverage. Full G0 NO-GO.
- Evidence docs/audits/python-compat-m5a-direct-check.json. No Python bridge used by passing cases.

## M4/M5 Native Lambda Defaults and Lazy Map/Filter — 2026-11-02

- Native parser now accepts literal default parameters in lambdas and enforces default-after-required ordering. Runtime closure call fills omitted trailing arguments, matching basic pinned CPython 3.15.2 cases. Complex expression defaults, positional-only, keyword-only, varargs/kwargs lambda conformance still NOT certified.
- ObjIterator now supports lazy map and filter modes with explicit GC-traced function/source references; each next() calls the callback on-demand, allows yielded None, and surfaces exhaustion separately.
- 9 new oracle fixtures pass (lambda overrides, None defaults, invalid ordering, lazy cursors, filter(None), iterator types and exhaustion).
- Release build PASS, 79/79 Python compatibility unittests PASS, Modern Expressions PASS, native CPython differential **215 PASS / 5 FAIL of 220**, 0 skipped/unsupported/timeout. Two earlier failures repaired.
- Current remaining P1 fixture IDs: grammar_type_alias_stmt, datamodel_mro_inheritance, python_315_frozendict, python_315_sentinel, python_315_lazy_import_syntax. Full CPython support remains G0 NO-GO.
- Caveats: currently map only supports one source iterable; Python supports multiple. Complex reentrant callback / GC stress, full 225 native suite and nontrivial lambda defaults require deeper certification.
- Evidence: docs/audits/python-compat-m4m5-direct-check.json.

## M8 Native Class MRO and Tuple Slicing — 2026-11-02

- Exposed native immutable __mro__ tuple from class MRO array and implemented tuple slicing with positive/negative indices and steps; source tuple rooted through allocation.
- Pinned CPython 3.15.2 native differential **219 PASS / 4 FAIL of 223 cases** (0 skipped/timeouts/unsupported); historic datamodel_mro_inheritance PASS, 3 additional MRO and tuple slicing fixtures PASS.
- Windows native Release build PASS, Python compatibility unittest 80/80 PASS. Full 225 native suites and GC/JIT stress NOT certified.
- Four remaining fixture failures are CPython 3.15 feature support: type alias statements, frozendict, sentinel, lazy import. Full Python 3.15 compatibility gate G0 NO-GO; grammar/stdlib breadth remains unverified.
- Evidence docs/audits/python-compat-m8-mro-direct-check.json.

## M9 Native Sentinel and Frozen Mapping Checkpoint — 2026-11-02

- Added named native sentinel object type with stable identity and GC-rooted name; distinct calls with same name create distinct objects. Supports type(...).__name__, repr, str, bool and identity in covered cases.
- Added frozen flag on compact ObjDict, constructor from dictionaries or sequences of pairs, distinct frozendict type and repr; post-construction assignment and deletion rejected. The optimized VM SET_INDEX paths had a stack-unwind SIGSEGV on throwing; fixed and separately verified with caught TypeError.
- Pinned CPython 3.15.2 differential **227 PASS / 2 FAIL of 229**, 0 skipped/unsupported/timeouts. Six new CPython 3.15 edge cases PASS. Host Python is older; CPython 3.15-only unittests pin oracle explicitly. 81/81 unittests PASS; native Release build PASS.
- Remaining 2 P1 fixture mismatches: grammar_type_alias_stmt and python_315_lazy_import_syntax.
- Limitations: frozen mapping hashability of nested mutable values and complete mapping protocol require independent checks. Sentinel pickling, copy/deepcopy, cross-interpreter identity, and exact error messages are not certified. No official full native/stdlib/grammar certification; G0 NO-GO.
- Evidence docs/audits/python-compat-m9-object-direct-check.json. Do not claim full Python 3.15 from these fixtures.

## M9 scoped implementation commit and independent follow-up — 2026-11-02

- Implementation committed on master: `dc3b76f` (`feat(python-compat): implement native type aliases and deferred lazy imports`). Source implements basic PEP 695 non-generic type aliases with deferred values and PEP 810 lazy-import proxies; this is **not** all PEP 695/810 behavior.
- Fresh Windows Release build succeeded, native CPython 3.15.2 pinned differential **239 PASS / 0 FAIL / 0 BRIDGED / 0 SKIPPED**; Python compat unit tests **82/82 PASS** before commit.
- A separate 16-probe adversarial suite found **7 PASS / 9 FAIL**. Known gaps: `zip(strict=True)`, surrogate string literal, non-interned numeric identity, `generator.send`, dict size-change during iteration, root object in diamond MRO, keyword-only lambda, f-string debug, `ExceptionGroup/except*`.
- No claim of full compatibility. Further stress/sanitizer/full native suites and much larger grammar/stdlib corpus remain mandatory for G0 GO.
- Evidence: `docs/audits/python-compat-m9-precommit-check.json` and `docs/audits/python-compat-expanded-smoke-20261102.json`.

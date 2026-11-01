# Rudy Native versus CPython 3.15.2 — M0 Discrepancy Ledger

**Status: OPEN / M0 PARTIAL; full compatibility NOT certified (G0 NO-GO).**
**Test Execution:** 120 cases executed across official CPython 3.15.2 and Rudy native (`build/Release/rudy.exe`).
- **PASS:** 78
- **FAIL:** 42
- **UNSUPPORTED:** 0
- **TIMEOUT:** 0
- **SKIPPED:** 0

**Deficit Triage:** 17 P0 blockers, 21 P1 major semantic gaps, 4 P2 diagnostic gaps.

## P0 Discrepancies — Core Language Blockers

P0 discrepancies directly violate fundamental Python language invariants (numeric range, bool arithmetic, unicode indexing, strict dialect syntax separation, and compiler stability).

| Case ID | Category | CPython 3.15.2 | Rudy Native | Target Milestone | Description / Cause |
|---|---|---|---|---|---|
| `bigint_power_100` | numbers | `1267650600228229401496703205376` | `0` | M2 (Numeric/BigInt) | stdout_mismatch |
| `bigint_decimal_literal` | numbers | `123456789012345678901234567890` | `9223372036854775807` | M2 (Numeric/BigInt) | stdout_mismatch |
| `python_bool_int` | numbers | `2` | `1.0` | M2 (Numeric/BigInt) | stdout_mismatch |
| `numeric_bool_subtraction` | numbers | `0 -1` | `TypeError (70)` | M2 (Numeric/BigInt) | rudy_raised_unexpected_TypeError |
| `bool_dict_key_equivalence` | objects | `1` | `2` | M3 (Object Model/Hash) | stdout_mismatch |
| `grammar_negative_yield_outside_func` | grammar | `SyntaxError` | `CRASH (139)` | M1 (Parser/Semantic Error Checks) | interpreter_crash (cp=1, rd=139) |
| `string_unicode_index` | unicode | `é` | `�` | M2 (Unicode/String) | stdout_mismatch |
| `unicode_string_len` | unicode | `2` | `3` | M2 (Unicode/String) | stdout_mismatch |
| `unicode_multi_byte_slice` | unicode | `fé` | `f�` | M2 (Unicode/String) | stdout_mismatch |
| `unicode_identifier_variable` | unicode | `42` | `SyntaxError (65)` | M1 (Lexer/Unicode Identifiers) | rudy_raised_unexpected_SyntaxError |
| `scope_negative_unbound_local` | scopes | `unbound` | `None` | M4 (Scopes/UnboundLocalError) | stdout_mismatch |
| `rudy_specific_nullish` | strict_dialect | `SyntaxError` | `7` | M1 (Strict Python Dialect) | rudy_failed_to_raise_SyntaxError |
| `rudy_specific_pipeline` | strict_dialect | `SyntaxError` | `3` | M1 (Strict Python Dialect) | rudy_failed_to_raise_SyntaxError |
| `rudy_specific_nullish_assign` | strict_dialect | `SyntaxError` | `5` | M1 (Strict Python Dialect) | rudy_failed_to_raise_SyntaxError |
| `rudy_specific_optional_chaining` | strict_dialect | `SyntaxError` | `None` | M1 (Strict Python Dialect) | rudy_failed_to_raise_SyntaxError |
| `rudy_specific_arrow_func` | strict_dialect | `SyntaxError` | `10` | M1 (Strict Python Dialect) | rudy_failed_to_raise_SyntaxError |
| `grammar_negative_invalid_parameters` | grammar | `SyntaxError` | `` | M1 (SyntaxError Diagnostics) | rudy_failed_to_raise_SyntaxError |

## P1 Discrepancies — Major Standard Semantics

P1 discrepancies involve missing builtin types, iterator protocols, object model dunders, set operators, and Python 3.15 additions.

| Case ID | Category | CPython 3.15.2 | Rudy Native | Target Milestone | Description / Cause |
|---|---|---|---|---|---|
| `grammar_set_comprehension` | grammar | `[0, 1, 2]` | `[]` | M1/M3 (Set Comprehensions) | stdout_mismatch |
| `grammar_lambda_multi_args` | grammar | `6` | `SyntaxError (65)` | M1/M4 (Lambda Default Arguments) | rudy_raised_unexpected_SyntaxError |
| `grammar_type_alias_stmt` | grammar | `MyInt` | `RuntimeError (70)` | M1/M9 (Type Alias Statements PEP 695) | rudy_raised_unexpected_RuntimeError |
| `grammar_negative_break_outside_loop` | grammar | `SyntaxError` | `RuntimeError (65)` | M1 (SyntaxError Diagnostics) | exception_mismatch_SyntaxError_vs_RuntimeError |
| `grammar_negative_continue_outside_loop` | grammar | `SyntaxError` | `RuntimeError (65)` | M1 (SyntaxError Diagnostics) | exception_mismatch_SyntaxError_vs_RuntimeError |
| `grammar_negative_return_outside_func` | grammar | `SyntaxError` | `RuntimeError (65)` | M1 (SyntaxError Diagnostics) | exception_mismatch_SyntaxError_vs_RuntimeError |
| `enumerate_type` | iteration | `enumerate` | `list` | M5 (Lazy Iterator Objects) | stdout_mismatch |
| `zip_type` | iteration | `zip` | `list` | M5 (Lazy Iterator Objects) | stdout_mismatch |
| `iterator_iter_next` | iteration | `10 20` | `UNKNOWN_FAILURE (70)` | M5 (Iterator Protocol iter/next) | rudy_raised_unexpected_UNKNOWN_FAILURE |
| `iterator_stop_iteration` | iteration | `exhausted` | `UNKNOWN_FAILURE (70)` | M5 (StopIteration Exception) | rudy_raised_unexpected_UNKNOWN_FAILURE |
| `iterator_map_filter` | iteration | `[4, 6]` | `SyntaxError (70)` | M5 (map/filter Builtins) | rudy_raised_unexpected_SyntaxError |
| `builtin_isinstance_subclass` | builtins | `True True` | `RuntimeError (70)` | M3 (MRO/issubclass Builtin) | rudy_raised_unexpected_RuntimeError |
| `builtin_divmod` | builtins | `(3, 2)` | `[3, 2]` | M2/Builtins (divmod Builtin) | stdout_mismatch |
| `builtin_id_identity` | builtins | `True True` | `True False` | M3 (Object Identity) | stdout_mismatch |
| `collections_set_ops` | collections | `[1, 2, 3] [2]` | `[] []` | M3 (Set Bitwise Operators | &) | stdout_mismatch |
| `datamodel_dunder_str_repr` | datamodel | `str_p repr_p` | `str_p str_p` | M3 (Dunder __str__/__repr__) | stdout_mismatch |
| `datamodel_mro_inheritance` | datamodel | `['B', 'A']` | `AttributeError (70)` | M3 (C3 MRO __mro__) | rudy_raised_unexpected_AttributeError |
| `python_315_frozendict` | python_315 | `frozendict` | `NameError (70)` | M9 (PEP 814 frozendict) | rudy_raised_unexpected_NameError |
| `python_315_sentinel` | python_315 | `sentinel` | `NameError (70)` | M9 (PEP 661 sentinel) | rudy_raised_unexpected_NameError |
| `python_315_lazy_import_syntax` | python_315 | `4.0` | `NameError (70)` | M9 (PEP 810 lazy import) | rudy_raised_unexpected_NameError |
| `grammar_negative_invalid_arguments` | grammar | `SyntaxError` | `RuntimeError (65)` | M1 (SyntaxError Diagnostics) | exception_mismatch_SyntaxError_vs_RuntimeError |

## P2 Discrepancies — Diagnostic & Edge Semantics

P2 discrepancies include exception subclassing nuances (IndentationError vs SyntaxError), casefold string algorithms, and unicode escapes.

| Case ID | Category | CPython 3.15.2 | Rudy Native | Target Milestone | Description / Cause |
|---|---|---|---|---|---|
| `grammar_negative_invalid_indent` | grammar | `IndentationError` | `SyntaxError (65)` | M1 (IndentationError Diagnostic) | exception_mismatch_IndentationError_vs_SyntaxError |
| `unicode_escape_sequence` | unicode | `A😀` | `\u0041\U0001F600` | M2 (Unicode/String) | stdout_mismatch |
| `unicode_casefold` | unicode | `ss` | `RuntimeError (70)` | M2 (Unicode/String) | rudy_raised_unexpected_RuntimeError |
| `exception_negative_attribute_error` | exceptions | `caught_attr_error` | `RuntimeError (70)` | M4 (AttributeError Propagation) | rudy_raised_unexpected_RuntimeError |

## Remediation Roadmaps by Milestone

- **M1 (Strict Grammar & Diagnostics):** Enforce strict Python mode rejecting `??`, `|>`, `?.`, `??=`, `=>`; eliminate compiler crash on `yield` outside function; classify SyntaxError vs RuntimeError; reject invalid parameter ordering (`def f(a=1, b): pass`).
- **M2 (BigInt, Numeric & Unicode):** Introduce arbitrary precision integer heap allocation; support Python bool-as-int; UTF-8 codepoint indexing and length; Unicode identifier parsing.
- **M3 (Object Model & Dunders):** Dict key hashing equivalence (`hash(True) == hash(1)`); implement `__str__`, `__repr__`, `__mro__`; set bitwise operators (`|`, `&`).
- **M4 (Scopes & Exceptions):** UnboundLocalError detection for local assignment after read; exception attribute propagation.
- **M5 (Lazy Iterators):** Replace eager realization in `zip` and `enumerate` with true lazy iterator objects; implement `iter()` and `next()` builtins and `StopIteration` protocol.
- **M9 (Python 3.15 Delta):** Add `frozendict` (PEP 814), `sentinel` (PEP 661), and `lazy import` (PEP 810) support.

A PASS in this fixture suite is NOT a general compatibility certificate.

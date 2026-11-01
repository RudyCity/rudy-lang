# Rudy Native versus CPython 3.15.2 — M0 Discrepancy Ledger

**Status: OPEN / M0 partial; compatibility NOT certified.**
Executed 24 cases: 13 PASS, 11 FAIL, 0 SKIPPED, 0 TIMEOUT.

These priorities are preliminary until independent audit.

| Case ID | Category | CPython | Rudy Native | Priority |
|---|---|---|---|---|
| bigint_power_100 | numbers | 1267650600228229401496703205376 | 0 | P0 |
| bigint_decimal_literal | numbers | 123456789012345678901234567890 | 9223372036854775807 | P0 |
| python_bool_int | numbers | 2 | 1.0 | P0 |
| bool_dict_key_equivalence | objects | 1 | 2 | P0 |
| enumerate_type | iteration | enumerate | list | P1 |
| zip_type | iteration | zip | list | P1 |
| string_unicode_index | unicode | é | � | P0 |
| rudy_specific_nullish | strict_dialect | SyntaxError | 7 | P0 |
| rudy_specific_pipeline | strict_dialect | SyntaxError | 3 | P0 |
| python_315_frozendict | python_315 | frozendict | NameError | P1 |
| python_315_sentinel | python_315 | sentinel | NameError | P1 |

## Remediation direction

M1 strict parser/dialect; M2 BigInt/numeric/Unicode; M3 object/hash/bool-int; M5 lazy iterator objects; M9 3.15 builtins.

A PASS in this fixture suite is not a general compatibility certificate.

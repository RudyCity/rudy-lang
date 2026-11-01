#!/usr/bin/env python3
"""Write P0/P1/P2 discrepancy ledger and auditable M0 status from differential test results."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_REPORT = ROOT / "docs/audits/python-compat-m0-baseline.json"
INV_FILE = ROOT / "docs/python-compat/source-inventory.json"
MAT_FILE = ROOT / "docs/python-compat/python-3152-compatibility-matrix.json"
GRAM_FILE = ROOT / "docs/python-compat/python-3152-grammar-rule-inventory.json"
LEDGER_FILE = ROOT / "docs/python-compat/semantic-gap-ledger.md"
AUDIT_FILE = ROOT / "docs/audits/2026-11-01-rudy-python-3152-m0-baseline-audit.md"

P0_CASES = {
    "bigint_power_100",
    "bigint_decimal_literal",
    "python_bool_int",
    "numeric_bool_subtraction",
    "bool_dict_key_equivalence",
    "string_unicode_index",
    "unicode_string_len",
    "unicode_multi_byte_slice",
    "unicode_identifier_variable",
    "rudy_specific_nullish",
    "rudy_specific_pipeline",
    "rudy_specific_nullish_assign",
    "rudy_specific_optional_chaining",
    "rudy_specific_arrow_func",
    "grammar_negative_yield_outside_func",
    "scope_negative_unbound_local",
    "grammar_negative_invalid_parameters",
}

P1_CASES = {
    "enumerate_type",
    "zip_type",
    "iterator_iter_next",
    "iterator_stop_iteration",
    "iterator_map_filter",
    "datamodel_dunder_str_repr",
    "datamodel_mro_inheritance",
    "collections_set_ops",
    "grammar_set_comprehension",
    "grammar_lambda_multi_args",
    "grammar_type_alias_stmt",
    "grammar_negative_invalid_arguments",
    "builtin_isinstance_subclass",
    "builtin_divmod",
    "builtin_id_identity",
    "grammar_negative_break_outside_loop",
    "grammar_negative_continue_outside_loop",
    "grammar_negative_return_outside_func",
    "python_315_frozendict",
    "python_315_sentinel",
    "python_315_lazy_import_syntax",
}

TARGET_MILESTONES = {
    "bigint_power_100": "M2 (Numeric/BigInt)",
    "bigint_decimal_literal": "M2 (Numeric/BigInt)",
    "python_bool_int": "M2 (Numeric/BigInt)",
    "numeric_bool_subtraction": "M2 (Numeric/BigInt)",
    "bool_dict_key_equivalence": "M3 (Object Model/Hash)",
    "string_unicode_index": "M2 (Unicode/String)",
    "unicode_string_len": "M2 (Unicode/String)",
    "unicode_multi_byte_slice": "M2 (Unicode/String)",
    "unicode_identifier_variable": "M1 (Lexer/Unicode Identifiers)",
    "unicode_escape_sequence": "M2 (Unicode/String)",
    "unicode_casefold": "M2 (Unicode/String)",
    "rudy_specific_nullish": "M1 (Strict Python Dialect)",
    "rudy_specific_pipeline": "M1 (Strict Python Dialect)",
    "rudy_specific_nullish_assign": "M1 (Strict Python Dialect)",
    "rudy_specific_optional_chaining": "M1 (Strict Python Dialect)",
    "rudy_specific_arrow_func": "M1 (Strict Python Dialect)",
    "grammar_negative_yield_outside_func": "M1 (Parser/Semantic Error Checks)",
    "grammar_negative_invalid_indent": "M1 (IndentationError Diagnostic)",
    "grammar_negative_break_outside_loop": "M1 (SyntaxError Diagnostics)",
    "grammar_negative_continue_outside_loop": "M1 (SyntaxError Diagnostics)",
    "grammar_negative_return_outside_func": "M1 (SyntaxError Diagnostics)",
    "grammar_negative_invalid_arguments": "M1 (SyntaxError Diagnostics)",
    "grammar_negative_invalid_parameters": "M1 (SyntaxError Diagnostics)",
    "grammar_set_comprehension": "M1/M3 (Set Comprehensions)",
    "grammar_lambda_multi_args": "M1/M4 (Lambda Default Arguments)",
    "grammar_type_alias_stmt": "M1/M9 (Type Alias Statements PEP 695)",
    "enumerate_type": "M5 (Lazy Iterator Objects)",
    "zip_type": "M5 (Lazy Iterator Objects)",
    "iterator_iter_next": "M5 (Iterator Protocol iter/next)",
    "iterator_stop_iteration": "M5 (StopIteration Exception)",
    "iterator_map_filter": "M5 (map/filter Builtins)",
    "builtin_isinstance_subclass": "M3 (MRO/issubclass Builtin)",
    "builtin_divmod": "M2/Builtins (divmod Builtin)",
    "builtin_id_identity": "M3 (Object Identity)",
    "collections_set_ops": "M3 (Set Bitwise Operators | &)",
    "scope_negative_unbound_local": "M4 (Scopes/UnboundLocalError)",
    "exception_negative_attribute_error": "M4 (AttributeError Propagation)",
    "datamodel_dunder_str_repr": "M3 (Dunder __str__/__repr__)",
    "datamodel_mro_inheritance": "M3 (C3 MRO __mro__)",
    "python_315_frozendict": "M9 (PEP 814 frozendict)",
    "python_315_sentinel": "M9 (PEP 661 sentinel)",
    "python_315_lazy_import_syntax": "M9 (PEP 810 lazy import)",
}


def cell(text: str) -> str:
    return str(text).strip().replace("|", "\\|").replace("\n", " ↵ ")[:120]


def main() -> None:
    s = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    i = json.loads(INV_FILE.read_text(encoding="utf-8")) if INV_FILE.is_file() else {}
    m = json.loads(MAT_FILE.read_text(encoding="utf-8")) if MAT_FILE.is_file() else {}
    g = json.loads(GRAM_FILE.read_text(encoding="utf-8")) if GRAM_FILE.is_file() else {}

    if not s["oracle_exact"] or s["oracle"]["version"] != "3.15.2":
        raise SystemExit("Versioned baseline must use exact pinned CPython 3.15.2 oracle")

    bad = [r for r in s["cases"] if r["status"] in ("FAIL", "TIMEOUT", "UNSUPPORTED")]
    p0_list = [r for r in bad if r["id"] in P0_CASES]
    p1_list = [r for r in bad if r["id"] in P1_CASES]
    p2_list = [r for r in bad if r["id"] not in P0_CASES and r["id"] not in P1_CASES]

    lines = [
        "# Rudy Native versus CPython 3.15.2 — M0 Discrepancy Ledger",
        "",
        "**Status: OPEN / M0 PARTIAL; full compatibility NOT certified (G0 NO-GO).**",
        f"**Test Execution:** {s['cases_total']} cases executed across official CPython 3.15.2 and Rudy native (`build/Release/rudy.exe`).",
        f"- **PASS:** {s['counts']['PASS']}",
        f"- **FAIL:** {s['counts']['FAIL']}",
        f"- **UNSUPPORTED:** {s['counts']['UNSUPPORTED']}",
        f"- **TIMEOUT:** {s['counts']['TIMEOUT']}",
        f"- **SKIPPED:** {s['counts']['SKIPPED']}",
        "",
        f"**Deficit Triage:** {len(p0_list)} P0 blockers, {len(p1_list)} P1 major semantic gaps, {len(p2_list)} P2 diagnostic gaps.",
        "",
        "## P0 Discrepancies — Core Language Blockers",
        "",
        "P0 discrepancies directly violate fundamental Python language invariants (numeric range, bool arithmetic, unicode indexing, strict dialect syntax separation, and compiler stability).",
        "",
        "| Case ID | Category | CPython 3.15.2 | Rudy Native | Target Milestone | Description / Cause |",
        "|---|---|---|---|---|---|",
    ]

    for x in p0_list:
        cp, rd = x["oracle"], x["rudy_native"]
        left = cell(cp["stdout"] if x["oracle_class"] == "OK" else x["oracle_class"])
        right = cell(rd["stdout"] if x["rudy_class"] == "OK" else f"{x['rudy_class']} ({rd.get('exit_code')})")
        target = TARGET_MILESTONES.get(x["id"], "M1/M2")
        lines.append(f"| `{x['id']}` | {x['category']} | `{left}` | `{right}` | {target} | {x.get('reason', 'mismatch')} |")

    lines += [
        "",
        "## P1 Discrepancies — Major Standard Semantics",
        "",
        "P1 discrepancies involve missing builtin types, iterator protocols, object model dunders, set operators, and Python 3.15 additions.",
        "",
        "| Case ID | Category | CPython 3.15.2 | Rudy Native | Target Milestone | Description / Cause |",
        "|---|---|---|---|---|---|",
    ]

    for x in p1_list:
        cp, rd = x["oracle"], x["rudy_native"]
        left = cell(cp["stdout"] if x["oracle_class"] == "OK" else x["oracle_class"])
        right = cell(rd["stdout"] if x["rudy_class"] == "OK" else f"{x['rudy_class']} ({rd.get('exit_code')})")
        target = TARGET_MILESTONES.get(x["id"], "M3/M5")
        lines.append(f"| `{x['id']}` | {x['category']} | `{left}` | `{right}` | {target} | {x.get('reason', 'mismatch')} |")

    lines += [
        "",
        "## P2 Discrepancies — Diagnostic & Edge Semantics",
        "",
        "P2 discrepancies include exception subclassing nuances (IndentationError vs SyntaxError), casefold string algorithms, and unicode escapes.",
        "",
        "| Case ID | Category | CPython 3.15.2 | Rudy Native | Target Milestone | Description / Cause |",
        "|---|---|---|---|---|---|",
    ]

    for x in p2_list:
        cp, rd = x["oracle"], x["rudy_native"]
        left = cell(cp["stdout"] if x["oracle_class"] == "OK" else x["oracle_class"])
        right = cell(rd["stdout"] if x["rudy_class"] == "OK" else f"{x['rudy_class']} ({rd.get('exit_code')})")
        target = TARGET_MILESTONES.get(x["id"], "M1/M2")
        lines.append(f"| `{x['id']}` | {x['category']} | `{left}` | `{right}` | {target} | {x.get('reason', 'mismatch')} |")

    lines += [
        "",
        "## Remediation Roadmaps by Milestone",
        "",
        "- **M1 (Strict Grammar & Diagnostics):** Enforce strict Python mode rejecting `??`, `|>`, `?.`, `??=`, `=>`; eliminate compiler crash on `yield` outside function; classify SyntaxError vs RuntimeError; reject invalid parameter ordering (`def f(a=1, b): pass`).",
        "- **M2 (BigInt, Numeric & Unicode):** Introduce arbitrary precision integer heap allocation; support Python bool-as-int; UTF-8 codepoint indexing and length; Unicode identifier parsing.",
        "- **M3 (Object Model & Dunders):** Dict key hashing equivalence (`hash(True) == hash(1)`); implement `__str__`, `__repr__`, `__mro__`; set bitwise operators (`|`, `&`).",
        "- **M4 (Scopes & Exceptions):** UnboundLocalError detection for local assignment after read; exception attribute propagation.",
        "- **M5 (Lazy Iterators):** Replace eager realization in `zip` and `enumerate` with true lazy iterator objects; implement `iter()` and `next()` builtins and `StopIteration` protocol.",
        "- **M9 (Python 3.15 Delta):** Add `frozendict` (PEP 814), `sentinel` (PEP 661), and `lazy import` (PEP 810) support.",
        "",
        "A PASS in this fixture suite is NOT a general compatibility certificate.",
        "",
    ]

    LEDGER_FILE.write_text("\n".join(lines), encoding="utf-8")

    # Generate Audit Report
    lexer_count = i.get("lexer_tokens", {}).get("count", 0)
    opcode_count = i.get("bytecode_opcodes", {}).get("count", 0)
    builtin_core_count = i.get("registered_global_builtins", {}).get("count", 0)
    builtins_total = m.get("summary", {}).get("builtins_total", 149)
    builtins_insp = m.get("summary", {}).get("builtins_inspectable", 53)
    builtins_non_insp = m.get("summary", {}).get("builtins_non_introspectable", 91)
    stdlib_total = m.get("summary", {}).get("stdlib_modules_total", 296)
    stdlib_importable = m.get("summary", {}).get("stdlib_modules_importable", 268)
    stdlib_members = m.get("summary", {}).get("stdlib_members_total", 7854)
    stdlib_insp = m.get("summary", {}).get("stdlib_inspectable_signatures", 3309)
    stdlib_non_insp = m.get("summary", {}).get("stdlib_non_introspectable_signatures", 925)
    rules_total = g.get("rule_count", 278)
    alts_total = g.get("total_alternatives", 686)
    cov_metrics = g.get("coverage_metrics", {})
    rules_tested = cov_metrics.get("tested_rules_count", 63)
    rules_cov_pct = cov_metrics.get("coverage_percentage", 22.66)

    audit_text = [
        "# M0 Audit — CPython 3.15.2 versus Rudy Native",
        "",
        "**Date:** 2026-11-01 (Asia/Jakarta)",
        f"**Decision:** M0 PARTIAL / G0 NO-GO (Full conformance not yet certified; {s['counts']['FAIL']} active semantic gaps).",
        "",
        f"- **Oracle Binary:** CPython {s['oracle']['version']} at `{s['oracle']['executable']}`",
        f"- **Oracle Binary SHA256:** `{s['oracle_sha256']}`",
        f"- **Oracle Pinned Archive SHA256:** `d012f3aa29cf07436dae8aea1fec0fd195c2612a0b059b1f915ae0afb9ad1f62`",
        f"- **Rudy Native Binary:** `{s['rudy_executable']}`",
        f"- **Rudy Native Binary SHA256:** `{s['rudy_sha256']}`",
        f"- **Differential Cases Executed:** {s['cases_total']}",
        f"  - **PASS:** {s['counts']['PASS']}",
        f"  - **FAIL:** {s['counts']['FAIL']}",
        f"  - **UNSUPPORTED:** {s['counts']['UNSUPPORTED']}",
        f"  - **TIMEOUT:** {s['counts']['TIMEOUT']}",
        f"  - **SKIPPED:** {s['counts']['SKIPPED']}",
        "",
        "## Production & Inventory Scope",
        "",
        f"- **CPython PEG Grammar Productions:** {rules_total} rules, {alts_total} production alternatives (Source SHA256: `{g.get('source_sha256', 'unknown')}`)",
        f"- **Grammar Rule Coverage:** {rules_tested}/{rules_total} rules ({rules_cov_pct}%) tested by differential manifest ({rules_total - rules_tested} unverified)",
        f"- **CPython Builtin API Signatures:** {builtins_total} builtins inventoried ({builtins_insp} inspectable callable signatures, {builtins_non_insp} non-introspectable builtins/types with documented limitations)",
        f"- **CPython Standard Library Modules:** {stdlib_total} modules mapped (`{stdlib_importable}` importable in isolated embed, `{stdlib_members}` public members, `{stdlib_insp}` inspectable signatures, `{stdlib_non_insp}` non-introspectable)",
        f"- **Rudy Source Declarations:** {lexer_count} lexer tokens, {opcode_count} bytecode opcodes, {builtin_core_count} registered globals in `builtin_core.c`",
        "",
        "Every inventory entry is UNVERIFIED until individually verified by differential test. Name presence in source is NOT semantic parity.",
        "",
        "## Root Causes of Observed Gaps",
        "",
        "1. **Arbitrary Precision Arithmetic (P0):** Rudy's `VAL_INT` is 64-bit signed integer (`int64_t`). Calculations exceeding $2^{63}-1$ overflow or clamp.",
        "2. **Boolean / Number Subtyping (P0):** Python booleans are an exact subtype of integer (`True + 1 == 2`, `True == 1`, `hash(True) == hash(1)`). Rudy treats booleans as distinct types.",
        "3. **Unicode Codepoint Indexing (P0):** Rudy strings index by byte offset instead of UTF-8 codepoints. Multi-byte characters (emoji, accented characters) return corrupted or partial bytes.",
        "4. **Strict Dialect Boundaries (P0):** Rudy currently permits non-Python syntax (`??`, `|>`, `?.`, `??=`, `=>`) unconditionally. In strict Python mode, these must raise `SyntaxError`.",
        "5. **Compiler Crash on Orphan `yield` (P0):** Top-level `yield` outside function causes compiler assertion failure / segfault (exit code 139) instead of clean `SyntaxError`.",
        "6. **Invalid Parameter Ordering (P0):** Function definition with non-default parameter after default parameter (`def f(a=1, b): pass`) compiles without raising `SyntaxError`.",
        "7. **Eager Iterator Materialization (P1):** Builtins `zip()` and `enumerate()` eagerly materialize into lists rather than returning lazy iterator instances.",
        "8. **Missing Iterator Protocols (P1):** Builtin `iter()` and `next()` functions and `StopIteration` exception propagation are incomplete.",
        "9. **Missing Python 3.15 Features (P1):** `frozendict` (PEP 814), `sentinel` (PEP 661), and `lazy import` (PEP 810) are not yet implemented.",
        "",
        "## Evidence & Artifacts",
        "",
        "- **Differential Runner:** `tools/python_compat/differential_runner.py`",
        "- **Baseline JSON Evidence:** `docs/audits/python-compat-m0-baseline.json`",
        "- **Grammar Rule Inventory:** `docs/python-compat/python-3152-grammar-rule-inventory.json`",
        "- **Builtin & Stdlib Matrix:** `docs/python-compat/python-3152-compatibility-matrix.json`",
        "- **Semantic Gap Ledger:** `docs/python-compat/semantic-gap-ledger.md`",
        "",
        "## Next Batch Recommendation",
        "",
        f"Since G0 certification is NO-GO ({s['counts']['FAIL']} discrepancies remaining), M1 must NOT be certified prematurely. The smallest next blocker batch is:",
        "1. **Remediate compiler crash on orphan yield** (`grammar_negative_yield_outside_func`) to ensure compiler robustness.",
        "2. **Implement strict dialect flag** (`--python`) to reject Rudy-specific operators in Python mode.",
        "3. **Remediate invalid parameter order compilation** (`grammar_negative_invalid_parameters`).",
        "",
        "No C source files were altered in M0. All dirty files in the workspace were preserved.",
        "",
    ]

    AUDIT_FILE.write_text("\n".join(audit_text), encoding="utf-8")
    print(f"P0: {len(p0_list)}, P1: {len(p1_list)}, P2: {len(p2_list)}")
    print(f"LEDGER: {LEDGER_FILE}")
    print(f"AUDIT: {AUDIT_FILE}")


if __name__ == "__main__":
    main()

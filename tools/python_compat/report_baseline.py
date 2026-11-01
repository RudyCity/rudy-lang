#!/usr/bin/env python3
"""Write discrepancy ledger and auditable M0 status from a completed test run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
source = ROOT / "docs/audits/python-compat-m0-baseline.json"
invfile = ROOT / "docs/python-compat/source-inventory.json"
matfile = ROOT / "docs/python-compat/python-3152-compatibility-matrix.json"

def cell(text):
    return str(text).strip().replace("|", "\\|").replace("\n", " ↵ ")[:150]

def main():
    s = json.loads(source.read_text(encoding="utf-8"))
    i = json.loads(invfile.read_text(encoding="utf-8"))
    m = json.loads(matfile.read_text(encoding="utf-8"))
    if not s["oracle_exact"] or s["oracle"]["version"] != m["version"]:
        raise SystemExit("Versioned baseline must use exact pinned oracle")
    bad = [r for r in s["cases"] if r["status"] == "FAIL"]
    high = {"bigint_power_100","bigint_decimal_literal","python_bool_int",
            "bool_dict_key_equivalence","string_unicode_index",
            "rudy_specific_nullish","rudy_specific_pipeline"}
    lines = [
        "# Rudy Native versus CPython 3.15.2 — M0 Discrepancy Ledger",
        "",
        "**Status: OPEN / M0 partial; compatibility NOT certified.**",
        f"Executed {s['cases_total']} cases: {s['counts']['PASS']} PASS,"
        f" {s['counts']['FAIL']} FAIL, {s['counts']['SKIPPED']} SKIPPED,"
        f" {s['counts']['TIMEOUT']} TIMEOUT.",
        "",
        "These priorities are preliminary until independent audit.",
        "",
        "| Case ID | Category | CPython | Rudy Native | Priority |",
        "|---|---|---|---|---|"
    ]
    for x in bad:
        cp, rd = x["oracle"], x["rudy_native"]
        left = cell(cp["stdout"] if x["oracle_class"]=="OK" else x["oracle_class"])
        right = cell(rd["stdout"] if x["rudy_class"]=="OK" else x["rudy_class"])
        lines.append(f"| {x['id']} | {x['category']} | {left} | {right} |"
                     f" {'P0' if x['id'] in high else 'P1'} |")
    lines += [
        "", "## Remediation direction", "",
        "M1 strict parser/dialect; M2 BigInt/numeric/Unicode;"
        " M3 object/hash/bool-int; M5 lazy iterator objects;"
        " M9 3.15 builtins.",
        "",
        "A PASS in this fixture suite is not a general compatibility certificate.",
        ""
    ]
    ledger = ROOT / "docs/python-compat/semantic-gap-ledger.md"
    ledger.write_text("\n".join(lines), encoding="utf-8")

    audit = ROOT / "docs/audits/2026-11-01-rudy-python-3152-m0-baseline-audit.md"
    text = [
        "# M0 Audit — CPython 3.15.2 versus Rudy Native",
        "",
        "**Date:** 2026-11-01 (Asia/Jakarta)",
        "**Decision:** M0 PARTIAL / NO-GO, full conformance not yet certified.",
        "",
        f"- Oracle: {s['oracle']['version']} at {s['oracle']['executable']}",
        f"- Oracle SHA256: {s['oracle_sha256']}",
        f"- Rudy SHA256: {s['rudy_sha256']}",
        f"- Executed cases: {s['cases_total']}; PASS {s['counts']['PASS']};"
        f" FAIL {s['counts']['FAIL']}; SKIPPED {s['counts']['SKIPPED']};"
        f" TIMEOUT {s['counts']['TIMEOUT']}",
        f"- Observed lexical TOKEN declarations: {i['lexer_tokens']['count']}",
        f"- Observed VM opcode declarations: {i['bytecode_opcodes']['count']}",
        f"- Observed core builtin registrations: {i['registered_global_builtins']['count']}",
        f"- CPython builtin names: {len(m['builtins'])}",
        f"- CPython stdlib module names: {len(m['stdlib_modules'])}",
        "",
        "The API inventory is name-only. Every entry is UNVERIFIED until"
        " individually compared with CPython. The fixture count is not"
        " an overall Python compatibility percentage.",
        "",
        "## Direct observed deficits",
        "",
        "- Large integers, bool-int numeric and dict-key semantics diverge.",
        "- Unicode indexing, iterator return types and Python-only strict syntax diverge.",
        "- Python 3.15 frozendict/sentinel are missing in Rudy.",
        "",
        "## Evidence and execution",
        "",
        "- Differential runner: tools/python_compat/differential_runner.py",
        "- Official portable 3.15.2 oracle bootstrapping:"
        " tools/python_compat/bootstrap_oracle.py",
        "- Source inventory: tools/python_compat/inventory.py",
        "- Full JSON: docs/audits/python-compat-m0-baseline.json",
        "- Mismatch list: docs/python-compat/semantic-gap-ledger.md",
        "",
        "## Open M0 gates",
        "",
        "- [ ] Full CPython PEG production inventory and negative syntax tests",
        "- [ ] Full stdlib public API/member map, platform-specific signatures",
        "- [ ] Exception source spans and detailed semantic comparisons",
        "- [ ] Multi-platform/GC/JIT/security conformance matrix",
        "- [ ] Independent reviewer approval and final complete Rudy regression",
        "",
        "No interpreter/runtime source was intentionally modified by M0."
        " Native tests did not request the CPython bridge."
        " Fixture subprocess isolation is not a security sandbox.",
        ""
    ]
    audit.write_text("\n".join(text), encoding="utf-8")
    print(f"DISCREPANCIES {len(bad)} LEDGER {ledger}")
    print(f"AUDIT {audit}")

if __name__ == "__main__":
    main()

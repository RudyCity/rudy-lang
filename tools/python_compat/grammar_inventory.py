#!/usr/bin/env python3
"""Inventory CPython 3.15.2 PEG grammar at production-level with full alternatives.

Parses official version-pinned python.gram and records rule productions,
return types, memo annotations, alternatives, and explicit test linkage.
Strips C semantic actions { ... } before extracting tokens, soft keywords, and keywords.
Reports coverage metrics honestly: tested vs untested rules without implying parity.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
URL = "https://raw.githubusercontent.com/python/cpython/v3.15.2/Grammar/python.gram"
OUT = ROOT / "docs/python-compat/python-3152-grammar-rule-inventory.json"
CACHE_FILE = Path(tempfile.gettempdir()) / "rudy-python-3.15.2.gram"
CASES_FILE = ROOT / "tests/python_compat/cases.json"

HEADER_RE = re.compile(r"^([a-z][a-z0-9_]*)(?:\[([^\]\n]*)\])?(?:\s*\(([^)\n]*)\))?\s*:(.*)")


def strip_c_actions(text: str) -> str:
    """Strip C semantic actions { ... } from PEG grammar body."""
    cleaned = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
        elif depth == 0:
            cleaned.append(ch)
        i += 1
    return "".join(cleaned)


def categorize_rule(name: str) -> str:
    if name.startswith("invalid_"):
        return "invalid_syntax"
    if any(k in name for k in ("stmt", "statement", "import", "def", "class", "assignment")):
        return "statement"
    if any(k in name for k in ("expr", "term", "factor", "atom", "primary", "slice", "comparison")):
        return "expression"
    if "pattern" in name:
        return "pattern"
    if any(k in name for k in ("param", "arg", "kwarg")):
        return "parameter"
    if any(k in name for k in ("literal", "number", "string")):
        return "literal"
    if "type" in name:
        return "type_alias"
    return "general"


def parse_grammar(text: str) -> list[dict]:
    lines = text.splitlines()
    rules: list[dict] = []
    cur: dict | None = None
    cur_lines: list[str] = []

    def finalize_cur():
        if not cur:
            return
        peg_lines = [re.sub(r"#.*$", "", l).strip() for l in cur_lines if re.sub(r"#.*$", "", l).strip()]
        combined_peg = strip_c_actions("\n".join(peg_lines))
        colon_idx = combined_peg.find(":")
        body = combined_peg[colon_idx + 1:].strip() if colon_idx != -1 else combined_peg.strip()

        # Split alternatives by '|' at top-level depth (handling multi-line continuations and brackets)
        alts = []
        current_alt = []
        depth = 0
        in_sq = False
        in_dq = False
        for ch in body:
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif not in_sq and not in_dq:
                if ch in "([":
                    depth += 1
                elif ch in ")]":
                    if depth > 0:
                        depth -= 1
                elif ch == "|" and depth == 0:
                    alt_str = " ".join("".join(current_alt).split())
                    if alt_str:
                        alts.append(alt_str)
                    current_alt = []
                    continue
            current_alt.append(ch)
        alt_str = " ".join("".join(current_alt).split())
        if alt_str:
            alts.append(alt_str)

        cur["alternatives"] = alts
        cur["alternative_count"] = len(alts)

        # Extract keywords ('...'), soft keywords ("..."), and tokens from clean PEG body ONLY
        keywords = sorted(set(re.findall(r"'([^']+)'", body)))
        soft_keywords = sorted(set(re.findall(r'"([^"]+)"', body)))
        tokens = sorted(set(re.findall(r"\b([A-Z][A-Z0-9_]+)\b", body)))
        cur["keywords"] = keywords
        cur["soft_keywords"] = soft_keywords
        cur["tokens"] = tokens
        cur["raw_production"] = "\n".join(cur_lines)[:500] + ("..." if len("\n".join(cur_lines)) > 500 else "")
        rules.append(cur)

    for i, line in enumerate(lines):
        m = HEADER_RE.match(line)
        if m:
            finalize_cur()
            name = m.group(1)
            ret_type = (m.group(2) or "").strip()
            options = (m.group(3) or "").strip()
            inline = (m.group(4) or "").strip()
            cur = {
                "name": name,
                "return_type": ret_type,
                "options": options,
                "line": i + 1,
                "category": categorize_rule(name),
                "inline": inline,
                "status": "UNVERIFIED",
                "positive_tests": 0,
                "negative_tests": 0,
                "linked_case_ids": [],
            }
            cur_lines = [line]
        elif cur:
            if line.startswith(" ") or line.startswith("\t") or not line.strip():
                if line.strip():
                    cur_lines.append(line)
            else:
                finalize_cur()
                cur = None

    finalize_cur()
    return rules


def link_test_cases(rules: list[dict], cases_file: Path) -> dict:
    rule_map = {r["name"]: r for r in rules}
    if not cases_file.is_file():
        return {"cases_total": 0, "linked_cases": 0}

    cases = json.loads(cases_file.read_text(encoding="utf-8"))
    linked_case_count = 0

    for case in cases:
        cid = case["id"]
        mode = case.get("mode", "positive")
        grules = case.get("grammar_rules", [])
        if not grules and "grammar_rule" in case:
            grules = [case["grammar_rule"]]

        if not grules:
            for rname in rule_map:
                if rname == cid or f"grammar_{rname}" == cid or f"grammar_negative_{rname}" == cid:
                    grules.append(rname)

        if grules:
            linked_case_count += 1
            for rname in grules:
                if rname in rule_map:
                    target_rule = rule_map[rname]
                    if cid not in target_rule["linked_case_ids"]:
                        target_rule["linked_case_ids"].append(cid)
                    if mode == "negative":
                        target_rule["negative_tests"] += 1
                    else:
                        target_rule["positive_tests"] += 1

    return {"cases_total": len(cases), "linked_cases": linked_case_count}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", help="Fetch official tagged grammar over HTTPS")
    p.add_argument("--source", type=Path, help="Use existing grammar file")
    ns = p.parse_args()

    content: bytes | None = None
    if ns.source and ns.source.is_file():
        content = ns.source.read_bytes()
    elif CACHE_FILE.is_file() and not ns.fetch:
        content = CACHE_FILE.read_bytes()
    elif ns.fetch:
        with urllib.request.urlopen(URL, timeout=45) as reply:
            content = reply.read(1_000_000)
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_bytes(content)
    else:
        try:
            with urllib.request.urlopen(URL, timeout=45) as reply:
                content = reply.read(1_000_000)
            CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            CACHE_FILE.write_bytes(content)
        except Exception as e:
            p.error(f"Cannot load grammar and fetch failed: {e}")

    assert content is not None
    text = content.decode("utf-8")
    if not text.startswith("# PEG grammar for Python"):
        raise SystemExit("Unexpected grammar source format")

    rules = parse_grammar(text)
    if len(rules) < 200:
        raise SystemExit(f"Suspiciously few grammar productions: {len(rules)}")

    # Link test cases from manifest
    link_stats = link_test_cases(rules, CASES_FILE)

    categories: dict[str, int] = {}
    total_alternatives = 0
    tested_rules = 0
    positive_only_rules = 0
    negative_only_rules = 0
    both_tested_rules = 0

    for r in rules:
        cat = r["category"]
        categories[cat] = categories.get(cat, 0) + 1
        total_alternatives += r["alternative_count"]
        pos = r["positive_tests"]
        neg = r["negative_tests"]
        if pos > 0 and neg > 0:
            both_tested_rules += 1
            tested_rules += 1
            r["coverage_status"] = "COVERED_POSITIVE_AND_NEGATIVE"
        elif pos > 0:
            positive_only_rules += 1
            tested_rules += 1
            r["coverage_status"] = "COVERED_POSITIVE_ONLY"
        elif neg > 0:
            negative_only_rules += 1
            tested_rules += 1
            r["coverage_status"] = "COVERED_NEGATIVE_ONLY"
        else:
            r["coverage_status"] = "UNTESTED"

    untested_rules = len(rules) - tested_rules
    coverage_pct = round((tested_rules / len(rules)) * 100.0, 2)

    coverage_metrics = {
        "rule_count": len(rules),
        "total_alternatives": total_alternatives,
        "tested_rules_count": tested_rules,
        "untested_rules_count": untested_rules,
        "coverage_percentage": coverage_pct,
        "positive_only_rules": positive_only_rules,
        "negative_only_rules": negative_only_rules,
        "both_tested_rules": both_tested_rules,
        "manifest_cases_total": link_stats["cases_total"],
        "manifest_cases_linked": link_stats["linked_cases"],
    }

    data = {
        "schema": "rudy-python-3152-grammar-inventory-m0-v2",
        "source_tag": "v3.15.2",
        "source_url": URL,
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "rule_count": len(rules),
        "total_alternatives": total_alternatives,
        "coverage_metrics": coverage_metrics,
        "categories": categories,
        "warning": (
            f"Production-level inventory from official pinned PEG grammar. "
            f"Only {tested_rules}/{len(rules)} ({coverage_pct}%) rules have differential coverage. "
            f"Remaining {untested_rules} rules are UNVERIFIED in native Rudy."
        ),
        "rules": rules,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"GRAMMAR_RULES {len(rules)} TOTAL_ALTERNATIVES {total_alternatives} SHA256 {data['source_sha256']}")
    print(f"COVERAGE: {tested_rules}/{len(rules)} rules ({coverage_pct}%) [pos_only={positive_only_rules}, neg_only={negative_only_rules}, both={both_tested_rules}, untested={untested_rules}]")
    print(f"CATEGORIES: {json.dumps(categories)}")
    print(f"INVENTORY {OUT}")


if __name__ == "__main__":
    main()

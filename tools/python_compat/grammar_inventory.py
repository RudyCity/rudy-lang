#!/usr/bin/env python3
"""Inventory CPython 3.15.2 PEG grammar at production-level with full alternatives.

Parses official version-pinned python.gram and records rule productions,
return types, memo annotations, alternatives, and test linkage.
Never claims semantic or parser parity until individually verified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
URL = "https://raw.githubusercontent.com/python/cpython/v3.15.2/Grammar/python.gram"
OUT = ROOT / "docs/python-compat/python-3152-grammar-rule-inventory.json"
CACHE_FILE = ROOT / "docs/python-compat/.cache-python-3.15.2.gram"
CASES_FILE = ROOT / "tests/python_compat/cases.json"

HEADER_RE = re.compile(r"^([a-z][a-z0-9_]*)(?:\[([^\]\n]*)\])?(?:\s*\(([^)\n]*)\))?\s*:(.*)")


def clean_alternative(alt: str) -> str:
    """Strip C semantic actions { ... } and inline comments."""
    text = alt.strip()
    # Remove # comments
    if "#" in text:
        text = re.sub(r"#.*$", "", text).strip()
    # Strip balanced or trailing C action blocks
    depth = 0
    cleaned = []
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
    res = "".join(cleaned).strip()
    # Remove trailing ~ or lookaheads if left orphaned, but keep PEG syntax
    return " ".join(res.split())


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
        # Extract alternatives
        raw_body = "\n".join(cur_lines)
        alts: list[str] = []
        if cur["inline"]:
            inline_parts = [p.strip() for p in cur["inline"].split("|") if p.strip()]
            for ip in inline_parts:
                c = clean_alternative(ip)
                if c:
                    alts.append(c)
        for line in cur_lines[1:]:
            s = line.strip()
            if s.startswith("|"):
                c = clean_alternative(s[1:])
                if c:
                    alts.append(c)
            elif not cur["inline"] and not alts and s and not s.startswith("#"):
                # Single alternative on next line
                c = clean_alternative(s)
                if c:
                    alts.append(c)
        cur["alternatives"] = alts
        cur["alternative_count"] = len(alts)
        # Extract keywords and soft keywords referenced
        keywords = sorted(set(re.findall(r"'([^']+)'", raw_body)))
        soft_keywords = sorted(set(re.findall(r'"([^"]+)"', raw_body)))
        tokens = sorted(set(re.findall(r"\b([A-Z][A-Z0-9_]+)\b", raw_body)))
        cur["keywords"] = keywords
        cur["soft_keywords"] = soft_keywords
        cur["tokens"] = tokens
        cur["raw_production"] = raw_body[:500] + ("..." if len(raw_body) > 500 else "")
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
            }
            cur_lines = [line]
        elif cur:
            # Continue accumulating lines for current rule until next rule or unindented header
            if line.startswith(" ") or line.startswith("\t") or not line.strip():
                if line.strip():
                    cur_lines.append(line)
            else:
                finalize_cur()
                cur = None

    finalize_cur()
    return rules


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
        # Check if we can fetch or if cache exists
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

    # Check case linkages if cases.json exists
    if CASES_FILE.is_file():
        try:
            cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
            for case in cases:
                for rule in rules:
                    if rule["name"] in case.get("source", "") or rule["name"] in case.get("id", ""):
                        if "negative" in case.get("id", "") or "invalid" in case.get("id", ""):
                            rule["negative_tests"] += 1
                        else:
                            rule["positive_tests"] += 1
        except Exception:
            pass

    categories: dict[str, int] = {}
    total_alternatives = 0
    for r in rules:
        cat = r["category"]
        categories[cat] = categories.get(cat, 0) + 1
        total_alternatives += r["alternative_count"]

    data = {
        "schema": "rudy-python-3152-grammar-inventory-m0-v2",
        "source_tag": "v3.15.2",
        "source_url": URL,
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "rule_count": len(rules),
        "total_alternatives": total_alternatives,
        "categories": categories,
        "warning": "Production-level inventory from official pinned PEG grammar; UNVERIFIED in native Rudy",
        "rules": rules,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"GRAMMAR_RULES {len(rules)} TOTAL_ALTERNATIVES {total_alternatives} SHA256 {data['source_sha256']}")
    print(f"CATEGORIES: {json.dumps(categories)}")
    print(f"INVENTORY {OUT}")


if __name__ == "__main__":
    main()

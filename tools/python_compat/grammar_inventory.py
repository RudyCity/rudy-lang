#!/usr/bin/env python3
"""Inventory CPython 3.15.2 PEG rule names from the pinned upstream release tag.

Stores names/digest only; never imports CPython parser code into Rudy.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
URL = "https://raw.githubusercontent.com/python/cpython/v3.15.2/Grammar/python.gram"
OUT = ROOT / "docs/python-compat/python-3152-grammar-rule-inventory.json"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true",
                   help="Fetch official tagged grammar over HTTPS")
    a = p.parse_args()
    if not a.fetch:
        p.error("Explicit --fetch required; inventory cannot be verified offline")
    with urllib.request.urlopen(URL, timeout=45) as reply:
        body = reply.read(400_000)
    source = body.decode("utf-8")
    if not source.startswith("# PEG grammar for Python"):
        raise SystemExit("Unexpected grammar source format")
    lines = source.splitlines()
    pattern = re.compile(r"^([a-z][a-z0-9_]*)"
                         r"(?:\[[^\]\n]*\])?"
                         r"(?:\s*\([^)\n]*\))?\s*:")
    names = sorted(set(m.group(1) for line in lines
                       if (m := pattern.match(line))))
    if len(names) < 100:
        raise SystemExit(f"Suspiciously few grammar productions: {len(names)}")
    data = {"schema": "rudy-python-3152-grammar-inventory-m0-v1",
            "source_tag": "v3.15.2", "source_url": URL,
            "source_sha256": hashlib.sha256(body).hexdigest(),
            "rule_count": len(names),
            "warning": "Rule names inventoried, NOT implemented or tested",
            "rules": [{"name": n, "status": "UNVERIFIED",
                       "positive_tests": 0, "negative_tests": 0} for n in names]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("GRAMMAR_RULES", len(names), "SHA256", data["source_sha256"])
    print("INVENTORY", OUT)

if __name__ == "__main__":
    main()

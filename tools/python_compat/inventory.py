#!/usr/bin/env python3
"""M0 current source inventory: names present do NOT imply Python compatibility."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
def inventory_file(relative: str, pattern: str) -> dict:
    p = ROOT / relative
    if not p.is_file():
        return {"path": relative, "exists": False, "names": []}
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    names = sorted(set(re.findall(pattern, text)))
    return {"path": relative, "exists": True, "names": names,
            "count": len(names),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

def main() -> None:
    lexer = inventory_file("include/rudy/frontend/token.h", r"\b(TOKEN_[A-Z0-9_]+)\b")
    opcodes = inventory_file("include/rudy/core/opcode.h", r"\b(OP_[A-Z0-9_]+)\b")
    builtins = inventory_file("src/stdlib/builtin_core.c",
                              r'defineNativeInTable\s*\(\s*&vm\.globals\s*,\s*"([^"]+)"')
    builtin_sources = sorted(p.name for p in (ROOT / "src/stdlib").glob("builtin*.c"))
    parser_sources = sorted(p.name for p in (ROOT / "src/frontend").glob("*.c"))
    vm_sources = sorted(p.name for p in (ROOT / "src/runtime").glob("vm*.c"))
    data = {
        "schema": "rudy-source-inventory-m0-v1",
        "warning": "Source name presence only, NOT CPython conformance",
        "lexer_tokens": lexer, "bytecode_opcodes": opcodes,
        "registered_global_builtins": builtins,
        "stdlib_source_filenames": builtin_sources,
        "frontend_source_filenames": parser_sources,
        "vm_source_filenames": vm_sources,
        "declarations_not_tested": True
    }
    dest = ROOT / "docs/python-compat/source-inventory.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Inventory saved to {dest}")
    print(f"Lexer tokens {lexer.get('count',0)}; opcodes {opcodes.get('count',0)};"
          f" globals {builtins.get('count',0)}; stdlib source files {len(builtin_sources)}")
if __name__ == "__main__":
    main()

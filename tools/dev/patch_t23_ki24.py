#!/usr/bin/env python3
"""Append KI-24 (byte literal gap, pre-existing) to KNOWN-ISSUES.md."""
import sys

P = "benchmarks/KNOWN-ISSUES.md"

ENTRY = (
    "\n### KI-24 — byte literals compare unequal to strings and report type \"object\" (NEW, OPEN)\n"
    "\n"
    "- Symptom: `b1 = b\"hello world\"; b1 == \"hello world\"` -> False and\n"
    "  `type(b1)` prints `object` (not `bytes`), so the byte-literal section of\n"
    "  `tests/test_suite_syntax_ext.c` (#43) raises \"FAIL: b1 byte literal\" and\n"
    "  that suite cannot finish green. The `to_bytes` / `bit_length` /\n"
    "  `encode` / `decode` checks in the same section all pass.\n"
    "- Note: CPython also returns False for `b\"...\" == \"...\"`, so the\n"
    "  comparison itself may be correct-by-parity; the missing `bytes` type\n"
    "  name and the stale test expectation (written expecting string\n"
    "  coercion) are the real problems. Pre-existing since the byte-literal\n"
    "  landing (17e8b38); NOT a P1-7/P2-2f regression.\n"
    "- Fix direction: register the `bytes` type name for `type()`, then\n"
    "  reconcile test #43 with CPython semantics (`b1 != \"hello world\"` is\n"
    "  True; compare via `b1.decode()` instead), and add the full suite to the\n"
    "  regression gate once green.\n"
)


def main():
    c = open(P, "rb").read().decode("utf-8")
    if "KI-24 — byte literals" in c or "KI-24 \u2014 byte literals" in c:
        print("already applied")
        return
    if not c.endswith("\n"):
        c += "\n"
    crlf = c.count("\r\n") > (c.count("\n") / 2)
    entry = ENTRY.replace("\n", "\r\n") if crlf else ENTRY
    open(P, "wb").write((c + entry).encode("utf-8"))
    print("KI-24 appended")


main()

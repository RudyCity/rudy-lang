#!/usr/bin/env python3
"""Task 28 / KI-24: mark the KNOWN-ISSUES entry FIXED and append the resolution."""
import sys

P = "benchmarks/KNOWN-ISSUES.md"

OLD_HEAD = '### KI-24 \u2014 byte literals compare unequal to strings and report type "object" (NEW, OPEN)'
NEW_HEAD = '### KI-24 \u2014 byte literals compare unequal to strings and report type "object" (FIXED 2026-10-25 \u2014 Task 28)'

RESOLUTION = (
    "- **Resolution (2026-10-25, Task 28):** `type()` now reports `bytes`/\n"
    "  `bytearray` and `len()` accepts both (`builtin_core.c`). A new\n"
    "  `OBJ_BYTES` branch in `callObjectMethod` provides `len`/`length` and\n"
    "  `decode(codec='utf-8')` with strict UTF-8 validation\n"
    "  (`builtin_methods.c`). `str.encode()` now returns real bytes (it was a\n"
    "  no-op stub returning the receiver, so the old encode/decode roundtrip\n"
    "  check was vacuous), and `int.to_bytes()` now returns real bytes (it\n"
    "  built a raw `ObjString`). Test #43 was rewritten to CPython semantics:\n"
    "  `b\"...\" != \"...\"`, decode-based comparison, `type()`/`len()` checks,\n"
    "  and a `to_bytes` little-endian content check. Verified: full suite\n"
    "  219/219 green under ASan+LSan (leaks identical to baseline\n"
    "  586,119B/482); differential fuzz n=100 seed=1000 unchanged vs baseline\n"
    "  (only {1021, 1085}, the KI-9 `//`-unary-minus family). Remaining\n"
    "  known gaps, deliberately out of scope: `str.decode()` is still accepted\n"
    "  as a no-op on strings (kept for compatibility); bytes indexing and\n"
    "  iteration are not implemented.\n"
)


def main():
    raw = open(P, "rb").read().decode("utf-8")
    crlf = raw.count("\r\n") > (raw.count("\n") / 2)
    t = raw.replace("\r\n", "\n") if crlf else raw
    if "FIXED 2026-10-25" in t and "Resolution (2026-10-25, Task 28)" in t:
        print("ALREADY_APPLIED")
        return
    if t.count(OLD_HEAD) != 1:
        print("HEAD_ANCHOR_FAIL count=%d" % t.count(OLD_HEAD))
        sys.exit(1)
    t = t.replace(OLD_HEAD, NEW_HEAD, 1)
    tail = "  regression gate once green.\n"
    idx = t.find(tail)
    if idx < 0:
        print("TAIL_ANCHOR_FAIL")
        sys.exit(1)
    insert_at = idx + len(tail)
    t = t[:insert_at] + RESOLUTION + t[insert_at:]
    if crlf:
        t = t.replace("\n", "\r\n")
    open(P, "wb").write(t.encode("utf-8"))
    print("KI24_MARKED_FIXED")


main()

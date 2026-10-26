#!/usr/bin/env python3
"""T28c / KI-3: docs resolution (unreproducible post memory tranches)."""
import os
import sys


def load(path):
    raw = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    return (raw.replace("\r\n", "\n") if crlf else raw), crlf


def save(path, text, crlf):
    if crlf:
        text = text.replace("\n", "\r\n")
    open(path, "wb").write(text.encode("utf-8"))


def sub(text, old, new, label):
    n = text.count(old)
    if n != 1:
        raise SystemExit("MISS %s: count=%d" % (label, n))
    return text.replace(old, new, 1)


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "."
    p = os.path.join(base, "benchmarks/KNOWN-ISSUES.md")
    text, crlf = load(p)
    if "unreproducible post memory tranches" in text:
        print("ALREADY docs")
        return

    text = sub(text,
               "### KI-3 UPDATE \u2014 the 0%-CPU mystery reproduced organically (still OPEN)",
               "### KI-3 UPDATE \u2014 the 0%-CPU mystery (RESOLVED 2026-10-26 \u2014 P2-10: unreproducible post memory tranches)",
               "ki3:header")
    text = sub(text,
               "- Action: bisect out/fail_s1334.rdy / 1140 / 1300 to a minimal hang repro;\n"
               "  check for a blocking syscall/GC interaction (10 MB flat, 0% CPU).\n",
               "- Action: bisect out/fail_s1334.rdy / 1140 / 1300 to a minimal hang repro;\n"
               "  check for a blocking syscall/GC interaction (10 MB flat, 0% CPU).\n"
               "- RESOLVED (P2-10, 2026-10-26): could not reproduce on the current\n"
               "  build. The organic trigger (v48 doubling to ~141k chars via\n"
               "  `v48 += (v48 * 2).lower()` x4, then a >64KB stdout region) completes\n"
               "  in 1.2 s with exit 0 on every sink tested (file, /dev/null, pipe);\n"
               "  the old fail_s1140/1300/1334 case files no longer exist; two fresh\n"
               "  fuzz campaigns (seed 2000 n100, seed 3000 n60, --timeout 30) ran\n"
               "  160 programs with ZERO timeouts and 100% CPython parity. Diagnosis:\n"
               "  the alive / 0%-CPU / flat-RSS signature matches a Windows heap-lock\n"
               "  deadlock, the classic downstream symptom of the double-free/UAF\n"
               "  class the KI-27 memory tranches eliminated (dictSet:586 x13,\n"
               "  adjustDictCapacity x9, interning, container rooting: T26 71e63d8,\n"
               "  T33 e1c9ed9, T34 238fca9, plus the P2-8 compact dict). KI-3's\n"
               "  separate super-quadratic concat scaling stays PARTIALLY FIXED as\n"
               "  documented above (lazy hashing, P1-7). Kept probe:\n"
               "  benchmarks/repro_p30_ki3_hang_probe.rdy. Observation protocol for\n"
               "  future sessions: run large-output programs with stdout redirected\n"
               "  to a file, never through an interactive tool-capture pipe, before\n"
               "  declaring a hang.\n",
               "ki3:body")
    save(p, text, crlf)
    print("APPLIED docs")
    print("PATCH-DONE")


if __name__ == "__main__":
    main()

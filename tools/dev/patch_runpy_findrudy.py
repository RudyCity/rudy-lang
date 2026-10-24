#!/usr/bin/env python3
"""patch_runpy_findrudy.py - harness fix: prefer the freshly built dev binary.

find_rudy() preferred ROOT/rudy.exe (the author's stable, released binary)
over build/Release/rudy.exe. Every benchmark/gate invocation that did not
pass --rudy explicitly therefore silently measured the STALE root binary:
today's gate run "regressed" string_build +504% purely because it compared
the author's pre-P1-7 binary against a baseline captured with the fixed
build/Release binary. Classic wrong-binary false alarm.

Fix: prefer build/Release/rudy.exe (the artifact under development) first,
fall back to root rudy.exe / rudy / PATH.

Idempotent. Line-ending tolerant (CRLF / LF).
"""
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[2] / "benchmarks" / "run.py"

OLD_DOC = '''    """Locate a working rudy binary; prefer repo-root build over PATH."""'''
NEW_DOC = '''    """Locate a working rudy binary; prefer the freshly built dev binary
    (build/Release) over the repo-root author build and PATH. Measuring the
    stale root binary while a newer build/Release exists silently benchmarks
    the wrong engine and produces false gate alarms."""'''

OLD_LIST = '''    candidates = [
        ROOT / "rudy.exe",
        ROOT / "rudy",
        ROOT / "build" / "Release" / "rudy.exe",
        ROOT / "build" / "rudy.exe",
    ]'''
NEW_LIST = '''    candidates = [
        ROOT / "build" / "Release" / "rudy.exe",
        ROOT / "build" / "rudy.exe",
        ROOT / "rudy.exe",
        ROOT / "rudy",
    ]'''


def apply(text, old, new):
    if new in text:
        return text, "skip"
    if old in text:
        return text.replace(old, new, 1), "ok"
    for a, b in (("\n", "\r\n"),):
        if old.replace(a, b) in text:
            return text.replace(old.replace(a, b), new.replace(a, b), 1), "ok-crlf"
    return text, "MISS"


def main():
    text = TARGET.read_text(encoding="utf-8", errors="replace")
    res = []
    for old, new in ((OLD_DOC, NEW_DOC), (OLD_LIST, NEW_LIST)):
        text, st = apply(text, old, new)
        res.append(st)
    if "MISS" in res:
        print(f"RUNPY: FAILED {res}")
        return 1
    TARGET.write_text(text, encoding="utf-8", newline="")
    print(f"RUNPY: OK {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

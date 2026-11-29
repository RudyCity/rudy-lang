#!/usr/bin/env python3
"""Deprecated location: delegate to the canonical fixture generator.

The generator moved to ``scripts/security/make_fixtures.py`` (REMEDIATION-PLAN.md,
Workstream D) so that every committed fixture -- including the three audit-captured
containers that used to be exempt -- is reproducible from one script.

This shim keeps the previous command working:

    python tests/fixtures/security/generate_fixtures.py
    python tests/fixtures/security/generate_fixtures.py <output-dir>
"""

import os
import runpy
import sys

CANONICAL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))),
    "scripts", "security", "make_fixtures.py")

if __name__ == "__main__":
    argv = [CANONICAL]
    rest = sys.argv[1:]
    if rest and rest[0] in ("--check", "--out"):
        argv += rest
    elif rest:
        argv += ["--out", rest[0]]
    sys.argv = argv
    runpy.run_path(CANONICAL, run_name="__main__")

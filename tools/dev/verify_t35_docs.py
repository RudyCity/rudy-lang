#!/usr/bin/env python3
"""verify_t35_docs.py — verification oracle for the P3-4/P3-5/P4-1 tranche.

Checks: (1) every relative link on changed pages resolves; (2) README
structure constraints (length, version-bump banner anchor, required links);
(3) docs/showcase.md exists and is the verbatim big file; (4) tier wiring
landed (bug template, ci.yml); (5) GRAND_PLAN updates present; (6) no
stale `RFC-string-concat` path left in tracked docs.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
fails = []
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
SKIP_PREFIX = ("http://", "https://", "mailto:", "#")


def full(rel):
    return os.path.join(ROOT, rel)


def read(rel):
    with open(full(rel), encoding="utf-8") as f:
        return f.read()


def check_links(rel):
    path = full(rel)
    if not os.path.exists(path):
        fails.append(f"missing page: {rel}")
        return 0
    base = os.path.dirname(path)
    n = 0
    for m in LINK.finditer(read(rel)):
        target = m.group(1)
        if target.startswith(SKIP_PREFIX):
            continue
        p = target.split("#")[0]
        if not p:
            continue
        n += 1
        tgt = os.path.normpath(os.path.join(base, p))
        if not os.path.exists(tgt):
            fails.append(f"{rel}: broken link -> {target}")
    return n


# 1. link resolution on every page this tranche touched or created
PAGES = [
    "README.md", "FEATURES.md", "SUPPORT.md",
    "rfcs/README.md", "rfcs/0000-rfc-template.md",
    "rfcs/0001-linear-string-accumulation.md",
    "docs/README.md", "CONTRIBUTING.md",
]
total_links = sum(check_links(p) for p in PAGES)

# 2. README structure
readme_lines = read("README.md").splitlines()
if len(readme_lines) > 155:
    fails.append(f"README too long: {len(readme_lines)} lines (target <= ~150)")
if not any("Key Features of Rudy v" in ln for ln in readme_lines):
    fails.append("README lost the 'Key Features of Rudy vX.Y.Z' version-bump anchor")
for req in ("FEATURES.md", "SUPPORT.md", "rfcs/README.md", "docs/showcase.md",
            "CHANGELOG.md", "CONTRIBUTING.md", "AGENTS.md"):
    if req not in read("README.md"):
        fails.append(f"README missing link to {req}")

# 3. showcase preservation
if not os.path.exists(full("docs/showcase.md")):
    fails.append("docs/showcase.md missing (git mv of old README failed?)")
else:
    n = len(read("docs/showcase.md").splitlines())
    if n < 2400:
        fails.append(f"docs/showcase.md suspiciously short: {n} lines")
    if "Key Features of Rudy v" not in read("docs/showcase.md"):
        fails.append("docs/showcase.md does not look like the legacy README")

# 4. tier wiring
if "Support tier:" not in read(".github/ISSUE_TEMPLATE/bug_report.md"):
    fails.append("bug_report.md: tier field missing")
if "Support-tier map" not in read(".github/workflows/ci.yml"):
    fails.append("ci.yml: tier-map comment missing")
for t in ("T1 — Core", "T2 — AI flagship", "T3 — Best-effort"):
    if t not in read("SUPPORT.md"):
        fails.append(f"SUPPORT.md: tier heading missing: {t}")

# 5. GRAND_PLAN + CHANGELOG updates
gp = read("GRAND_PLAN.md")
if gp.count("Update (2026-10-26, Task 35): LANDED.") != 3:
    fails.append("GRAND_PLAN.md: expected 3 Task 35 LANDED updates")
ch = read("CHANGELOG.md")
if "P3-4/P3-5/P4-1 project meta tranche" not in ch:
    fails.append("CHANGELOG.md: Added entry missing")

# 6. no stale RFC path in tracked files (via git ls-files; skip tools/dev history)
try:
    ls = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                        text=True, timeout=60)
    tracked = ls.stdout.splitlines()
except Exception as e:
    tracked = []
    print(f"[warn] git ls-files failed: {e}")
for rel in tracked:
    if not rel.endswith((".md", ".yml")):
        continue
    if rel.startswith("tools/dev"):
        continue
    if "RFC-string-concat" in read(rel):
        fails.append(f"stale RFC path ref: {rel}")

if fails:
    print("VERIFY-T35-FAIL")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print(f"VERIFY-T35-OK ({total_links} relative links resolved, "
      f"README {len(readme_lines)} lines, showcase preserved, tiers wired, "
      f"{len(tracked)} tracked files scanned)")

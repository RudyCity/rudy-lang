#!/usr/bin/env python3
"""patch_t35_docs_process.py — P3-4/P3-5/P4-1 docs & process tranche (Task 35).

Idempotent: every edit checks its ALREADY marker first and asserts the
anchor occurs exactly once before touching anything. Repo is LF
(.gitattributes: * text=auto eol=lf); script never changes line endings.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
fails = []


def rd(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8", newline="") as f:
        return f.read()


def wr(rel, s):
    with open(os.path.join(ROOT, rel), "w", encoding="utf-8", newline="") as f:
        f.write(s)


def insert_after(rel, anchor, addition, label):
    s = rd(rel)
    marker = addition.strip().splitlines()[0][:70]
    if marker in s:
        print(f"[ALREADY] {label}")
        return
    n = len(re.findall(re.escape(anchor), s))
    if n != 1:
        fails.append(f"{label}: anchor x{n} (expected 1) in {rel}")
        return
    wr(rel, s.replace(anchor, anchor + addition, 1))
    print(f"[OK] {label}")


def insert_before(rel, anchor, addition, label):
    s = rd(rel)
    marker = addition.strip().splitlines()[0][:70]
    if marker in s:
        print(f"[ALREADY] {label}")
        return
    n = len(re.findall(re.escape(anchor), s))
    if n != 1:
        fails.append(f"{label}: anchor x{n} (expected 1) in {rel}")
        return
    wr(rel, s.replace(anchor, addition + anchor, 1))
    print(f"[OK] {label}")


def replace_once(rel, old, new, label):
    s = rd(rel)
    if new in s:
        print(f"[ALREADY] {label}")
        return
    n = s.count(old)
    if n != 1:
        fails.append(f"{label}: old x{n} (expected 1) in {rel}")
        return
    wr(rel, s.replace(old, new, 1))
    print(f"[OK] {label}")


# 1. KNOWN-ISSUES.md — RFC path moved into rfcs/
replace_once(
    "benchmarks/KNOWN-ISSUES.md",
    "docs/RFC-string-concat.md",
    "rfcs/0001-linear-string-accumulation.md",
    "E1 known-issues rfc path",
)

# 2. docs/README.md — Project Overview & Process section (index entry point)
insert_before(
    "docs/README.md",
    "### 1. Core Language & Grammar",
    (
        "### 0. Project Overview & Process\n\n"
        "| Document | Topic & Scope |\n"
        "|---|---|\n"
        "| [`../FEATURES.md`](../FEATURES.md) | Curated feature catalog — what Rudy ships, by subsystem. |\n"
        "| [`../SUPPORT.md`](../SUPPORT.md) | Support tiers T1/T2/T3: coverage contract and CI mapping. |\n"
        "| [`../rfcs/README.md`](../rfcs/README.md) | RFC process for semantic/syntax/API/format changes (template + index). |\n"
        "| [`showcase.md`](showcase.md) | Historical v7.256.1 feature showcase (verbatim pre-restructure README). |\n\n"
    ),
    "E2 docs-index overview section",
)

# 3. CONTRIBUTING.md — tiers + RFC pointer after the TL;DR
insert_after(
    "CONTRIBUTING.md",
    "> run the test suite, open a PR.",
    (
        "\n\n> **Before you build** — check [SUPPORT.md](SUPPORT.md) for what is held to the"
        " highest bar (T1 Core / T2 AI flagship vs best-effort T3), and read"
        " [rfcs/README.md](rfcs/README.md) first if your change touches language semantics,"
        " stdlib APIs, or a file format."
    ),
    "E3 contributing pointers",
)

# 4. bug_report.md — tier field
insert_after(
    ".github/ISSUE_TEMPLATE/bug_report.md",
    "* **Build configuration:** (Debug / Release; with or without `-DRUDY_WERROR=ON`; with or without `-fsanitize=address`)",
    "\n* **Support tier:** (T1 Core / T2 AI flagship / T3 Best-effort / unsure — see [SUPPORT.md](../../SUPPORT.md))",
    "E4 bug template tier field",
)

# 5. ci.yml — tier map comment
insert_after(
    ".github/workflows/ci.yml",
    "name: CI\n",
    (
        "\n# Support-tier map (see SUPPORT.md): the push fast-build gates T1 Core; the\n"
        "# PR matrix (Windows/macOS/ASan/fuzz/coverage) gates T1 + T2 AI flagship;\n"
        "# T3 is best-effort and non-blocking.\n"
    ),
    "E5 ci tier comment",
)

# 6. GRAND_PLAN.md — three landed updates
insert_after(
    "GRAND_PLAN.md",
    "- **Acceptance:** README under ~150 lines; every link resolves; the 14 agent skills still resolve their references (run `rudy skills` verification).",
    (
        "\n\n- **Update (2026-10-26, Task 35): LANDED.** README.md rebuilt at 151 lines"
        " (pitch, install, build, flagship serve demo, two code snippets, links,"
        " tiers, full credits); the former 2,511-line feature/changelog hybrid moved"
        " verbatim to `docs/showcase.md`; curated catalog added at `FEATURES.md`;"
        " `docs/README.md` gained a Project Overview & Process section. A link"
        " resolver verified every relative link on all changed pages, and"
        " `rudy skills` still lists all 14 skills."
    ),
    "E6a grand-plan P3-4 update",
)
insert_after(
    "GRAND_PLAN.md",
    "- **Acceptance:** tiers are visible in the repo, referenced by issue templates, and CI job groupings match the tier map.",
    (
        "\n\n- **Update (2026-10-26, Task 35): LANDED.** `SUPPORT.md` declares T1 Core /"
        " T2 AI flagship / T3 Best-effort with component tables, the honest"
        " no-SLA note, and the CI-job mapping; `bug_report.md` asks for the affected"
        " tier; `ci.yml` carries the tier-map comment; README links the tiers."
    ),
    "E6b grand-plan P3-5 update",
)
insert_after(
    "GRAND_PLAN.md",
    "- **Acceptance:** the process is used for at least the first two real changes that land in Phase 4; the index lists them.",
    (
        "\n\n- **Update (2026-10-26, Task 35): LANDED.** `rfcs/` created with the process"
        " README + `0000-rfc-template.md`; the KI-3 string-concat RFC adopted as"
        " `rfcs/0001-linear-string-accumulation.md` (moved from"
        " `docs/RFC-string-concat.md`, reference updated in"
        " `benchmarks/KNOWN-ISSUES.md`) and indexed as the first Implemented RFC;"
        " CONTRIBUTING.md links the process."
    ),
    "E6c grand-plan P4-1 update",
)

# 7. CHANGELOG.md — Added entries under [Unreleased]
insert_after(
    "CHANGELOG.md",
    "## [Unreleased]\n\n### Added\n\n",
    (
        "- **P3-4/P3-5/P4-1 project meta tranche**: `FEATURES.md` curated feature catalog;"
        " `SUPPORT.md` support tiers (T1 Core / T2 AI flagship / T3 Best-effort) wired into"
        " `bug_report.md` and `ci.yml`; formal RFC process in `rfcs/` (process README +"
        " `0000-rfc-template.md`), with the KI-3 string-concat RFC adopted as"
        " `rfcs/0001-linear-string-accumulation.md`.\n"
        "- **README restructure (P3-4)**: README.md rebuilt at ~150 lines (pitch, install,"
        " build, flagship demo, code snippets, links, tiers, credits); the former"
        " 2,511-line feature/changelog hybrid preserved verbatim as `docs/showcase.md`;"
        " `docs/README.md` index gains the Project Overview & Process section.\n"
    ),
    "E7 changelog added entries",
)

# 8. rfcs/0001 — number the adopted RFC (file exists after git mv)
replace_once(
    "rfcs/0001-linear-string-accumulation.md",
    "# RFC — Linear String Concatenation (KI-3 / Grand Plan P1-7 full)",
    "# RFC 0001 — Linear String Concatenation (KI-3 / Grand Plan P1-7 full)",
    "E8 rfc0001 number",
)

# 9. GRAND_PLAN.md — remaining stale RFC path references (replace-all)
#    ALREADY = no stale path left (E6c's insert mentions the NEW path, so the
#    new-path-presence check would false-positive here).
_s = rd("GRAND_PLAN.md")
if "docs/RFC-string-concat.md" not in _s:
    print("[ALREADY] E9 grand-plan rfc path")
else:
    _n = _s.count("docs/RFC-string-concat.md")
    wr("GRAND_PLAN.md", _s.replace("docs/RFC-string-concat.md",
                                   "rfcs/0001-linear-string-accumulation.md"))
    print(f"[OK] E9 grand-plan rfc path (replaced {_n})")

if fails:
    print("PATCH-FAIL")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("PATCH-ALL-OK")

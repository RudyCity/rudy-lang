#!/usr/bin/env python3
"""patch_t38_p4_3.py - P4-3 security posture tranche (Task 38).

Idempotent, CRLF-aware patcher (engine identical to patch_t37_docs.py).
The new files (SECURITY.md, tests/test_suite_rmdl_noexec.c) are written
separately; this patch wires the suite and touches workflows/docs.

    python patch_t38_p4_3.py apply
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = REPO_ROOT
if len(sys.argv) > 2 and sys.argv[2] == "fixture":
    BASE = sys.argv[3] if len(sys.argv) > 3 else BASE
APPLY = len(sys.argv) > 1 and sys.argv[1] == "apply"

T38 = "P4-3 (Task 38)"

EDITS = [
    # 1. test_suites.h: declaration
    ("tests/test_suites.h", "after",
     "void testAiRmdlMmapSuite(void);\n",
     "void testRmdlNoExecSuite(void); /* " + T38 + ": .rmdl data-not-code contract */\n"),

    # 2. test_runner.c: registration
    ("tests/test_runner.c", "after",
     "    {\"testAiRmdlMmapSuite\", testAiRmdlMmapSuite},\n",
     "    {\"testRmdlNoExecSuite\", testRmdlNoExecSuite}, /* " + T38 + " */\n"),

    # 3. CMakeLists.txt: source list
    ("CMakeLists.txt", "after",
     "    tests/test_suite_ai_rmdl_mmap.c\n",
     "    tests/test_suite_rmdl_noexec.c /* " + T38 + " */\n"),

    # 4. release.yml: checksum manifest excludes itself + self-verifies
    (".github/workflows/release.yml", "replace",
     "          sha256sum * > SHA256SUMS.txt\n",
     "          # " + T38 + " hash-first: exclude the manifest from its own hash\n"
     "          sha256sum $(ls | grep -v '^SHA256SUMS.txt$') > SHA256SUMS.txt\n"
     "          sha256sum -c SHA256SUMS.txt\n"),

    # 5. fuzz.yml: structural libFuzzer job alongside the differential one
    (".github/workflows/fuzz.yml", "after",
     "          git push\n",
     "\n"
     "  compile-fuzzer:\n"
     "    name: Structural libFuzzer campaign (compiler)\n"
     "    runs-on: ubuntu-latest\n"
     "    timeout-minutes: 20\n"
     "    steps:\n"
     "      - name: Checkout\n"
     "        uses: actions/checkout@v4\n"
     "\n"
     "      - name: Install build deps\n"
     "        run: |\n"
     "          sudo apt-get update\n"
     "          sudo apt-get install -y clang\n"
     "\n"
     "      - name: Build fuzz targets\n"
     "        run: ./fuzz/build.sh\n"
     "\n"
     "      - name: Run compiler fuzzer (bounded campaign)\n"
     "        run: ./fuzz/build.sh run 120\n"
     "\n"
     "      - name: Upload crash artifacts\n"
     "        if: always()\n"
     "        uses: actions/upload-artifact@v4\n"
     "        with:\n"
     "          name: compile-fuzzer-artifacts\n"
     "          path: |\n"
     "            crash-*\n"
     "            leak-*\n"
     "            fuzz/build/crash-*\n"
     "          if-no-files-found: ignore\n"
     "          retention-days: 30\n"),

    # 6. docs/README.md: index SECURITY.md
    ("docs/README.md", "after",
     "| [`../SUPPORT.md`](../SUPPORT.md) | Support tiers T1/T2/T3: coverage contract and CI mapping. |\n",
     "| [`../SECURITY.md`](../SECURITY.md) | Security policy: disclosure channels, response targets, JIT W^X guarantee, `.rmdl` threat model, artifact verification. |\n"),

    # 7. CHANGELOG.md: Added bullet
    ("CHANGELOG.md", "before",
     "- **KI-28 closed — `def`/`class`/`lambda` closures carry their declaration line (Task 37)**:",
     "- **P4-3: Security posture tranche (Task 38)**: `SECURITY.md` (new) publishes the policy — support-tier security mapping (T1/T2/T3), private disclosure channels (GitHub Security Advisories + maintainer contact), response targets (48 h ack / 7 d triage / 30 d fix for remote T1–T2 / 90 d default coordinated disclosure), the trusted-boundary statement (running a script is code execution; `.rmdl` files are data), the JIT W^X guarantee (RW → RX narrowing, page-tracked, `--no-jit` kill-switch), the model-loader threat model, and hash-first artifact verification (minisign follow-up documented). `fuzz.yml` gains a nightly structural libFuzzer job for the compiler target next to the existing differential campaign; `release.yml`'s checksum manifest now excludes itself and self-verifies. New `tests/test_suite_rmdl_noexec.c` pins the loader-never-executes contract with seven hostile-model probe classes (suite 220 → 221); the HTTP request-parser fuzz target stays roadmap (socket-bound parser needs a pure parse seam first).\n"),

    # 8. GRAND_PLAN.md: P4-3 update line
    ("GRAND_PLAN.md", "after",
     "- **Acceptance:** policy published; signed artifacts for the Phase 4 release; loader-never-executes test exists.\n",
     "- **Update (2026-10-27, Task 38): LANDED.** `SECURITY.md` published (tiers, private disclosure, 48h/7d/30d/90d response targets, trusted-boundary statement, JIT W^X guarantee, `.rmdl` data-not-code threat model, hash-first artifact verification with the minisign follow-up documented). The nightly differential cadence (P1-5) already lived in `fuzz.yml`; it gained a structural libFuzzer job for the compiler target, and the release workflow's checksum manifest excludes itself and self-verifies. The `.rmdl` loader-never-executes contract is pinned by `tests/test_suite_rmdl_noexec.c` (suite 220 -> 221). HTTP request-parser fuzz target remains roadmap (socket-bound parser needs a pure parse seam first).\n"),
]


def read(path):
    with open(path, "rb") as f:
        raw = f.read()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8-sig") if raw.startswith(b"\xef\xbb\xbf") else raw.decode("utf-8")
    if crlf:
        text = text.replace("\r\n", "\n")
    return text, crlf, raw.startswith(b"\xef\xbb\xbf")


def write(path, text, crlf, bom):
    data = text.replace("\n", "\r\n") if crlf else text
    raw = data.encode("utf-8")
    if bom:
        raw = b"\xef\xbb\xbf" + raw
    with open(path, "wb") as f:
        f.write(raw)


def main():
    results = []
    for rel, kind, marker, payload in EDITS:
        path = os.path.join(BASE, rel.replace("/", os.sep))
        text, crlf, bom = read(path)
        if payload in text:
            results.append((rel, kind, "ALREADY"))
            continue
        count = text.count(marker)
        if count == 0:
            results.append((rel, kind, "MISS (marker not found)"))
            continue
        if count > 1:
            results.append((rel, kind, "AMBIGUOUS (marker x%d)" % count))
            continue
        if not APPLY:
            results.append((rel, kind, "OK(dry)"))
            continue
        if kind == "after":
            text = text.replace(marker, marker + payload, 1)
        elif kind == "before":
            text = text.replace(marker, payload + marker, 1)
        else:
            text = text.replace(marker, payload, 1)
        write(path, text, crlf, bom)
        results.append((rel, kind, "OK"))

    for rel, kind, status in results:
        print("  [%-14s] %s (%s)" % (status, rel, kind))
    bad = [r for r in results if "MISS" in r[2] or "AMBIGUOUS" in r[2]]
    print("PATCH-T38 %s (%d applied/already, mode=%s)" % (
        "FAIL " + str(len(bad)) if bad else "OK",
        len(results) - len(bad), "apply" if APPLY else "dry-run"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

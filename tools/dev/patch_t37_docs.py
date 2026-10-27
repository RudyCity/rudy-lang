#!/usr/bin/env python3
"""patch_t37_docs.py - KI-28 tranche (Task 37): docs + issue-tracker edits.

Idempotent, CRLF-aware patcher (same engine as patch_t37_ki28.py).

    python patch_t37_docs.py apply
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = REPO_ROOT
if len(sys.argv) > 2 and sys.argv[2] == "fixture":
    BASE = sys.argv[3] if len(sys.argv) > 3 else BASE
APPLY = len(sys.argv) > 1 and sys.argv[1] == "apply"

EDITS = [
    # 1. KNOWN-ISSUES.md: KI-28 heading OPEN -> FIXED
    ("benchmarks/KNOWN-ISSUES.md", "replace",
     "## KI-28 — compiler attributes `def` statements to the line after their body — **OPEN** (found by P3-3/DAP)",
     "## KI-28 — compiler attributes `def` statements to the line after their body — **FIXED** (Task 37)"),

    # 2. KNOWN-ISSUES.md: defect bullet past tense
    ("benchmarks/KNOWN-ISSUES.md", "replace",
     "shows the module chunk's `OP_CLOSURE <f>` tagged line 3 (the next statement's line), not line 1: the def-statement emit happens after the nested function body was compiled, so the parser's current token has advanced. Consequences: breakpoints on the `def` line bind to the following statement's chunk position, DAP stack frames inside module code report the shifted line, and error positions for hoisted definitions are offset.",
     "showed the module chunk's `OP_CLOSURE <f>` tagged line 3 (the next statement's line), not line 1: the def-statement emit happens after the nested function body was compiled, so the parser's current token had advanced. Consequences: breakpoints on the `def` line bound to the following statement's chunk position, DAP stack frames inside module code reported the shifted line, and error positions for hoisted definitions were offset."),

    # 3. KNOWN-ISSUES.md: repro bullet past tense
    ("benchmarks/KNOWN-ISSUES.md", "replace",
     "- Repro: `rudy --disassemble _probe.rdy` on the 4-line file above; also visible in `rudy dap --selftest` (first STEP_IN stop is line 3, documented in docs/debugger.md).",
     "- Repro: `rudy --disassemble _probe.rdy` on the 4-line file above (first STEP_IN stop was line 3, documented in docs/debugger.md)."),

    # 4. KNOWN-ISSUES.md: fix-plan bullet -> fix description
    ("benchmarks/KNOWN-ISSUES.md", "replace",
     "- Fix belongs in the declaration compiler: capture the `def`/`class` keyword token's line before descending into the body and pass it to the closure-emit. Deferred from Task 36 to keep the debugger tranche VM-only; touches compiler_decl.c and re-baselines every line-number expectation (suite + repros must be re-verified).",
     "- Fix (Task 37): explicit-line emit variants `emitByteAtLine` / `emitConstOpAtLine` (compiler_core.c, declared in compiler_internal.h; writeChunk keeps one line int per byte so out-of-order lines are safe). `function()` and `lambdaExpression()` capture the def/lambda keyword line at entry (parser.previous is the name/keyword token on every call path) and stamp `OP_CLOSURE` + its upvalue bytes with it; the three class-body method paths and the kept `method()` helper stamp `OP_METHOD` with the method-name line. `OP_CLASS` was already emitted before the class body (correct). `OP_DEFINE_GLOBAL` after a def keeps the natural post-body line, so call-line arrival timing is unchanged. DAP selftest t5 first STEP_IN stop re-baselined 3 -> 1. Verify oracle: `python tools/dev/verify_t37_ki28.py` (def/method/lambda disasm probes)."),

    # 5. docs/debugger.md: limitations bullet rewritten
    ("docs/debugger.md", "replace",
     "- **`def` statements are attributed to the line following their body** by\n"
     "  the compiler (see KNOWN-ISSUES KI-28), so a breakpoint set exactly on the\n"
     "  `def` line binds to whatever the chunk attributes there; put breakpoints\n"
     "  on executable body lines instead.",
     "- Since the KI-28 fix (Task 37) `def`/`lambda` statements carry their own\n"
     "  source line: the closure emit is stamped with the def-site line, so a\n"
     "  breakpoint set on the `def` line stops when the definition executes.\n"
     "  `OP_DEFINE_GLOBAL` after the def keeps the natural post-body line, so\n"
     "  breakpoints on a call line bind exactly as before."),

    # 6. CHANGELOG.md: Fixed bullet
    ("CHANGELOG.md", "before",
     "- **KI-3 closed — string accumulation is linear (cons-strings, P1-7 full, P2-12)**:",
     "- **KI-28 closed — `def`/`class`/`lambda` closures carry their declaration line (Task 37)**: the declaration compilers finished emitting `OP_CLOSURE`/`OP_METHOD` only after the nested body was compiled, so the chunk stamped the closure with the line *past* the body — breakpoints on a `def` line bound to the next statement and DAP step stops reported the shifted line. New explicit-line emit variants (`emitByteAtLine`/`emitConstOpAtLine`) let `function()` and `lambdaExpression()` stamp `OP_CLOSURE` (+ upvalue bytes) with the def/lambda keyword line captured at entry, and the class-body method paths stamp `OP_METHOD` with the method-name line (`OP_CLASS` was already emitted pre-body; `OP_DEFINE_GLOBAL` after a def keeps the natural post-body line so call-line arrival timing is untouched). Re-baselined `rudy dap --selftest` t5 first STEP_IN stop 3 -> 1; gates re-verified: `tools/dev/dap_session_test.py` 18/18, suite 220/220, P23/P27/P28/P29 + `benchmarks/repro_p36_lsp_dap.rdy` 20/20, fuzz parity 90/90; verify oracle `tools/dev/verify_t37_ki28.py`.\n"),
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
    print("PATCH-T37-DOCS %s (%d applied/already, mode=%s)" % (
        "FAIL " + str(len(bad)) if bad else "OK",
        len(results) - len(bad), "apply" if APPLY else "dry-run"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

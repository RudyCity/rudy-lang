#!/usr/bin/env python3
"""patch_t36_docs.py - P3-3 (Task 36) docs tranche: GRAND_PLAN LANDED block,
CHANGELOG Added entry, KNOWN-ISSUES KI-28. Idempotent + CRLF-aware.
Usage: patch_t36_docs.py [apply]  (no arg = dry-run)
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = REPO_ROOT
APPLY = len(sys.argv) > 1 and sys.argv[1] == "apply"

GRAND_PLAN_AFTER = (
    "- **Acceptance:** extension installs from VSIX; breakpoint debugging of "
    "`examples/27_asyncio_coroutines.rdy` works end-to-end; LSP diagnostics "
    "fire on the fuzzer's historical crash classes before runtime.\n")

GRAND_PLAN_PAYLOAD = (
    "\n- **Update (2026-10-26, Task 36): LANDED.** `rudy lsp` is a real LSP "
    "server (stdio JSON-RPC, full-text sync, publishDiagnostics via the "
    "compile-only diagnostic collector, hover/completion over verified "
    "builtin + module catalogs, in-file go-to-definition; `rudy lsp "
    "--selftest` pins 27 checks). `rudy dap` is a DAP adapter mapped onto a "
    "new `vmDebugHook` in the dispatch loop (`vm.isDebugging` guard, zero "
    "off-state overhead): line breakpoints with arrival semantics, "
    "continue/next/stepIn/stepOut, stackTrace, Locals/Globals scopes, "
    "evaluate (globals), and debuggee-stdout forwarding as `output` events; "
    "`rudy dap --selftest` pins 10 checks and "
    "`tools/dev/dap_session_test.py` proves the example-27 breakpoint "
    "session end-to-end (18 checks). `editors/vscode/` gained the "
    "zero-dependency LSP client + DAP bridge (`extension.js`, "
    "`debugAdapter.js`) and `tools/dev/make_vsix.py` packages a verified "
    "VSIX (13 checks). KNOWN-ISSUES gained KI-28 (compiler attributes `def` "
    "statements to the line after their body). Gates: suite 220/220, "
    "P23/P27/P28/P29 + P36 repros green, CPython differential fuzz parity "
    "90/90 (new `tools/dev/fuzz_parity_p36.py`).\n")

CHANGELOG_AFTER = "- **P3-1: Trace JIT for hot bytecode loops (tier 2)**"
CHANGELOG_ANCHOR_END = "tests/test_suite_trace_jit.c` covers parity, guard-miss, div-zero side-exit, rejected-trace and kill-switch paths (green under ASan and under live-JIT builds).\n"

CHANGELOG_PAYLOAD = (
    "- **P3-3: LSP server, DAP debugger and VS Code client (Task 36)**: "
    "`rudy lsp` implements the LSP base protocol over stdio (shared "
    "Content-Length framing + minimal JSON core with the DAP) with full-text "
    "sync, compile-only publishDiagnostics (diagnostic collector), hover, "
    "completion (real builtin/module catalogs incl. verified `.` members) "
    "and in-file go-to-definition; `import lsp` gained a silent `check()`. "
    "`rudy dap <script.rdy>` is a Debug Adapter Protocol server driven by a "
    "new `vmDebugHook` in the interpreter dispatch loop: line breakpoints "
    "(arrival semantics), continue/next/stepIn/stepOut, stackTrace, "
    "Locals/Globals scopes, globals `evaluate`, and the debuggee's stdout "
    "forwarded as `output` events through a duplicated-handle split so "
    "program output can never corrupt the protocol stream. `editors/vscode/` "
    "gained a zero-dependency LSP client + DAP bridge and `tools/dev/"
    "make_vsix.py` packages a structure-verified VSIX. Gates: `rudy lsp "
    "--selftest` 27/27, `rudy dap --selftest` 10/10, "
    "`tools/dev/dap_session_test.py` 18/18 end-to-end on "
    "`examples/27_asyncio_coroutines.rdy`, VSIX 13/13, suite 220/220, "
    "P23/P27/P28/P29 + new `benchmarks/repro_p36_lsp_dap.rdy` (20/20), "
    "CPython differential fuzz parity 90/90 (`tools/dev/fuzz_parity_p36.py`).\n")

KI_TAIL_AFTER = "since become the KI-16 regression input.\n"

KI28_PAYLOAD = (
    "\n## KI-28 — compiler attributes `def` statements to the line after "
    "their body — **OPEN** (found by P3-3/DAP)\n"
    "\n"
    "- Disassembling `def f():\\n    return 5\\nx = f()\\nprint(x)\\n` shows "
    "the module chunk's `OP_CLOSURE <f>` tagged line 3 (the next statement's "
    "line), not line 1: the def-statement emit happens after the nested "
    "function body was compiled, so the parser's current token has advanced. "
    "Consequences: breakpoints on the `def` line bind to the following "
    "statement's chunk position, DAP stack frames inside module code report "
    "the shifted line, and error positions for hoisted definitions are "
    "offset.\n"
    "- Repro: `rudy --disassemble _probe.rdy` on the 4-line file above; "
    "also visible in `rudy dap --selftest` (first STEP_IN stop is line 3, "
    "documented in docs/debugger.md).\n"
    "- Fix belongs in the declaration compiler: capture the `def`/`class` "
    "keyword token's line before descending into the body and pass it to the "
    "closure-emit. Deferred from Task 36 to keep the debugger tranche "
    "VM-only; touches compiler_decl.c and re-baselines every line-number "
    "expectation (suite + repros must be re-verified).\n")

EDITS = [
    ("GRAND_PLAN.md", GRAND_PLAN_AFTER, GRAND_PLAN_PAYLOAD),
    ("CHANGELOG.md", CHANGELOG_ANCHOR_END, CHANGELOG_PAYLOAD),
    ("benchmarks/KNOWN-ISSUES.md", KI_TAIL_AFTER, KI28_PAYLOAD),
]


def read(path):
    with open(path, "rb") as f:
        raw = f.read()
    crlf = b"\r\n" in raw
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig") if bom else raw.decode("utf-8")
    if crlf:
        text = text.replace("\r\n", "\n")
    return text, crlf, bom


def write(path, text, crlf, bom):
    data = text.replace("\n", "\r\n") if crlf else text
    raw = data.encode("utf-8")
    if bom:
        raw = b"\xef\xbb\xbf" + raw
    with open(path, "wb") as f:
        f.write(raw)


def main():
    bad = 0
    for rel, marker, payload in EDITS:
        path = os.path.join(BASE, rel.replace("/", os.sep))
        text, crlf, bom = read(path)
        if payload in text:
            print(f"  [ALREADY] {rel}")
            continue
        count = text.count(marker)
        if count != 1:
            print(f"  [MISS x{count}] {rel}")
            bad += 1
            continue
        if APPLY:
            write(path, text.replace(marker, marker + payload, 1), crlf, bom)
            print(f"  [OK] {rel}")
        else:
            print(f"  [OK(dry)] {rel}")
    print(f"PATCH-T36-DOCS {'FAIL' if bad else 'OK'} (mode="
          f"{'apply' if APPLY else 'dry-run'})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

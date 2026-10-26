#!/usr/bin/env python3
"""patch_t36_lsp_dap.py - P3-3 tranche (Task 36): LSP + DAP + VS Code client.

Idempotent, CRLF-aware patcher for the SMALL edits to existing files. The
new files (lsp_server.c rewrite, dap_server.c, headers, extension files)
are written separately. Fixture-test first:

    python patch_t36_lsp_dap.py fixture   # local copy tree, RUN1/RUN2
    python patch_t36_lsp_dap.py apply     # real repo
"""

import os
import sys

# repo root = two levels above tools/dev/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = REPO_ROOT
if len(sys.argv) > 2 and sys.argv[2] == "fixture":
    BASE = sys.argv[3] if len(sys.argv) > 3 else BASE
APPLY = len(sys.argv) > 1 and sys.argv[1] == "apply"

# Edit = (relative path, kind, marker, payload)
#   kind "after":    insert payload after the marker line (exactly once)
#   kind "replace":  replace marker with payload (exactly once)
# Marker uniqueness is asserted before any write; "ALREADY" in payload or a
# dedicated already-marker makes reruns no-ops.

VMH_FIELDS_ALREADY = "P3-3 (Task 36): debugger attach state"

EDITS = [
    # 1. vm.h: debugger fields in the VM struct
    ("include/rudy/runtime/vm.h", "after",
     "    bool isRepl;\n    bool isProfiling;\n",
     "    /* " + VMH_FIELDS_ALREADY + ". isDebugging gates the\n"
     "     * per-instruction debug dispatch in run(); dbgState is opaque and\n"
     "     * owned by the DAP adapter (dap_server.c). */\n"
     "    bool isDebugging;\n"
     "    void* dbgState;\n"),

    # 2. vm.h: vmDebugHook declaration
    ("include/rudy/runtime/vm.h", "after",
     "InterpretResult run(void);\n",
     "void vmDebugHook(CallFrame* frame); /* P3-3 (Task 36): DAP suspend/resume */\n"),

    # 3. vm.c: hook in the dispatch loop
    ("src/runtime/vm.c", "after",
     "        if (UNLIKELY(g_jitRecorderState != 0)) jitRecordHook(frame);\n",
     "        if (UNLIKELY(vm.isDebugging)) vmDebugHook(frame); /* P3-3 (Task 36): DAP hook */\n"),

    # 4. vm_core.c: init the new fields
    ("src/runtime/vm_core.c", "after",
     "    vm.isProfiling = false;\n",
     "    vm.isDebugging = false; /* P3-3 (Task 36) */\n"
     "    vm.dbgState = NULL;\n"),

    # 5. diagnostic.h: collector API
    ("include/rudy/core/diagnostic.h", "after",
     "void diagnosticReportRuntimeError(const char* rawMsg, Value exVal);\n",
     "\n"
     "/* P3-3 (Task 36): compile-error collector for the tooling servers.\n"
     " * While active, diagnosticReportCompileError captures structured\n"
     " * (line, col, message) tuples instead of rendering to stderr. Not\n"
     " * reentrant; one capture window at a time. */\n"
     "void diagnosticCollectorBegin(void);\n"
     "void diagnosticCollectorEnd(void);\n"
     "int  diagnosticCollectorCount(void);\n"
     "bool diagnosticCollectorGet(int index, int* line, int* col,\n"
     "                            char* msgBuf, size_t msgCap);\n"),

    # 6. diagnostic.c: early capture inside diagnosticReportCompileError
    ("src/core/diagnostic.c", "after",
     "                                  const char* tokenStr, int tokenLen, const char* rawMsg) {\n    diagnosticInit();\n",
     "    /* P3-3 (Task 36): when the tooling collector is active, capture\n"
     "     * the structured error instead of rendering it to stderr. */\n"
     "    if (diagCollectorActive()) {\n"
     "        diagCollectorAppend(line, col, rawMsg);\n"
     "        return;\n"
     "    }\n"),

    # 7. diagnostic.c: collector implementation before the report function
    ("src/core/diagnostic.c", "before",
     "void diagnosticReportCompileError(const char* file, int line, int col,",
     "/* ---- P3-3 (Task 36): compile-error collector --------------------- */\n"
     "#define DIAG_COLLECT_MAX 64\n"
     "typedef struct { int line; int col; char* msg; } DiagCollected;\n"
     "static bool g_diagCollectorActive = false;\n"
     "static DiagCollected g_diagCollected[DIAG_COLLECT_MAX];\n"
     "static int g_diagCollectedCount = 0;\n"
     "\n"
     "static bool diagCollectorActive(void) { return g_diagCollectorActive; }\n"
     "\n"
     "static void diagCollectorAppend(int line, int col, const char* rawMsg) {\n"
     "    if (g_diagCollectedCount >= DIAG_COLLECT_MAX) return;\n"
     "    DiagCollected* slot = &g_diagCollected[g_diagCollectedCount];\n"
     "    slot->line = line;\n"
     "    slot->col = col;\n"
     "    if (rawMsg != NULL) {\n"
     "        size_t n = strlen(rawMsg) + 1;\n"
     "        slot->msg = (char*)malloc(n);\n"
     "        if (slot->msg != NULL) memcpy(slot->msg, rawMsg, n);\n"
     "    } else {\n"
     "        slot->msg = NULL;\n"
     "    }\n"
     "    g_diagCollectedCount++;\n"
     "}\n"
     "\n"
     "void diagnosticCollectorBegin(void) {\n"
     "    for (int i = 0; i < g_diagCollectedCount; i++) free(g_diagCollected[i].msg);\n"
     "    g_diagCollectedCount = 0;\n"
     "    g_diagCollectorActive = true;\n"
     "}\n"
     "\n"
     "void diagnosticCollectorEnd(void) { g_diagCollectorActive = false; }\n"
     "\n"
     "int diagnosticCollectorCount(void) { return g_diagCollectedCount; }\n"
     "\n"
     "bool diagnosticCollectorGet(int index, int* line, int* col,\n"
     "                            char* msgBuf, size_t msgCap) {\n"
     "    if (index < 0 || index >= g_diagCollectedCount) return false;\n"
     "    DiagCollected* c = &g_diagCollected[index];\n"
     "    if (line != NULL) *line = c->line;\n"
     "    if (col != NULL) *col = c->col;\n"
     "    if (msgBuf != NULL && msgCap > 0) {\n"
     "        if (c->msg != NULL) snprintf(msgBuf, msgCap, \"%s\", c->msg);\n"
     "        else msgBuf[0] = '\\0';\n"
     "    }\n"
     "    return true;\n"
     "}\n"
     "\n"),

    # 8. main.c: include the DAP header
    ("src/tooling/main.c", "after",
     '#include "rudy/tooling/lsp_server.h"\n',
     '#include "rudy/tooling/dap_server.h" /* P3-3 (Task 36) */\n'),

    # 9. main.c: dap subcommand dispatch
    ("src/tooling/main.c", "after",
     '    if (argc >= 2 && (strcmp(argv[1], "lsp") == 0 || strcmp(argv[1], "--lsp") == 0)) {\n'
     "        int r = handleLspCommand(argc, (const char**)argv);\n"
     "        freeVM();\n"
     "        return r;\n"
     "    }\n",
     "\n"
     "    /* P3-3 (Task 36): DAP debugger adapter over stdio. */\n"
     "    if (argc >= 2 && (strcmp(argv[1], \"dap\") == 0 || strcmp(argv[1], \"--dap\") == 0)) {\n"
     "        int r = handleDapCommand(argc, (const char**)argv);\n"
     "        freeVM();\n"
     "        return r;\n"
     "    }\n"),

    # 10. CMakeLists.txt: build wiring
    ("CMakeLists.txt", "after",
     "    src/tooling/lsp_server.c\n",
     "    src/tooling/dap_server.c /* P3-3 (Task 36) */\n"),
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
            results.append((rel, kind, f"AMBIGUOUS (marker x{count})"))
            continue
        if not APPLY:
            results.append((rel, kind, "OK(dry)"))
            continue
        if kind == "after":
            text = text.replace(marker, marker + payload, 1)
        else:  # before
            text = text.replace(marker, payload + marker, 1)
        write(path, text, crlf, bom)
        results.append((rel, kind, "OK"))

    for rel, kind, status in results:
        print(f"  [{status:14s}] {rel} ({kind})")
    bad = [r for r in results if "MISS" in r[2] or "AMBIGUOUS" in r[2]]
    print(f"PATCH-T36 {'FAIL ' + str(len(bad)) if bad else 'OK'} "
          f"({len(results) - len(bad)} applied/already, mode={'apply' if APPLY else 'dry-run'})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

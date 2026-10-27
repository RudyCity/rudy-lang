#!/usr/bin/env python3
"""patch_t37_ki28.py - KI-28 tranche (Task 37): def/class/lambda closure
line attribution.

Idempotent, CRLF-aware patcher. Fixture-test first:

    python patch_t37_ki28.py fixture <tree>   # local copy tree, RUN1/RUN2
    python patch_t37_ki28.py apply            # real repo

Engine follows patch_t36_lsp_dap.py (exactly-once markers, ALREADY
detection via payload presence) extended with a "replace" kind.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = REPO_ROOT
if len(sys.argv) > 2 and sys.argv[2] == "fixture":
    BASE = sys.argv[3] if len(sys.argv) > 3 else BASE
APPLY = len(sys.argv) > 1 and sys.argv[1] == "apply"

T37 = "KI-28 (Task 37)"

# Edit = (relative path, kind, marker, payload)
#   kind "after":    insert payload after the marker line (exactly once)
#   kind "before":   insert payload before the marker line (exactly once)
#   kind "replace":  replace marker with payload (exactly once)
EDITS = [
    # 1. compiler_internal.h: declare the explicit-line emit variants
    ("include/rudy/frontend/compiler_internal.h", "after",
     "void emitBytes(uint8_t byte1, uint8_t byte2);\n",
     "/* " + T37 + ": explicit-line emit variants for declaration emits.\n"
     " * writeChunk stores one line int per byte, so out-of-order line\n"
     " * values are safe; these bypass the parser.previous.line stamp. */\n"
     "void emitByteAtLine(int line, uint8_t byte);\n"
     "void emitConstOpAtLine(int line, uint8_t op8, uint8_t op16, int constant);\n"),

    # 2. compiler_core.c: emitByteAtLine after emitBytes
    ("src/frontend/compiler_core.c", "after",
     "void emitBytes(uint8_t byte1, uint8_t byte2) {\n"
     "    emitByte(byte1);\n"
     "    emitByte(byte2);\n"
     "}\n",
     "\n"
     "/* " + T37 + ": the declaration compilers finish emitting\n"
     " * OP_CLOSURE/OP_METHOD only after the nested body was compiled, at\n"
     " * which point parser.previous points past the body; these variants\n"
     " * let the declaration site's line be stamped instead. */\n"
     "void emitByteAtLine(int line, uint8_t byte) {\n"
     "    writeChunk(currentChunk(), byte, line);\n"
     "}\n"),

    # 3. compiler_core.c: emitConstOpAtLine before emitConstant
    ("src/frontend/compiler_core.c", "before",
     "void emitConstant(Value value) {\n",
     "void emitConstOpAtLine(int line, uint8_t op8, uint8_t op16, int constant) {\n"
     "    if (constant <= UINT8_MAX) {\n"
     "        emitByteAtLine(line, op8);\n"
     "        emitByteAtLine(line, (uint8_t)constant);\n"
     "    } else if (constant <= UINT16_MAX) {\n"
     "        emitByteAtLine(line, op16);\n"
     "        emitByteAtLine(line, (uint8_t)((constant >> 8) & 0xff));\n"
     "        emitByteAtLine(line, (uint8_t)(constant & 0xff));\n"
     "    } else {\n"
     "        error(\"Too many constants in one chunk (exceeded 65535 limit).\");\n"
     "    }\n"
     "}\n"
     "\n"),

    # 4. compiler_decl.c: function() captures the def-site line at entry
    ("src/frontend/compiler_decl.c", "after",
     "void function(FunctionType type) {\n"
     "    Compiler compiler;\n",
     "    /* " + T37 + ": at entry parser.previous is the function/method\n"
     "     * NAME token, which always sits on the def line; without this\n"
     "     * capture the closure emit after the body would be stamped with\n"
     "     * the line past the body (KI-28). */\n"
     "    int declLine = parser.previous.line;\n"),

    # 5. compiler_decl.c: closure emit stamped with the def line
    ("src/frontend/compiler_decl.c", "replace",
     "    int constIdx = makeConstant(OBJ_VAL(function));\n"
     "    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, constIdx);\n"
     "\n"
     "    for (int i = 0; i < function->upvalueCount; i++) {\n"
     "        emitByte(compiler.upvalues[i].isLocal ? 1 : 0);\n"
     "        emitByte(compiler.upvalues[i].index);\n"
     "    }\n",
     "    int constIdx = makeConstant(OBJ_VAL(function));\n"
     "    /* " + T37 + ": stamp the closure with the def-site line. */\n"
     "    emitConstOpAtLine(declLine, OP_CLOSURE, OP_CLOSURE_16, constIdx);\n"
     "\n"
     "    for (int i = 0; i < function->upvalueCount; i++) {\n"
     "        emitByteAtLine(declLine, compiler.upvalues[i].isLocal ? 1 : 0);\n"
     "        emitByteAtLine(declLine, compiler.upvalues[i].index);\n"
     "    }\n"),

    # 6. compiler_decl.c: class-body decorator-method path captures the line
    ("src/frontend/compiler_decl.c", "replace",
     "                int constant = identifierConstant(&methodName);\n"
     "\n"
     "                function(TYPE_METHOD);\n",
     "                int constant = identifierConstant(&methodName);\n"
     "                int methodLine = methodName.line; /* " + T37 + " */\n"
     "\n"
     "                function(TYPE_METHOD);\n"),

    # 7. compiler_decl.c: decorator-method OP_METHOD stamped with the line
    ("src/frontend/compiler_decl.c", "replace",
     "                }\n"
     "                emitConstOp(OP_METHOD, OP_METHOD_16, constant);\n",
     "                }\n"
     "                emitConstOpAtLine(methodLine, OP_METHOD, OP_METHOD_16, constant); /* " + T37 + " */\n"),

    # 8. compiler_decl.c: async-method path captures + stamps
    ("src/frontend/compiler_decl.c", "replace",
     "                int constant = identifierConstant(&methodName);\n"
     "                function(TYPE_METHOD);\n"
     "                emitConstOp(OP_METHOD, OP_METHOD_16, constant);\n",
     "                int constant = identifierConstant(&methodName);\n"
     "                int methodLine = methodName.line; /* " + T37 + " */\n"
     "                function(TYPE_METHOD);\n"
     "                emitConstOpAtLine(methodLine, OP_METHOD, OP_METHOD_16, constant);\n"),

    # 9. compiler_decl.c: plain-method path stamps via methodName.line
    ("src/frontend/compiler_decl.c", "replace",
     "                function(type);\n"
     "                emitConstOp(OP_METHOD, OP_METHOD_16, constant);\n",
     "                function(type);\n"
     "                emitConstOpAtLine(methodName.line, OP_METHOD, OP_METHOD_16, constant); /* " + T37 + " */\n"),

    # 10. compiler_decl.c: dead-but-kept method() helper captures the line
    ("src/frontend/compiler_decl.c", "replace",
     "void method(void) {\n"
     "    consume(TOKEN_IDENTIFIER, \"Expected method name.\");\n"
     "    int constant = identifierConstant(&parser.previous);\n",
     "void method(void) {\n"
     "    consume(TOKEN_IDENTIFIER, \"Expected method name.\");\n"
     "    int methodLine = parser.previous.line; /* " + T37 + " */\n"
     "    int constant = identifierConstant(&parser.previous);\n"),

    # 11. compiler_decl.c: method() emit stamped
    ("src/frontend/compiler_decl.c", "replace",
     "    function(type);\n"
     "    emitConstOp(OP_METHOD, OP_METHOD_16, constant);\n",
     "    function(type);\n"
     "    emitConstOpAtLine(methodLine, OP_METHOD, OP_METHOD_16, constant); /* " + T37 + " */\n"),

    # 12. compiler_expr.c: lambda captures the lambda-keyword line
    ("src/frontend/compiler_expr.c", "after",
     "void lambdaExpression(bool canAssign) {\n"
     "    (void)canAssign;\n"
     "    Compiler compiler;\n",
     "    /* " + T37 + ": attribute the lambda closure to the lambda\n"
     "     * keyword's line (parser.previous at prefix-rule entry). */\n"
     "    int declLine = parser.previous.line;\n"),

    # 13. compiler_expr.c: lambda closure stamped
    ("src/frontend/compiler_expr.c", "replace",
     "    int constIdx = makeConstant(OBJ_VAL(fn));\n"
     "    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, constIdx);\n"
     "\n"
     "    for (int i = 0; i < fn->upvalueCount; i++) {\n"
     "        emitByte(compiler.upvalues[i].isLocal ? 1 : 0);\n"
     "        emitByte(compiler.upvalues[i].index);\n"
     "    }\n",
     "    int constIdx = makeConstant(OBJ_VAL(fn));\n"
     "    /* " + T37 + ": stamp the lambda closure with its keyword line. */\n"
     "    emitConstOpAtLine(declLine, OP_CLOSURE, OP_CLOSURE_16, constIdx);\n"
     "\n"
     "    for (int i = 0; i < fn->upvalueCount; i++) {\n"
     "        emitByteAtLine(declLine, compiler.upvalues[i].isLocal ? 1 : 0);\n"
     "        emitByteAtLine(declLine, compiler.upvalues[i].index);\n"
     "    }\n"),

    # 14. dap_server.c: selftest t3 comment (KI-28 reference now stale)
    ("src/tooling/dap_server.c", "replace",
     "    /* two arrivals: the def statement (attributed to line 3, KI-28) and\n"
     "     * the post-return continuation of `x = f()` on the same line. */\n",
     "    /* two arrivals on line 3: the module-level OP_DEFINE_GLOBAL that\n"
     "     * completes the def statement, and the post-return continuation of\n"
     "     * `x = f()` after the call comes back (arrival semantics). */\n"),

    # 15. dap_server.c: selftest t5 first stop re-baselined 3 -> 1
    ("src/tooling/dap_server.c", "replace",
     "    /* NOTE: `def f():` is attributed to line 3 by the compiler (the line\n"
     "     * after the body - see KNOWN-ISSUES KI-28), so the first stop is 3. */\n"
     "    DAP_CHECK(g_dap.stStopCount >= 4 && g_dap.stStopLines[0] == 3 &&\n"
     "              dapStopsContain(2),\n"
     "              \"step-in reaches callee line\");\n",
     "    /* " + T37 + " fixed: the def statement's OP_CLOSURE is now stamped\n"
     "     * with the def line itself, so the first stop is line 1. */\n"
     "    DAP_CHECK(g_dap.stStopCount >= 4 && g_dap.stStopLines[0] == 1 &&\n"
     "              dapStopsContain(2),\n"
     "              \"step-in reaches callee line\");\n"),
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
        else:  # replace
            text = text.replace(marker, payload, 1)
        write(path, text, crlf, bom)
        results.append((rel, kind, "OK"))

    for rel, kind, status in results:
        print("  [%-14s] %s (%s)" % (status, rel, kind))
    bad = [r for r in results if "MISS" in r[2] or "AMBIGUOUS" in r[2]]
    print("PATCH-T37 %s (%d applied/already, mode=%s)" % (
        "FAIL " + str(len(bad)) if bad else "OK",
        len(results) - len(bad), "apply" if APPLY else "dry-run"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

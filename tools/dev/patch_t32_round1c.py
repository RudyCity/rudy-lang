#!/usr/bin/env python3
"""T32 Round 1c — byte/line-based fixup for builtin_url.c (LF, odd indent)
and quickjs_bridge_node.c (pure CRLF — multi-line LF patterns never matched).
Line-anchored, encoding-agnostic."""
import io
import sys

failures = []

# ------------------------------------------------ builtin_url.c (LF) --------
p = r"G:\project\rudy-lang\src\stdlib\builtin_url.c"
data = io.open(p, "rb").read()
lines = data.split(b"\n")
out = []
i = 0
n_pair = 0
n_bool = 0
while i < len(lines):
    ln = lines[i]
    if b"dictSet(params, OBJ_VAL(copyString(kDec, kDecLen))," in ln:
        nxt = lines[i + 1] if i + 1 < len(lines) else b""
        if b"OBJ_VAL(copyString(vDec, vDecLen)));" in nxt:
            indent = ln[: len(ln) - len(ln.lstrip())]
            out.append(indent + b"dictSetByCString(params, kDec, /* T32: push value first, then key */")
            out.append(indent + b"                 OBJ_VAL(copyString(vDec, vDecLen))); /* T32 */")
            n_pair += 1
            i += 2
            continue
    if b"dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)), BOOL_VAL(true));" in ln:
        indent = ln[: len(ln) - len(ln.lstrip())]
        out.append(indent + b"dictSetByCString(params, kDec, BOOL_VAL(true)); /* T32 */")
        n_bool += 1
        i += 1
        continue
    out.append(ln)
    i += 1
if n_pair == 2 and n_bool == 2:
    io.open(p, "wb").write(b"\n".join(out))
    print("PATCHED builtin_url.c  pair=%d bool=%d" % (n_pair, n_bool))
else:
    failures.append("builtin_url.c pair=%d bool=%d (expect 2/2)" % (n_pair, n_bool))

# ------------------------------------- quickjs_bridge_node.c (pure CRLF) ----
p = r"G:\project\rudy-lang\src\polyglot\quickjs_bridge_node.c"
data = io.open(p, "rb").read()
if b"/* T32" in data:
    print("skip    quickjs_bridge_node.c (already patched)")
else:
    subs = [
        (b'#include "rudy/polyglot/quickjs_internal.h"',
         b'#include "rudy/polyglot/quickjs_internal.h"\r\n#include "rudy/runtime/vm.h" /* T32: push/pop for rooting windows */'),
        (b"    Value processMod = nodeCreateProcessModule();",
         b"    Value processMod = nodeCreateProcessModule();\r\n    push(processMod); /* T32 */"),
        (b'    JS_SetPropertyStr(ctx, globalObj, "process", processObj);',
         b'    JS_SetPropertyStr(ctx, globalObj, "process", processObj);\r\n    pop(); /* T32 */'),
        (b"    Value bufferMod = nodeCreateBufferModule();",
         b"    Value bufferMod = nodeCreateBufferModule();\r\n    push(bufferMod); /* T32 */"),
        (b'    JS_SetPropertyStr(ctx, globalObj, "Buffer", bufferObj);',
         b'    JS_SetPropertyStr(ctx, globalObj, "Buffer", bufferObj);\r\n    pop(); /* T32 */'),
    ]
    ok = True
    for old, new in subs:
        c = data.count(old)
        if c != 1:
            failures.append("quickjs_bridge_node.c count=%d for %s..." % (c, old[:40]))
            ok = False
    if ok:
        for old, new in subs:
            data = data.replace(old, new, 1)
        io.open(p, "wb").write(data)
        print("PATCHED quickjs_bridge_node.c (5 hunks, CRLF preserved)")

print("---")
if failures:
    for f in failures:
        print("  !!", f)
    sys.exit(1)
print("ROUND1C_OK")

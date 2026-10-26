#!/usr/bin/env python3
"""T32 Round 1b — fixup for the 3 files Round 1 could not fully apply:
builtin_url.c (4 identical blocks -> expect=2), nn_extra.c (unique BitLinear
anchor), quickjs_bridge_node.c (single-line hunks + vm.h include for push)."""
import io
import sys

ROOT = r"G:\project\rudy-lang"

PATCHES = [
    ("src/stdlib/builtin_url.c", [
        ("                dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)),\n                                OBJ_VAL(copyString(vDec, vDecLen)));",
         "                dictSetByCString(params, kDec, /* T32: push value first, then key */\n                                 OBJ_VAL(copyString(vDec, vDecLen)));", 2),
        ("                dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)), BOOL_VAL(true));",
         "                dictSetByCString(params, kDec, BOOL_VAL(true)); /* T32 */", 2),
    ]),
    ("src/ai/nn_extra.c", [
        ("    dictSetByCString(d, \"type\", OBJ_VAL(keyStr(\"BitLinear\")));\n    dictSet(d, OBJ_VAL(keyStr(\"in_features\")), INT_VAL(in_f));\n    dictSet(d, OBJ_VAL(keyStr(\"out_features\")), INT_VAL(out_f));\n    dictSet(d, OBJ_VAL(keyStr(\"weight\")), OBJ_VAL(weight));\n\n    ObjList* p = newList();\n    push(OBJ_VAL(p));\n    listAppend(p, OBJ_VAL(weight));\n    dictSet(d, OBJ_VAL(keyStr(\"parameters\")), OBJ_VAL(p));\n    pop(); pop(); // p, d",
         "    dictSetByCString(d, \"type\", OBJ_VAL(keyStr(\"BitLinear\")));\n    dictSetByCString(d, \"in_features\", INT_VAL(in_f)); /* T32 */\n    dictSetByCString(d, \"out_features\", INT_VAL(out_f)); /* T32 */\n    dictSetByCString(d, \"weight\", OBJ_VAL(weight)); /* T32 */\n\n    ObjList* p = newList();\n    push(OBJ_VAL(p));\n    listAppend(p, OBJ_VAL(weight));\n    dictSetByCString(d, \"parameters\", OBJ_VAL(p)); /* T32 */\n    pop(); pop(); pop(); // p, d, weight (T32)", 1),
    ]),
    ("src/polyglot/quickjs_bridge_node.c", [
        ("#include \"rudy/polyglot/quickjs_internal.h\"",
         "#include \"rudy/polyglot/quickjs_internal.h\"\n#include \"rudy/runtime/vm.h\" /* T32: push/pop for rooting windows */", 1),
        ("    Value processMod = nodeCreateProcessModule();",
         "    Value processMod = nodeCreateProcessModule();\n    push(processMod); /* T32 */", 1),
        ("    JS_SetPropertyStr(ctx, globalObj, \"process\", processObj);",
         "    JS_SetPropertyStr(ctx, globalObj, \"process\", processObj);\n    pop(); /* T32 */", 1),
        ("    Value bufferMod = nodeCreateBufferModule();",
         "    Value bufferMod = nodeCreateBufferModule();\n    push(bufferMod); /* T32 */", 1),
        ("    JS_SetPropertyStr(ctx, globalObj, \"Buffer\", bufferObj);",
         "    JS_SetPropertyStr(ctx, globalObj, \"Buffer\", bufferObj);\n    pop(); /* T32 */", 1),
    ]),
]


def main():
    total_files = 0
    total_hunks = 0
    failures = []
    for rel, hunks in PATCHES:
        path = ROOT + "\\" + rel.replace("/", "\\")
        with io.open(path, "r", encoding="utf-8", newline="") as f:
            text = f.read()
        changed = False
        for old, new, expect in hunks:
            probe_old = old.replace("\n", "\r\n")
            n = text.count(old) + text.count(probe_old)
            if n == 0 and (new in text or new.replace("\n", "\r\n") in text):
                continue  # already applied
            if n != expect:
                failures.append((rel, "count=%d expect=%d for: %s..." % (n, expect, old[:60])))
                continue
            probe_new = new.replace("\n", "\r\n")
            if probe_old in text and "\r\n" in text:
                text = text.replace(probe_old, probe_new)
            else:
                text = text.replace(old, new)
            total_hunks += expect
            changed = True
        if changed:
            with io.open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            total_files += 1
            print("PATCHED", rel)
        else:
            print("skip   ", rel)
    print("---")
    print("files patched:", total_files, " hunks:", total_hunks)
    if failures:
        print("FAILURES:")
        for rel, msg in failures:
            print("  !!", rel, "->", msg)
        sys.exit(1)
    print("ROUND1B_OK")


if __name__ == "__main__":
    main()

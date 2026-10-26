#!/usr/bin/env python3
"""T32 Round 2 — 10 more evidenced KI-27 tail sites (suites 55,162,173,182,
186,192,196,199,200,201,202). Byte-safe (LF/CRLF auto-detect per file)."""
import io
import re
import sys

ROOT = r"G:\project\rudy-lang"


def rw(path, hunks=None, regexes=None):
    """Apply exact hunks [(old,new,expect)] and/or regexes [(pat,repl,expect)]."""
    p = ROOT + "\\" + path.replace("/", "\\")
    data = io.open(p, "rb").read()
    crlf = b"\r\n" in data
    failures = []
    applied = 0

    def variants(s):
        b = s.encode("utf-8")
        if crlf:
            return b, b.replace(b"\n", b"\r\n")
        return b, None

    for old, new, expect in (hunks or []):
        ob, oc = variants(old)
        n = data.count(ob) if oc is None else data.count(oc)
        if n == 0:
            nb = new.encode("utf-8")
            if (new.encode("utf-8") in data) or (crlf and new.encode("utf-8").replace(b"\n", b"\r\n") in data):
                continue
        if n != expect:
            failures.append("%s: count=%d expect=%d for %r..." % (path, n, expect, old[:60]))
            continue
        if oc is not None:
            data = data.replace(oc, new.encode("utf-8").replace(b"\n", b"\r\n"))
        else:
            data = data.replace(ob, new.encode("utf-8"))
        applied += expect

    for pat, repl, expect in (regexes or []):
        pb = pat.encode() if isinstance(pat, str) else pat
        rb = repl.encode() if isinstance(repl, str) else repl
        n = len(re.findall(pb, data))
        if n != expect:
            failures.append("%s: regex count=%d expect=%d for %r" % (path, n, expect, pat[:50]))
            continue
        data = re.sub(pb, rb, data)
        applied += expect

    io.open(p, "wb").write(data)
    print(("PATCHED " if applied else "skip    ") + path + "  hunks=%d" % applied)
    return failures


allfail = []
# ------------------------------------------------ 1. vm.c OP_RAISE_FROM (186)
allfail += rw("src/runtime/vm.c", hunks=[(
    "                if (IS_INSTANCE(exVal)) {\n"
    "                    tableSet(&AS_INSTANCE(exVal)->fields, copyString(\"__cause__\", 9), cause);\n"
    "                }",
    "                if (IS_INSTANCE(exVal)) {\n"
    "                    push(exVal); /* T32: root instance+cause across key copy + growth */\n"
    "                    push(cause); /* T32 */\n"
    "                    tableSet(&AS_INSTANCE(exVal)->fields, OBJ_VAL(copyString(\"__cause__\", 9)), cause);\n"
    "                    pop(); pop(); /* T32 */\n"
    "                }", 1)])

# ------------------------------------- 2. react_native rnCreateDimensions (55)
allfail += rw("src/web/react_native.c", hunks=[(
    "    dictSet(windowDims, OBJ_VAL(copyString(\"width\", 5)), INT_VAL(414));\n"
    "    dictSet(windowDims, OBJ_VAL(copyString(\"height\", 6)), INT_VAL(896));\n"
    "    dictSet(windowDims, OBJ_VAL(copyString(\"scale\", 5)), FLOAT_VAL(3.0));\n"
    "    dictSet(windowDims, OBJ_VAL(copyString(\"fontScale\", 9)), FLOAT_VAL(1.0));\n"
    "    pop();\n"
    "\n"
    "    ObjDict* screenDims = newDict();\n"
    "    push(OBJ_VAL(screenDims));\n"
    "    dictSet(screenDims, OBJ_VAL(copyString(\"width\", 5)), INT_VAL(414));\n"
    "    dictSet(screenDims, OBJ_VAL(copyString(\"height\", 6)), INT_VAL(896));\n"
    "    dictSet(screenDims, OBJ_VAL(copyString(\"scale\", 5)), FLOAT_VAL(3.0));\n"
    "    dictSet(screenDims, OBJ_VAL(copyString(\"fontScale\", 9)), FLOAT_VAL(1.0));\n"
    "    pop();\n"
    "\n"
    "    dictSet(dims, OBJ_VAL(copyString(\"window\", 6)), OBJ_VAL(windowDims));\n"
    "    dictSet(dims, OBJ_VAL(copyString(\"screen\", 6)), OBJ_VAL(screenDims));\n"
    "\n"
    "    return pop();",
    "    dictSetByCString(windowDims, \"width\", INT_VAL(414)); /* T32 */\n"
    "    dictSetByCString(windowDims, \"height\", INT_VAL(896)); /* T32 */\n"
    "    dictSetByCString(windowDims, \"scale\", FLOAT_VAL(3.0)); /* T32 */\n"
    "    dictSetByCString(windowDims, \"fontScale\", FLOAT_VAL(1.0)); /* T32 */\n"
    "\n"
    "    ObjDict* screenDims = newDict();\n"
    "    push(OBJ_VAL(screenDims));\n"
    "    dictSetByCString(screenDims, \"width\", INT_VAL(414)); /* T32 */\n"
    "    dictSetByCString(screenDims, \"height\", INT_VAL(896)); /* T32 */\n"
    "    dictSetByCString(screenDims, \"scale\", FLOAT_VAL(3.0)); /* T32 */\n"
    "    dictSetByCString(screenDims, \"fontScale\", FLOAT_VAL(1.0)); /* T32 */\n"
    "\n"
    "    dictSetByCString(dims, \"window\", OBJ_VAL(windowDims)); /* T32: keep rooted until stored */\n"
    "    dictSetByCString(dims, \"screen\", OBJ_VAL(screenDims)); /* T32 */\n"
    "    pop(); pop(); /* T32: screenDims, windowDims */\n"
    "\n"
    "    return pop();", 1)])

# ----------------------------------------- 3. web_framework webAppFetch (162/173)
allfail += rw("src/web/web_framework.c", hunks=[(
    "    if (strcmp(method, \"HEAD\") == 0 && IS_DICT(finalResponse)) {",
    "    bool t32RootRes = IS_DICT(finalResponse);\n"
    "    if (t32RootRes) push(finalResponse); /* T32: root across body/CORS/header-copy growth */\n"
    "\n"
    "    if (strcmp(method, \"HEAD\") == 0 && IS_DICT(finalResponse)) {", 1), (
    "    pop(); // cDict\n"
    "    return finalResponse;",
    "    if (t32RootRes) pop(); /* T32: finalResponse */\n"
    "    pop(); // cDict\n"
    "    return finalResponse;", 1)])

# ---------------------------------------------- 4. web_handlers jwt block (182)
allfail += rw("src/web/web_handlers.c", hunks=[(
    "                        ObjDict* payload = AS_DICT(decodedVal);",
    "                        push(decodedVal); /* T32: root payload across vars-dict GC */\n"
    "                        ObjDict* payload = AS_DICT(decodedVal);", 1), (
    "                            ObjDict* varsDict = getOrCreateVarsDict(cDict);\n"
    "                            dictSet(varsDict, OBJ_VAL(copyString(\"jwt_payload\", 11)), decodedVal);\n"
    "                            Value subVal;\n"
    "                            if (dictGetByCString(payload, \"sub\", &subVal)) {\n"
    "                                dictSet(varsDict, OBJ_VAL(copyString(\"user_id\", 7)), subVal);\n"
    "                            }\n"
    "                        }",
    "                            ObjDict* varsDict = getOrCreateVarsDict(cDict);\n"
    "                            push(OBJ_VAL(varsDict)); /* T32 */\n"
    "                            dictSetByCString(varsDict, \"jwt_payload\", decodedVal); /* T32 */\n"
    "                            Value subVal;\n"
    "                            if (dictGetByCString(payload, \"sub\", &subVal)) {\n"
    "                                dictSetByCString(varsDict, \"user_id\", subVal); /* T32 */\n"
    "                            }\n"
    "                            pop(); /* T32: varsDict */\n"
    "                        }\n"
    "                        pop(); /* T32: decodedVal */", 1)])

# ------------------------------------------------ 5. semantic m/miss blocks (202)
allfail += rw("src/ai/semantic_ast_embed.c", hunks=[
    ("                    dictSet(m, OBJ_VAL(sStr(\"client_component\")), OBJ_VAL(sStr(client->name)));",
     "                    dictSetByCString(m, \"client_component\", OBJ_VAL(sStr(client->name))); /* T32 */", 1),
    ("                    dictSet(m, OBJ_VAL(sStr(\"path\")), OBJ_VAL(sStr(client->path)));",
     "                    dictSetByCString(m, \"path\", OBJ_VAL(sStr(client->path))); /* T32 */", 1),
    ("                    dictSet(m, OBJ_VAL(sStr(\"client_method\")), OBJ_VAL(sStr(client->method)));",
     "                    dictSetByCString(m, \"client_method\", OBJ_VAL(sStr(client->method))); /* T32 */", 1),
    ("                    dictSet(m, OBJ_VAL(sStr(\"server_method\")), OBJ_VAL(sStr(server->method)));",
     "                    dictSetByCString(m, \"server_method\", OBJ_VAL(sStr(server->method))); /* T32 */", 1),
    ("            dictSet(miss, OBJ_VAL(sStr(\"client_component\")), OBJ_VAL(sStr(client->name)));",
     "            dictSetByCString(miss, \"client_component\", OBJ_VAL(sStr(client->name))); /* T32 */", 1),
    ("            dictSet(miss, OBJ_VAL(sStr(\"path\")), OBJ_VAL(sStr(client->path)));",
     "            dictSetByCString(miss, \"path\", OBJ_VAL(sStr(client->path))); /* T32 */", 1),
    ("            dictSet(miss, OBJ_VAL(sStr(\"method\")), OBJ_VAL(sStr(client->method)));",
     "            dictSetByCString(miss, \"method\", OBJ_VAL(sStr(client->method))); /* T32 */", 1),
    ("            dictSet(miss, OBJ_VAL(sStr(\"file\")), OBJ_VAL(sStr(client->filePath)));",
     "            dictSetByCString(miss, \"file\", OBJ_VAL(sStr(client->filePath))); /* T32 */", 1),
    ("            dictSet(miss, OBJ_VAL(sStr(\"line\")), NUMBER_VAL((double)client->line));",
     "            dictSetByCString(miss, \"line\", NUMBER_VAL((double)client->line)); /* T32 */", 1),
])

# ------------------------- 6. rStr both-fresh dictSet lines -> ByCString (196/200/201)
RSTR_PAT = rb'dictSet\((\w+), OBJ_VAL\(rStr\("([^"]+)"\)\), (.+?)\);'
RSTR_REP = rb'dictSetByCString(\1, "\2", \3); /* T32 */'
for f, expect in [("src/web/react_engine.c", 4),
                  ("src/tooling/audit_auto_heal.c", None),
                  ("src/ai/ai_autoheal_engine.c", None)]:
    p = ROOT + "\\" + f.replace("/", "\\")
    data = io.open(p, "rb").read()
    n = len(re.findall(RSTR_PAT, data))
    if f.endswith("react_engine.c"):
        e = expect
    else:
        e = n if n > 0 else -1  # convert whatever exists; 0 = already done
    if n == 0:
        print("skip    " + f + " (no rStr dictSet lines)")
        continue
    if n != e:
        allfail.append("%s: rStr count=%d expect=%s" % (f, n, e))
        continue
    data = re.sub(RSTR_PAT, RSTR_REP, data)
    io.open(p, "wb").write(data)
    print("PATCHED " + f + "  rStr lines=%d" % n)

# ------------------------------------------------------------ 7. gguf model (192)
allfail += rw("src/ai/gguf.c", hunks=[(
    "    ObjGGUFModel* model = newGGUFModel(path, 32000, 512, 6, 8, 2048);\n"
    "    model->version = version;",
    "    ObjGGUFModel* model = newGGUFModel(path, 32000, 512, 6, 8, 2048);\n"
    "    push(OBJ_VAL(model)); /* T32: root across newLlamaModel/newLlamaContext GC */\n"
    "    model->version = version;", 1), (
    "        model->nativeHardwareContext = (void*)hwCtx;\n"
    "    }\n"
    "\n"
    "    return OBJ_VAL(model);",
    "        model->nativeHardwareContext = (void*)hwCtx;\n"
    "    }\n"
    "\n"
    "    pop(); /* T32 */\n"
    "    return OBJ_VAL(model);", 1)])

print("---")
if allfail:
    for f in allfail:
        print("  !!", f)
    sys.exit(1)
print("ROUND2_OK")

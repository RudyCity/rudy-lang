#!/usr/bin/env python3
"""T32 Round 1 — KI-27 tail: root fresh C temporaries at 14 evidenced sites.

Evidence: build/zai/t25_b_<suite>.log (38 failing suites under ASan+stress).
Discipline: identical to T31 layers — push/pop VM-stack windows around fresh
C locals, dictSetByCString for fresh-key sites (push value FIRST, then build
the key), reorder so no fresh local spans another allocation.

Targets (suite -> site):
  86,132-137,141  quickjs_bridge_core.c qjsValueToRudy both-fresh dictSet
  53,62,66        js_engine.c jsEvalJsx attrName/tagStr unrooted windows
  24              builtin_sqlite.c tNameStr across newList
  162,173         web_framework.c json/text/html res dict unrooted across growth
  85              builtin_stdlib_io.c parsePathComponents stem/suffix/parent
  98              builtin_net.c parseHttpHeadersString both-fresh dictSet
  128             builtin_url.c urlDecodeQueryNative both-fresh dictSet
  157             prolog_bridge.c prologQueryNative both-fresh dictSet
  174             web_features.c wrapTestResponse rawRes across newDict/copy
  182             web_handlers.c getOrCreateVarsDict fresh-key (+#540 deny)
  202             semantic_ast_embed.c sStr both-fresh dictSet pairs
  55              react_native.c createReactNativeModule fresh-key + fresh module
  195             nn_extra.c nnBitLinearNative weight across newDict/keyStr
  197             react_hydration.c htmlVal/jsonPropsVal across qjsStringify/GC
  (defense)       quickjs_bridge_node.c processMod/bufferMod windows
"""
import io
import sys

ROOT = r"G:\project\rudy-lang"

PATCHES = [
    # ---------------------------------------------------------------- 1. qjs ---
    ("src/polyglot/quickjs_bridge_core.c", [
        ("dictSet(dict, OBJ_VAL(copyString(name, (int)strlen(name))), rudyVal);",
         "dictSetByCString(dict, name, rudyVal);", 1),
    ]),
    # ------------------------------------------------------------- 2. jsEvalJsx ---
    ("src/polyglot/js_engine.c", [
        ("    ObjString* tagStr = copyString(tagStart, tagLen);\n\n    ObjDict* propsDict = newDict();",
         "    ObjString* tagStr = copyString(tagStart, tagLen);\n    push(OBJ_VAL(tagStr)); /* T32: root across attr/children parsing */\n\n    ObjDict* propsDict = newDict();", 1),
        ("        ObjString* attrName = copyString(attrStart, attrLen);\n\n        p = skipWs(p);",
         "        ObjString* attrName = copyString(attrStart, attrLen);\n        push(OBJ_VAL(attrName)); /* T32: root across attrVal construction */\n\n        p = skipWs(p);", 1),
        ("        dictSet(propsDict, OBJ_VAL(attrName), attrVal);\n        p = skipWs(p);",
         "        dictSet(propsDict, OBJ_VAL(attrName), attrVal);\n        pop(); /* T32: attrName */\n        p = skipWs(p);", 1),
        ("    pop(); // vnode\n    pop(); // childrenList\n    pop(); // propsDict\n    return OBJ_VAL(vnode);",
         "    pop(); // vnode\n    pop(); // childrenList\n    pop(); // propsDict\n    pop(); // tagStr (T32)\n    return OBJ_VAL(vnode);", 1),
    ]),
    # ------------------------------------------------------------ 3. sqlite ---
    ("src/stdlib/builtin_sqlite.c", [
        ("        ObjString* tNameStr = copyString(tableName, tlen);\n        ObjList* rowList = newList();\n        tableSet(&db->tables, tNameStr, OBJ_VAL(rowList));",
         "        ObjString* tNameStr = copyString(tableName, tlen);\n        push(OBJ_VAL(tNameStr)); /* T32: root across newList */\n        ObjList* rowList = newList();\n        pop();\n        tableSet(&db->tables, tNameStr, OBJ_VAL(rowList));", 1),
    ]),
    # ------------------------------------------------------- 4. web_framework ---
    ("src/web/web_framework.c", [
        ("        Value res = webJsonNative(argCount, args);\n        if (IS_DICT(res)) {",
         "        Value res = webJsonNative(argCount, args);\n        push(res); /* T32: root across header-copy growth */\n        if (IS_DICT(res)) {", 1),
        ("                    }\n                }\n            }\n        }\n        *outResult = res;\n        return true;\n    }\n\n    if (strcmp(methodName, \"text\") == 0) {",
         "                    }\n                }\n            }\n        }\n        pop(); /* T32: res */\n        *outResult = res;\n        return true;\n    }\n\n    if (strcmp(methodName, \"text\") == 0) {", 1),
        ("        Value res = webTextNative(argCount, args);\n        if (IS_DICT(res)) {",
         "        Value res = webTextNative(argCount, args);\n        push(res); /* T32: root across header-copy growth */\n        if (IS_DICT(res)) {", 1),
        ("                    }\n                }\n            }\n        }\n        *outResult = res;\n        return true;\n    }\n\n    if (strcmp(methodName, \"html\") == 0) {",
         "                    }\n                }\n            }\n        }\n        pop(); /* T32: res */\n        *outResult = res;\n        return true;\n    }\n\n    if (strcmp(methodName, \"html\") == 0) {", 1),
        ("        Value res = webHtmlNative(argCount, args);\n        if (IS_DICT(res)) {",
         "        Value res = webHtmlNative(argCount, args);\n        push(res); /* T32: root across header-copy growth */\n        if (IS_DICT(res)) {", 1),
        ("                    }\n                }\n            }\n        }\n        *outResult = res;\n        return true;\n    }\n\n    if (strcmp(methodName, \"redirect\") == 0) {",
         "                    }\n                }\n            }\n        }\n        pop(); /* T32: res */\n        *outResult = res;\n        return true;\n    }\n\n    if (strcmp(methodName, \"redirect\") == 0) {", 1),
        ("            dictSet(c, OBJ_VAL(copyString(\"res_status\", 10)), args[0]);",
         "            dictSetByCString(c, \"res_status\", args[0]); /* T32 */", 1),
    ]),
    # --------------------------------------------- 5. parsePathComponents ---
    ("src/stdlib/builtin_stdlib_io.c", [
        ("    if (lastDot > 0) {\n        *outStem = copyString(namePart, lastDot);\n        *outSuffix = copyString(namePart + lastDot, nameLen - lastDot);\n    } else {\n        *outStem = copyString(namePart, nameLen);\n        *outSuffix = copyString(\"\", 0);\n    }",
         "    if (lastDot > 0) {\n        *outStem = copyString(namePart, lastDot);\n        push(OBJ_VAL(*outStem)); /* T32 */\n        *outSuffix = copyString(namePart + lastDot, nameLen - lastDot);\n        push(OBJ_VAL(*outSuffix)); /* T32 */\n    } else {\n        *outStem = copyString(namePart, nameLen);\n        push(OBJ_VAL(*outStem)); /* T32 */\n        *outSuffix = copyString(\"\", 0);\n        push(OBJ_VAL(*outSuffix)); /* T32 */\n    }", 1),
        ("    if (lastSlash > 0) {\n        *outParent = copyString(pStr, lastSlash);\n    } else if (lastSlash == 0) {\n        *outParent = copyString(pStr, 1);\n    } else {\n        *outParent = copyString(\".\", 1);\n    }\n}",
         "    if (lastSlash > 0) {\n        *outParent = copyString(pStr, lastSlash);\n    } else if (lastSlash == 0) {\n        *outParent = copyString(pStr, 1);\n    } else {\n        *outParent = copyString(\".\", 1);\n    }\n    push(OBJ_VAL(*outParent)); /* T32 */\n    pop(); pop(); pop(); /* T32: parent, suffix, stem */\n}", 1),
    ]),
    # ---------------------------------------------------------- 6. net headers ---
    ("src/stdlib/builtin_net.c", [
        ("                    dictSet(dict, OBJ_VAL(copyString(kBuf, kLen)),\n                                  OBJ_VAL(copyString(vStart, vLen)));",
         "                    dictSetByCString(dict, kBuf, /* T32: push value first, then key */\n                                     OBJ_VAL(copyString(vStart, vLen)));", 1),
    ]),
    # -------------------------------------------------------------- 7. url ---
    ("src/stdlib/builtin_url.c", [
        ("                dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)),\n                                OBJ_VAL(copyString(vDec, vDecLen)));",
         "                dictSetByCString(params, kDec, /* T32 */\n                                 OBJ_VAL(copyString(vDec, vDecLen)));", 1),
        ("                dictSet(params, OBJ_VAL(copyString(kDec, kDecLen)), BOOL_VAL(true));",
         "                dictSetByCString(params, kDec, BOOL_VAL(true)); /* T32 */", 1),
    ]),
    # ------------------------------------------------------------ 8. prolog ---
    ("src/polyglot/prolog_bridge.c", [
        ("                dictSet(dict, OBJ_VAL(copyString(a2, (int)strlen(a2))), OBJ_VAL(copyString(f->arg2, (int)strlen(f->arg2))));",
         "                dictSetByCString(dict, a2, OBJ_VAL(copyString(f->arg2, (int)strlen(f->arg2)))); /* T32 */", 1),
        ("                dictSet(dict, OBJ_VAL(copyString(a1, (int)strlen(a1))), OBJ_VAL(copyString(f->arg1, (int)strlen(f->arg1))));",
         "                dictSetByCString(dict, a1, OBJ_VAL(copyString(f->arg1, (int)strlen(f->arg1)))); /* T32 */", 1),
    ]),
    # ------------------------------------------------------ 9. wrapTestResponse ---
    ("src/web/web_features.c", [
        ("static Value wrapTestResponse(Value rawRes) {\n    ObjDict* tr = newDict();\n    push(OBJ_VAL(tr));",
         "static Value wrapTestResponse(Value rawRes) {\n    push(rawRes); /* T32: root across tr construction + key copies */\n    ObjDict* tr = newDict();\n    push(OBJ_VAL(tr));", 1),
        ("    dictSet(tr, OBJ_VAL(copyString(\"status\", 6)), INT_VAL(st));\n    return pop();\n}",
         "    dictSet(tr, OBJ_VAL(copyString(\"status\", 6)), INT_VAL(st));\n    Value t32out = pop(); /* tr */\n    pop(); /* rawRes (T32) */\n    return t32out;\n}", 1),
    ]),
    # --------------------------------------------------- 10. web_handlers ---
    ("src/web/web_handlers.c", [
        ("            dictSet(mw, OBJ_VAL(copyString(\"deny\", 4)), denyVal);",
         "            dictSetByCString(mw, \"deny\", denyVal); /* T32 */", 1),
        ("    dictSet(cDict, OBJ_VAL(copyString(\"_vars\", 5)), OBJ_VAL(vd));",
         "    dictSetByCString(cDict, \"_vars\", OBJ_VAL(vd)); /* T32 */", 1),
    ]),
    # -------------------------------------------------- 11. semantic embed ---
    ("src/ai/semantic_ast_embed.c", [
        ("    dictSet(meta, OBJ_VAL(sStr(\"name\")), OBJ_VAL(sStr(ent->name)));",
         "    dictSetByCString(meta, \"name\", OBJ_VAL(sStr(ent->name))); /* T32 */", 1),
        ("    dictSet(meta, OBJ_VAL(sStr(\"type\")), NUMBER_VAL((double)ent->type));",
         "    dictSetByCString(meta, \"type\", NUMBER_VAL((double)ent->type)); /* T32 */", 1),
        ("    dictSet(meta, OBJ_VAL(sStr(\"path\")), OBJ_VAL(sStr(ent->path)));",
         "    dictSetByCString(meta, \"path\", OBJ_VAL(sStr(ent->path))); /* T32 */", 1),
        ("    dictSet(meta, OBJ_VAL(sStr(\"method\")), OBJ_VAL(sStr(ent->method)));",
         "    dictSetByCString(meta, \"method\", OBJ_VAL(sStr(ent->method))); /* T32 */", 1),
        ("    dictSet(meta, OBJ_VAL(sStr(\"file\")), OBJ_VAL(sStr(ent->filePath)));",
         "    dictSetByCString(meta, \"file\", OBJ_VAL(sStr(ent->filePath))); /* T32 */", 1),
        ("    dictSet(meta, OBJ_VAL(sStr(\"line\")), NUMBER_VAL((double)ent->line));",
         "    dictSetByCString(meta, \"line\", NUMBER_VAL((double)ent->line)); /* T32 */", 1),
        ("                    dictSet(pair, OBJ_VAL(sStr(\"client\")), OBJ_VAL(sStr(client->name)));",
         "                    dictSetByCString(pair, \"client\", OBJ_VAL(sStr(client->name))); /* T32 */", 1),
        ("                    dictSet(pair, OBJ_VAL(sStr(\"server\")), OBJ_VAL(sStr(server->name)));",
         "                    dictSetByCString(pair, \"server\", OBJ_VAL(sStr(server->name))); /* T32 */", 1),
        ("                    dictSet(pair, OBJ_VAL(sStr(\"path\")), OBJ_VAL(sStr(client->path)));",
         "                    dictSetByCString(pair, \"path\", OBJ_VAL(sStr(client->path))); /* T32 */", 1),
        ("                    dictSet(pair, OBJ_VAL(sStr(\"method\")), OBJ_VAL(sStr(client->method)));",
         "                    dictSetByCString(pair, \"method\", OBJ_VAL(sStr(client->method))); /* T32 */", 1),
        ("                    dictSet(pair, OBJ_VAL(sStr(\"similarity\")), NUMBER_VAL((double)sim));",
         "                    dictSetByCString(pair, \"similarity\", NUMBER_VAL((double)sim)); /* T32 */", 1),
    ]),
    # ---------------------------------------------------- 12. react_native ---
    ("src/web/react_native.c", [
        ("    dictSet(mod, OBJ_VAL(copyString(\"Platform\", 8)), rnCreatePlatform());",
         "    dictSetByCString(mod, \"Platform\", rnCreatePlatform()); /* T32 */", 1),
        ("    dictSet(mod, OBJ_VAL(copyString(\"Dimensions\", 10)), rnCreateDimensions());",
         "    dictSetByCString(mod, \"Dimensions\", rnCreateDimensions()); /* T32 */", 1),
        ("    dictSet(mod, OBJ_VAL(copyString(\"Alert\", 5)), rnCreateAlert());",
         "    dictSetByCString(mod, \"Alert\", rnCreateAlert()); /* T32 */", 1),
        ("    dictSet(mod, OBJ_VAL(copyString(\"AppRegistry\", 11)), rnCreateAppRegistry());",
         "    dictSetByCString(mod, \"AppRegistry\", rnCreateAppRegistry()); /* T32 */", 1),
    ]),
    # ------------------------------------------------------- 13. nnBitLinear ---
    ("src/ai/nn_extra.c", [
        ("    ObjTensor* weight = tensorRandn(2, shape);\n    weight->requiresGrad = true;\n\n    ObjDict* d = newDict();",
         "    ObjTensor* weight = tensorRandn(2, shape);\n    weight->requiresGrad = true;\n    push(OBJ_VAL(weight)); /* T32: root across dict/keyStr allocations */\n\n    ObjDict* d = newDict();", 1),
        ("    dictSet(d, OBJ_VAL(keyStr(\"in_features\")), INT_VAL(in_f));",
         "    dictSetByCString(d, \"in_features\", INT_VAL(in_f)); /* T32 */", 1),
        ("    dictSet(d, OBJ_VAL(keyStr(\"out_features\")), INT_VAL(out_f));",
         "    dictSetByCString(d, \"out_features\", INT_VAL(out_f)); /* T32 */", 1),
        ("    dictSet(d, OBJ_VAL(keyStr(\"weight\")), OBJ_VAL(weight));",
         "    dictSetByCString(d, \"weight\", OBJ_VAL(weight)); /* T32 */", 1),
        ("    dictSet(d, OBJ_VAL(keyStr(\"parameters\")), OBJ_VAL(p));\n    pop(); pop(); // p, d\n    return OBJ_VAL(d);",
         "    dictSetByCString(d, \"parameters\", OBJ_VAL(p)); /* T32 */\n    pop(); pop(); pop(); // p, d, weight (T32)\n    return OBJ_VAL(d);", 1),
    ]),
    # ------------------------------------------------------- 14. hydration ---
    ("src/web/react_hydration.c", [
        ("    Value htmlVal = reactRenderToStringNative(1, ssrArgs);\n    const char* ssrHtml = IS_STRING(htmlVal) ? AS_STRING(htmlVal)->chars : \"\";",
         "    Value htmlVal = reactRenderToStringNative(1, ssrArgs);\n    push(htmlVal); /* T32: root across qjsStringify/bootstrap GC */\n    const char* ssrHtml = IS_STRING(htmlVal) ? AS_STRING(htmlVal)->chars : \"\";", 1),
        ("    Value jsonPropsVal = qjsStringify(qrt, propsVal, 0);\n    const char* jsonProps = IS_STRING(jsonPropsVal) ? AS_STRING(jsonPropsVal)->chars : \"{}\";",
         "    Value jsonPropsVal = qjsStringify(qrt, propsVal, 0);\n    push(jsonPropsVal); /* T32 */\n    const char* jsonProps = IS_STRING(jsonPropsVal) ? AS_STRING(jsonPropsVal)->chars : \"{}\";", 1),
        ("    char* doc = (char*)malloc(cap);\n    if (!doc) {\n        runtimeError(\"Out of memory allocating hydration document buffer.\");\n        return NONE_VAL;\n    }",
         "    char* doc = (char*)malloc(cap);\n    if (!doc) {\n        pop(); pop(); /* T32: jsonPropsVal, htmlVal */\n        runtimeError(\"Out of memory allocating hydration document buffer.\");\n        return NONE_VAL;\n    }", 1),
        ("        title, ssrHtml, jsonProps, bundleUrl, bundleUrl);\n\n    ObjString* res = takeString(doc, (int)strlen(doc));\n    return OBJ_VAL(res);",
         "        title, ssrHtml, jsonProps, bundleUrl, bundleUrl);\n\n    pop(); pop(); /* T32: jsonPropsVal, htmlVal */\n    ObjString* res = takeString(doc, (int)strlen(doc));\n    return OBJ_VAL(res);", 1),
    ]),
    # ------------------------------------------------------- 15. qjs node ---
    ("src/polyglot/quickjs_bridge_node.c", [
        ("    Value processMod = nodeCreateProcessModule();\n    JSValue processObj = rudyValueToQjs(ctx, processMod);\n    JS_SetPropertyStr(ctx, globalObj, \"process\", processObj);",
         "    Value processMod = nodeCreateProcessModule();\n    push(processMod); /* T32 */\n    JSValue processObj = rudyValueToQjs(ctx, processMod);\n    JS_SetPropertyStr(ctx, globalObj, \"process\", processObj);\n    pop(); /* T32 */", 1),
        ("    Value bufferMod = nodeCreateBufferModule();\n    JSValue bufferObj = rudyValueToQjs(ctx, bufferMod);\n    JS_SetPropertyStr(ctx, globalObj, \"Buffer\", bufferObj);",
         "    Value bufferMod = nodeCreateBufferModule();\n    push(bufferMod); /* T32 */\n    JSValue bufferObj = rudyValueToQjs(ctx, bufferMod);\n    JS_SetPropertyStr(ctx, globalObj, \"Buffer\", bufferObj);\n    pop(); /* T32 */", 1),
    ]),
]


def main():
    total_files = 0
    total_hunks = 0
    failures = []
    for rel, hunks in PATCHES:
        path = ROOT + "\\" + rel.replace("/", "\\")
        try:
            with io.open(path, "r", encoding="utf-8", newline="") as f:
                text = f.read()
        except OSError as e:
            failures.append((rel, "READ FAIL: %s" % e))
            continue
        changed = False
        for old, new, expect in hunks:
            n = text.count(old)
            if n == 0 and new in text:
                continue  # already applied (idempotent rerun)
            if n != expect:
                failures.append((rel, "count=%d expect=%d for: %s..." % (n, expect, old[:70])))
                continue
            text = text.replace(old, new)
            total_hunks += n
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
    print("ROUND1_OK")


if __name__ == "__main__":
    main()

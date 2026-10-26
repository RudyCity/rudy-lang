#!/usr/bin/env python3
"""KI-27 tranche 4c (Task 33 web session): round 2 of the stress-tail fixes.

Round 1 (patch_t33_ki27_4b.py) fixed 7 of the 12 hard-tail suites. This
round addresses the remaining 5 (minus suite 200, deferred):

  24   sqliteExecuteInternal INSERT branch: rowDict is never rooted across
       the VALUES loop (each dictSet's key copyString collects it) and the
       key/value pair is a both-fresh C argument-evaluation window (the
       value copyString sweeps the key before dictSet's own bracket runs).
       The DELETE branch's tNameStr is likewise unrooted across the whole
       WHERE loop and is stored dangling into db->tables; the INSERT store
       path has the same tNameStr window across newList/listAppend.
       Fix: root rowDict + tNameStr; build+push each key before its value.
  192  test_suite_model_export.c: fresh copyCString native args are unrooted
       across torchExportModelNative (the export loads models -> GC).
       Fix: push the fresh arg around the call.
  203  test_suite_model_assembly.c: rmdlArgs[0] is created, then rmdlArgs[1]
       is created (its copyString collects arg0) BEFORE both are pushed.
       Fix: build and push one arg at a time.
  210  builtinList: the iterator returned by builtinIter (C local `it`) is
       unrooted BETWEEN builtinNext calls; listAppend growth collects it
       and the next loop test reads a freed generator.
       Fix: push it for the generator-iterator and sentinel loops.
  200  deferred (functional convergence assertion, no ASan signal).

Idempotent via per-file guards. CRLF-aware. Exit 1 on MISS.
"""
import sys

T = "KI-27 (T33)"

EDITS = []


def E(path, marker, old, new):
    EDITS.append((path, marker, old, new))


FILE_GUARDS = {
    "src/stdlib/builtin_sqlite.c": "root across the VALUES loop",
    "tests/test_suite_model_export.c": "root fresh native args",
    "tests/test_suite_model_assembly.c": "root before building the next fresh arg",
    "src/stdlib/builtin_core.c": "root the iterator across",
}

# ------------------------------------------------------- suite 24: INSERT ---
E("src/stdlib/builtin_sqlite.c", f"{T}: INSERT roots rowDict",
  """            ObjDict* rowDict = newDict();
            int valIdx = 0;""",
  f"""            ObjDict* rowDict = newDict();
            push(OBJ_VAL(rowDict)); /* {T}: root across the VALUES loop */
            int valIdx = 0;""")

E("src/stdlib/builtin_sqlite.c", f"{T}: INSERT str-value key-first",
  """                    if (valIdx >= colCount) { snprintf(autoCol, sizeof(autoCol), "col%d", valIdx + 1); colKey = autoCol; }
                    dictSet(rowDict, OBJ_VAL(copyString(colKey, (int)strlen(colKey))), OBJ_VAL(copyString(strVal, slen)));""",
  f"""                    if (valIdx >= colCount) {{ snprintf(autoCol, sizeof(autoCol), "col%d", valIdx + 1); colKey = autoCol; }}
                    ObjString* colKeyStr = copyString(colKey, (int)strlen(colKey));
                    push(OBJ_VAL(colKeyStr)); /* {T}: key-first (arg-eval window) */
                    dictSet(rowDict, OBJ_VAL(colKeyStr), OBJ_VAL(copyString(strVal, slen)));
                    pop();""")

E("src/stdlib/builtin_sqlite.c", f"{T}: INSERT num-value key-first",
  """                    if (valIdx >= colCount) { snprintf(autoCol, sizeof(autoCol), "col%d", valIdx + 1); colKey = autoCol; }
                    dictSet(rowDict, OBJ_VAL(copyString(colKey, (int)strlen(colKey))), v);""",
  f"""                    if (valIdx >= colCount) {{ snprintf(autoCol, sizeof(autoCol), "col%d", valIdx + 1); colKey = autoCol; }}
                    ObjString* colKeyStr = copyString(colKey, (int)strlen(colKey));
                    push(OBJ_VAL(colKeyStr)); /* {T}: key-first (arg-eval window) */
                    dictSet(rowDict, OBJ_VAL(colKeyStr), v);
                    pop();""")

E("src/stdlib/builtin_sqlite.c", f"{T}: INSERT roots tNameStr + rowDict pop",
  """            ObjString* tNameStr = copyString(tableName, tlen);
            Value tblVal;
            if (tableGet(&db->tables, tNameStr, &tblVal) && IS_LIST(tblVal)) {
                listAppend(AS_LIST(tblVal), OBJ_VAL(rowDict));
            } else {
                ObjList* list = newList();
                listAppend(list, OBJ_VAL(rowDict));
                tableSet(&db->tables, tNameStr, OBJ_VAL(list));
            }
            if (outAffected) *outAffected = 1;""",
  f"""            ObjString* tNameStr = copyString(tableName, tlen);
            push(OBJ_VAL(tNameStr)); /* {T}: root across the store window */
            Value tblVal;
            if (tableGet(&db->tables, tNameStr, &tblVal) && IS_LIST(tblVal)) {{
                listAppend(AS_LIST(tblVal), OBJ_VAL(rowDict));
            }} else {{
                ObjList* list = newList();
                listAppend(list, OBJ_VAL(rowDict));
                tableSet(&db->tables, tNameStr, OBJ_VAL(list));
            }}
            pop(); /* {T}: tNameStr */
            pop(); /* {T}: rowDict */
            if (outAffected) *outAffected = 1;""")

# ------------------------------------------------------- suite 24: DELETE ---
E("src/stdlib/builtin_sqlite.c", f"{T}: DELETE roots tNameStr",
  """        ObjString* tNameStr = copyString(tableName, tlen);
        Value tblVal;
        int count = 0;""",
  f"""        ObjString* tNameStr = copyString(tableName, tlen);
        push(OBJ_VAL(tNameStr)); /* {T}: root across the WHERE loop */
        Value tblVal;
        int count = 0;""")

E("src/stdlib/builtin_sqlite.c", f"{T}: DELETE tNameStr pop",
  """        if (outAffected) *outAffected = count;
        return true;
    }

    if (outAffected) *outAffected = 0;""",
  f"""        pop(); /* {T}: tNameStr */
        if (outAffected) *outAffected = count;
        return true;
    }}

    if (outAffected) *outAffected = 0;""")

# ------------------------------------------------------------- suite 192 ---
E("tests/test_suite_model_export.c", f"{T}: ONNX export args rooted",
  """        Value expArgsOnnx[2] = { baseModel, OBJ_VAL(copyCString("build/test_sym_exp.onnx")) };
        Value resOnnx = torchExportModelNative(2, expArgsOnnx);""",
  f"""        Value expArgsOnnx[2] = {{ baseModel, OBJ_VAL(copyCString("build/test_sym_exp.onnx")) }};
        push(expArgsOnnx[1]); /* {T}: root fresh native args across the call */
        Value resOnnx = torchExportModelNative(2, expArgsOnnx);
        pop();""")

# ------------------------------------------------------------- suite 203 ---
E("tests/test_suite_model_assembly.c", f"{T}: rmdl_to_asm args push-first",
  """    Value rmdlArgs[2] = {
        OBJ_VAL(copyString("build/test_model_export.rmdl", 28)),
        OBJ_VAL(copyString("build/test_converted_native.rasm", 32))
    };
    push(rmdlArgs[0]);
    push(rmdlArgs[1]);""",
  f"""    Value rmdlArgs[2];
    rmdlArgs[0] = OBJ_VAL(copyString("build/test_model_export.rmdl", 28));
    push(rmdlArgs[0]); /* {T}: root before building the next fresh arg */
    rmdlArgs[1] = OBJ_VAL(copyString("build/test_converted_native.rasm", 32));
    push(rmdlArgs[1]);""")

# ------------------------------------------------------------- suite 210 ---
E("src/stdlib/builtin_core.c", f"{T}: builtinList roots generator iterator",
  """            Value it = builtinIter(1, &v);
            if (IS_GENERATOR(it)) {
                ObjGenerator* gen = AS_GENERATOR(it);
                while (!gen->isCompleted) {
                    Value item = builtinNext(1, &it);
                    if (!gen->isCompleted) listAppend(list, item);
                }
            } else if (IS_LIST(it) && it.as.obj != (Obj*)list) {""",
  f"""            Value it = builtinIter(1, &v);
            if (IS_GENERATOR(it)) {{
                push(it); /* {T}: root the iterator across listAppend growths */
                ObjGenerator* gen = AS_GENERATOR(it);
                while (!gen->isCompleted) {{
                    Value item = builtinNext(1, &it);
                    if (!gen->isCompleted) listAppend(list, item);
                }}
                pop();
            }} else if (IS_LIST(it) && it.as.obj != (Obj*)list) {{""")

E("src/stdlib/builtin_core.c", f"{T}: builtinList roots sentinel iterator",
  """            } else if (IS_INSTANCE(it)) {
                Value sentinel = OBJ_VAL(copyString("__STOP__", 8));
                push(sentinel);
                for (;;) {
                    Value callArgs[2] = { it, sentinel };
                    Value item = builtinNext(2, callArgs);
                    if (valuesEqual(item, sentinel)) break;
                    listAppend(list, item);
                }
                pop();""",
  f"""            }} else if (IS_INSTANCE(it)) {{
                Value sentinel = OBJ_VAL(copyString("__STOP__", 8));
                push(sentinel);
                push(it); /* {T}: root the iterator across the loop */
                for (;;) {{
                    Value callArgs[2] = {{ it, sentinel }};
                    Value item = builtinNext(2, callArgs);
                    if (valuesEqual(item, sentinel)) break;
                    listAppend(list, item);
                }}
                pop();
                pop();""")


def apply(path, already, old, new):
    data = open(path, "rb").read().decode("utf-8")
    if already in data:
        print(f"ALREADY {path}: {already}")
        return True
    crlf = "\r\n" in data
    if crlf:
        old = old.replace("\n", "\r\n")
        new = new.replace("\n", "\r\n")
    if old in data:
        data = data.replace(old, new, 1)
        open(path, "wb").write(data.encode("utf-8"))
        print(f"OK{'(crlf)' if crlf else ''} {path}: {already}")
        return True
    print(f"MISS {path}: {already}")
    return False


def main():
    guarded = set()
    for fpath, gmark in FILE_GUARDS.items():
        try:
            data = open(fpath, "rb").read().decode("utf-8")
        except OSError:
            continue
        if gmark in data:
            guarded.add(fpath)
            print(f"GUARD_SKIP {fpath} (tranche marker present)")
    ok = True
    for path, marker, old, new in EDITS:
        if path in guarded:
            continue
        ok &= apply(path, marker, old, new)
    print("ALL_OK" if ok else "HAD_MISS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

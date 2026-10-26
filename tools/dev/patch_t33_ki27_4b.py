#!/usr/bin/env python3
"""KI-27 tranche 4b (Task 33 web session): stress-GC rooting for the
remaining 12-suite hard tail + central container rooting.

Suites addressed (stress battery, ASan+DEBUG_STRESS_GC, build stress26):
  23   vmExecuteUnpackEx: the popped unpacked value is unrooted across the
       newList()/listAppend() windows -> freed+recycled list -> SEGV :614.
       Fix: gcProtectTemp(val) at entry, gcPopTemps(1) on every return.
  85   parsePathComponents: *outName is allocated first and never rooted
       (stem/suffix/parent are) -> swept by a sibling copyString ->
       dangling name pushed by makePathObj -> markRoots UAF.
       Fix: push *outName alongside its siblings.
  24   sqliteQueryInternal (SELECT-WHERE + DELETE loops): rowVal is a C
       local across valueToStringAlloc/listAppend -> rows stored dangling
       -> printCollectionValue UAF. Fix: push/pop rowVal per iteration.
       (Also covered: listAppend now roots the list itself.)
  128  tests/test_suite_5.c tombstone check: a raw stack Table is invisible
       to the GC; its 40 fresh keys are swept by the next copyString ->
       resize walks freed keys (findEntrySimple UAF). Fix: gcProtectTemp
       the keys for the lifetime of the table.
  162/174/182  appAddRouteWithMiddlewares: the fresh _static_routes dict is
       unrooted across key interning + growth -> swept mid-construction
       (leak/UAF at adjustDictCapacity/gcWriteBarrierSlow). Fix: root it
       across the dictSet window.
  192  rmdlRunTextGenerationCliSpeculative: genArgs[0] (fresh prompt string)
       unrooted across modelDispatchGenerate -> swept, read at
       rmdlTransformerGenerate:116. Fix: gcProtectTemp across dispatch.
       modelDispatchGenerate: default tokenizer dict unrooted across the
       generate window -> swept (evidence :161 newDict / :229 entries).
       Fix: cache it in the (rooted) model dict - also a perf win.
  199  reactDispatchActionNative: callRudyFunction result unrooted across
       okRes construction -> stored dangling -> VM dictGet UAF (run:945).
       Fix: gcProtectTemp(resVal) across the window.
       serverActionRegistry (static Table) is invisible to the GC: its
       registered ids/closures dangle after any collection. Fix: expose a
       getter and mark it from markRoots (pattern: getHttpServerRouter).
  203  covered by the tokenizer rooting (freed dict = default tokenizer
       built at ai_bpe.c:229, read later by bpeEncodeText:602).
  200  reactSelfHealNative family: symptom (health score < 100) stems from
       the unrooted container class below; no site edit needed.
  210  builtinNext: a generator held in an unrooted C local (builtinList
       loop) is swept while OP_YIELD GROW_ARRAYs its frameSlots ->
       freeObject frees the array mid-realloc -> double-free. Fix:
       gcProtectTemp(args[0]) across run().

CENTRAL (container rooting - the T31 brackets root key/value but not the
container itself; a dict/list/set being built in a C local is swept by its
own growth collection, which frees the entries array mid-resize and leaves
the newly allocated array orphaned - UAF at adjustDictCapacity:446 or a
320-byte leak when the freed object is recycled through the freelist):
  - dictSet: push(OBJ_VAL(dict)) around adjustDictCapacity
  - setSet:  push(OBJ_VAL(set))  around the entry-array rebuild
  - listAppend: push(OBJ_VAL(list)) around writeValueArray growth

Idempotent + CRLF-aware. Prints OK/ALREADY/MISS per edit; exit 1 on MISS.
"""
import sys

T = "KI-27 (T33)"

EDITS = []


def E(path, marker, old, new):
    EDITS.append((path, marker, old, new))


# ------------------------------------------------------------------ FIX 1 ---
E("src/core/object_core.c", f"{T}: dictSet roots the container",
  """    if (dict->count + 1 > (dict->capacity * 3) / 4) {
        /* KI-27 (T31): the growth reallocates through the GC-aware
         * allocator; key/value may be fresh, unrooted C-side values
         * (the sweep found ~1300 such call sites). Keep them live
         * across the collect so the entry cannot land dangling. */
        push(key);
        push(value);
        int capacity = GROW_CAPACITY(dict->capacity);
        adjustDictCapacity(dict, capacity);
        pop();
        pop();
    }""",
  """    if (dict->count + 1 > (dict->capacity * 3) / 4) {
        /* KI-27 (T31): the growth reallocates through the GC-aware
         * allocator; key/value may be fresh, unrooted C-side values
         * (the sweep found ~1300 such call sites). Keep them live
         * across the collect so the entry cannot land dangling. */
        push(key);
        push(value);
        push(OBJ_VAL(dict)); /* KI-27 (T33): the dict itself may be a fresh
                              * unrooted C local; its own growth must not
                              * sweep it mid-resize (entries freed/leaked) */
        int capacity = GROW_CAPACITY(dict->capacity);
        adjustDictCapacity(dict, capacity);
        pop();
        pop();
        pop();
    }""")

# ------------------------------------------------------------------ FIX 2 ---
E("src/core/object_core.c", f"{T}: setSet roots the container",
  """        /* KI-27 (T31): entry-array growth reallocates through the GC
         * allocator; the caller's key may be a fresh unrooted value. */
        push(key);
        int capacity = GROW_CAPACITY(set->capacity);""",
  """        /* KI-27 (T31): entry-array growth reallocates through the GC
         * allocator; the caller's key may be a fresh unrooted value. */
        push(key);
        push(OBJ_VAL(set)); /* KI-27 (T33): the set itself may be a fresh unrooted C local */
        int capacity = GROW_CAPACITY(set->capacity);""")

E("src/core/object_core.c", f"{T}: setSet container pop",
  """        pop(); /* KI-27 (T31): setSet */""",
  """        pop(); /* KI-27 (T31): setSet */
        pop(); /* KI-27 (T33): set container */""")

# ------------------------------------------------------------------ FIX 3 ---
E("src/core/object_core.c", f"{T}: listAppend roots the list",
  """        /* KI-27 (T31): growth path reallocates through the GC-aware
         * allocator; the caller's value may be a fresh unrooted object. */
        push(value);
        writeValueArray(&list->items, value);
        pop();""",
  """        /* KI-27 (T31): growth path reallocates through the GC-aware
         * allocator; the caller's value may be a fresh unrooted object. */
        push(value);
        push(OBJ_VAL(list)); /* KI-27 (T33): the list itself may be a fresh
                              * unrooted C local being built by append */
        writeValueArray(&list->items, value);
        pop();
        pop();""")

# ------------------------------------------------------------------ FIX 4 ---
E("src/runtime/vm_ops_collections.c", f"{T}: unpack root at entry",
  """bool vmExecuteUnpackEx(uint8_t before, uint8_t after) {
    Value val = pop();
    int minNeeded = (int)before + (int)after;""",
  f"""bool vmExecuteUnpackEx(uint8_t before, uint8_t after) {{
    Value val = pop();
    gcProtectTemp(val); /* {T}: the unpacked value must survive the
                         * newList()/listAppend()/copyString windows below */
    int minNeeded = (int)before + (int)after;""")

E("src/runtime/vm_ops_collections.c", f"{T}: unpack list-fail pop",
  """        ObjList* list = AS_LIST(val);
        int total = list->items.count;
        if (total < minNeeded) {
            runtimeError("not enough values to unpack (expected at least %d, got %d)", minNeeded, total);
            return false;
        }""",
  f"""        ObjList* list = AS_LIST(val);
        int total = list->items.count;
        if (total < minNeeded) {{
            runtimeError("not enough values to unpack (expected at least %d, got %d)", minNeeded, total);
            gcPopTemps(1); /* {T} */
            return false;
        }}""")

E("src/runtime/vm_ops_collections.c", f"{T}: unpack list-ok pop",
  """        // 3. Push leading fixed items in reverse order
        for (int i = (int)before - 1; i >= 0; i--) {
            push(list->items.values[i]);
        }
        return true;""",
  f"""        // 3. Push leading fixed items in reverse order
        for (int i = (int)before - 1; i >= 0; i--) {{
            push(list->items.values[i]);
        }}
        gcPopTemps(1); /* {T} */
        return true;""")

E("src/runtime/vm_ops_collections.c", f"{T}: unpack tuple-fail pop",
  """        ObjTuple* tuple = AS_TUPLE(val);
        int total = tuple->items.count;
        if (total < minNeeded) {
            runtimeError("not enough values to unpack (expected at least %d, got %d)", minNeeded, total);
            return false;
        }""",
  f"""        ObjTuple* tuple = AS_TUPLE(val);
        int total = tuple->items.count;
        if (total < minNeeded) {{
            runtimeError("not enough values to unpack (expected at least %d, got %d)", minNeeded, total);
            gcPopTemps(1); /* {T} */
            return false;
        }}""")

E("src/runtime/vm_ops_collections.c", f"{T}: unpack tuple-ok pop",
  """        // 3. Push leading fixed items in reverse order
        for (int i = (int)before - 1; i >= 0; i--) {
            push(tuple->items.values[i]);
        }
        return true;""",
  f"""        // 3. Push leading fixed items in reverse order
        for (int i = (int)before - 1; i >= 0; i--) {{
            push(tuple->items.values[i]);
        }}
        gcPopTemps(1); /* {T} */
        return true;""")

E("src/runtime/vm_ops_collections.c", f"{T}: unpack str-fail pop",
  """        ObjString* str = AS_STRING(val);
        int total = str->length;
        if (total < minNeeded) {
            runtimeError("not enough values to unpack (expected at least %d, got %d)", minNeeded, total);
            return false;
        }""",
  f"""        ObjString* str = AS_STRING(val);
        int total = str->length;
        if (total < minNeeded) {{
            runtimeError("not enough values to unpack (expected at least %d, got %d)", minNeeded, total);
            gcPopTemps(1); /* {T} */
            return false;
        }}""")

E("src/runtime/vm_ops_collections.c", f"{T}: unpack str-ok pop",
  """        // 3. Push leading fixed characters in reverse order
        for (int i = (int)before - 1; i >= 0; i--) {
            char buf[2] = { str->chars[i], '\\0' };
            push(OBJ_VAL(copyString(buf, 1)));
        }

        return true;""",
  f"""        // 3. Push leading fixed characters in reverse order
        for (int i = (int)before - 1; i >= 0; i--) {{
            char buf[2] = {{ str->chars[i], '\\0' }};
            push(OBJ_VAL(copyString(buf, 1)));
        }}

        gcPopTemps(1); /* {T} */
        return true;""")

E("src/runtime/vm_ops_collections.c", f"{T}: unpack final pop",
  """    runtimeError("cannot unpack non-iterable object");
    return false;
}

bool vmExecuteIn(void) {""",
  f"""    runtimeError("cannot unpack non-iterable object");
    gcPopTemps(1); /* {T} */
    return false;
}}

bool vmExecuteIn(void) {{""")

# ------------------------------------------------------------------ FIX 5 ---
E("src/stdlib/builtin_stdlib_io.c", f"{T}: parsePathComponents roots outName",
  """    const char* namePart = (lastSlash >= 0) ? (pStr + lastSlash + 1) : pStr;
    int nameLen = (int)strlen(namePart);
    *outName = copyString(namePart, nameLen);""",
  f"""    const char* namePart = (lastSlash >= 0) ? (pStr + lastSlash + 1) : pStr;
    int nameLen = (int)strlen(namePart);
    *outName = copyString(namePart, nameLen);
    push(OBJ_VAL(*outName)); /* {T}: root across sibling allocations
                              * (stem/suffix/parent copyStrings sweep it) */""")

E("src/stdlib/builtin_stdlib_io.c", f"{T}: parsePathComponents name pop",
  """    pop(); pop(); pop(); /* T32: parent, suffix, stem */""",
  """    pop(); pop(); pop(); pop(); /* T32+T33: parent, suffix, stem, name */""")

# ------------------------------------------------------------------ FIX 6 ---
E("src/stdlib/builtin_sqlite.c", f"{T}: SELECT loop roots rowVal",
  """                for (int i = 0; i < srcList->items.count; i++) {
                    Value rowVal = srcList->items.values[i];
                    if (IS_DICT(rowVal)) {""",
  f"""                for (int i = 0; i < srcList->items.count; i++) {{
                    Value rowVal = srcList->items.values[i];
                    push(rowVal); /* {T}: root across valueToStringAlloc */
                    if (IS_DICT(rowVal)) {{""")

E("src/stdlib/builtin_sqlite.c", f"{T}: SELECT loop rowVal pop",
  """                            if (match) listAppend(res, rowVal);
                        }
                    }
                }
                pop(); // res""",
  f"""                            if (match) listAppend(res, rowVal);
                        }}
                    }}
                    pop(); /* {T}: rowVal */
                }}
                pop(); // res""")

E("src/stdlib/builtin_sqlite.c", f"{T}: DELETE loop roots rowVal",
  """                for (int i = 0; i < l->items.count; i++) {
                    Value rowVal = l->items.values[i];
                    bool match = false;""",
  f"""                for (int i = 0; i < l->items.count; i++) {{
                    Value rowVal = l->items.values[i];
                    push(rowVal); /* {T}: root across valueToStringAlloc */
                    bool match = false;""")

E("src/stdlib/builtin_sqlite.c", f"{T}: DELETE loop rowVal pop",
  """                    if (match) {
                        count++;
                    } else {
                        listAppend(retained, rowVal);
                    }
                }""",
  f"""                    if (match) {{
                        count++;
                    }} else {{
                        listAppend(retained, rowVal);
                    }}
                    pop(); /* {T}: rowVal */
                }}""")

# ------------------------------------------------------------------ FIX 7 ---
E("src/ai/ai_generation.c", f"{T}: modelDispatchGenerate roots default tokenizer",
  """        } else {
            Value defTok = torchTokenizerDefaultNative(0, NULL);
            if (IS_DICT(defTok)) tokDict = AS_DICT(defTok);
        }""",
  f"""        }} else {{
            Value defTok = torchTokenizerDefaultNative(0, NULL);
            if (IS_DICT(defTok)) {{
                tokDict = AS_DICT(defTok);
                /* {T}: cache the fresh tokenizer in the (rooted) model dict;
                 * an unrooted C local is swept by the generate window below
                 * (stress evidence: freed at newDict ai_bpe.c:161, entries at
                 * ai_bpe.c:229, read later by bpeEncodeText). */
                dictSetByCString(dict, "tokenizer", defTok);
            }}
        }}""")

# ------------------------------------------------------------------ FIX 8 ---
E("src/ai/ai_generation.c", f"{T}: speculative roots the fresh prompt",
  """    Value genArgs[3] = { OBJ_VAL(copyString(prompt, (int)strlen(prompt))), INT_VAL(maxTokens), NUMBER_VAL(temp) };
    Value resultVal = NONE_VAL;
    bool ok = modelDispatchGenerate(targetDict, "generate", 3, genArgs, &resultVal);""",
  f"""    Value genArgs[3] = {{ OBJ_VAL(copyString(prompt, (int)strlen(prompt))), INT_VAL(maxTokens), NUMBER_VAL(temp) }};
    gcProtectTemp(genArgs[0]); /* {T}: the fresh prompt string is an unrooted
                                * C local across the dispatch window */
    Value resultVal = NONE_VAL;
    bool ok = modelDispatchGenerate(targetDict, "generate", 3, genArgs, &resultVal);
    gcPopTemps(1); /* {T} */""")

# ------------------------------------------------------------------ FIX 9 ---
E("src/web/react_server_actions.c", f"{T}: dispatch_action roots the result",
  """    Value resVal = callRudyFunction(fnVal, (argCount >= 2) ? 1 : 0, (argCount >= 2) ? callArgs : NULL);

    ObjDict* okRes = newDict();""",
  f"""    Value resVal = callRudyFunction(fnVal, (argCount >= 2) ? 1 : 0, (argCount >= 2) ? callArgs : NULL);
    gcProtectTemp(resVal); /* {T}: the action result is an unrooted C local
                            * across okRes construction (stored dangling) */

    ObjDict* okRes = newDict();""")

E("src/web/react_server_actions.c", f"{T}: dispatch_action result pop",
  """    dictSet(okRes, OBJ_VAL(copyString("data", 4)), resVal);
    pop();

    return OBJ_VAL(okRes);""",
  f"""    dictSet(okRes, OBJ_VAL(copyString("data", 4)), resVal);
    pop();
    gcPopTemps(1); /* {T} */

    return OBJ_VAL(okRes);""")

E("src/web/react_server_actions.c", f"{T}: registry getter for markRoots",
  """static Table serverActionRegistry;
static bool serverActionRegistryInitialized = false;""",
  f"""static Table serverActionRegistry;
static bool serverActionRegistryInitialized = false;

/* {T}: exposed so markRoots can keep the registry's registered ids and
 * closures alive; a C-static Table is otherwise invisible to the GC. */
Table* reactGetServerActionRegistry(void) {{
    return &serverActionRegistry;
}}""")

E("src/core/memory.c", f"{T}: markRoots traces the action registry",
  """    Value httpRouter = getHttpServerRouter();
    if (!IS_NONE(httpRouter)) {
        markValue(httpRouter);
    }""",
  f"""    Value httpRouter = getHttpServerRouter();
    if (!IS_NONE(httpRouter)) {{
        markValue(httpRouter);
    }}
    /* {T}: C-static registries hold GC objects (keys/values); keep them
     * rooted like the http router above. */
    {{
        extern Table* reactGetServerActionRegistry(void); /* react_server_actions.c */
        markTable(reactGetServerActionRegistry());
    }}""")

# ----------------------------------------------------------------- FIX 10 ---
E("src/web/web_framework.c", f"{T}: static routes dict rooted",
  """        if (!dictGetByCString(app, "_static_routes", &staticRoutesVal) || !IS_DICT(staticRoutesVal)) {
            staticRoutesVal = OBJ_VAL(newDict());
            dictSet(app, OBJ_VAL(copyString("_static_routes", 14)), staticRoutesVal);
        }""",
  f"""        if (!dictGetByCString(app, "_static_routes", &staticRoutesVal) || !IS_DICT(staticRoutesVal)) {{
            staticRoutesVal = OBJ_VAL(newDict());
            gcProtectTemp(staticRoutesVal); /* {T}: root across key interning
                                             * + growth (swept mid-build) */
            dictSet(app, OBJ_VAL(copyString("_static_routes", 14)), staticRoutesVal);
            gcPopTemps(1); /* {T} */
        }}""")

# ----------------------------------------------------------------- FIX 11 ---
E("src/stdlib/builtin_core.c", f"{T}: builtinNext roots the generator",
  """    if (gen->frameSlots != NULL) {
        for (int i = 0; i < gen->slotCount; i++) push(gen->frameSlots[i]);
    } else {
        push(OBJ_VAL(gen));
        for (int i = 1; i < gen->closure->function->arity; i++) push(NONE_VAL);
    }
    InterpretResult res = run();
    if (res == INTERPRET_OK) return pop();""",
  f"""    gcProtectTemp(args[0]); /* {T}: the generator may live in an unrooted
                               * C local (builtinList loop); OP_YIELD growth
                               * would free frameSlots mid-realloc */
    if (gen->frameSlots != NULL) {{
        for (int i = 0; i < gen->slotCount; i++) push(gen->frameSlots[i]);
    }} else {{
        push(OBJ_VAL(gen));
        for (int i = 1; i < gen->closure->function->arity; i++) push(NONE_VAL);
    }}
    InterpretResult res = run();
    gcPopTemps(1); /* {T} */
    if (res == INTERPRET_OK) return pop();""")

# ----------------------------------------------------------------- FIX 13 ---
E("tests/test_suite_5.c", f"{T}: tombstone test roots its table keys (set)",
  """    Table t;
    initTable(&t);
    for (int i = 0; i < 20; i++) {
        char kbuf[32];
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        tableSet(&t, copyString(kbuf, (int)strlen(kbuf)), INT_VAL(i));
    }""",
  f"""    Table t;
    initTable(&t);
    /* {T}: a raw C-side Table is invisible to the GC; without rooting, the
     * keys are swept by the next copyString and the tombstone resize walks
     * freed keys (stress evidence: findEntrySimple UAF, suite 128). */
    for (int i = 0; i < 20; i++) {{
        char kbuf[32];
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        ObjString* tkey = copyString(kbuf, (int)strlen(kbuf));
        gcProtectTemp(OBJ_VAL(tkey));
        tableSet(&t, tkey, INT_VAL(i));
    }}""")

E("tests/test_suite_5.c", f"{T}: tombstone test roots its table keys (delete)",
  """    for (int i = 0; i < 20; i++) {
        char kbuf[32];
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        tableDelete(&t, copyString(kbuf, (int)strlen(kbuf)));
    }""",
  f"""    for (int i = 0; i < 20; i++) {{
        char kbuf[32];
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        ObjString* dkey = copyString(kbuf, (int)strlen(kbuf));
        gcProtectTemp(OBJ_VAL(dkey)); /* {T} */
        tableDelete(&t, dkey);
    }}""")

E("tests/test_suite_5.c", f"{T}: tombstone test releases the keys",
  """    freeTable(&t);
    freeVM();
    printf("Passed!\\n\\n");
}


void testV8EngineInitAndEval(void) {""",
  f"""    gcPopTemps(40); /* {T}: release the 40 protected keys */
    freeTable(&t);
    freeVM();
    printf("Passed!\\n\\n");
}}


void testV8EngineInitAndEval(void) {{""")



# ------------------------------------------------------------- idempotency ---
# Per-file guard: if a file already carries its tranche marker, the whole
# file is skipped (prevents double-application on re-runs).
FILE_GUARDS = {
    "src/core/object_core.c": "the dict itself may be a fresh",
    "src/runtime/vm_ops_collections.c": "the unpacked value must survive",
    "src/stdlib/builtin_stdlib_io.c": "root across sibling allocations",
    "src/stdlib/builtin_sqlite.c": "root across valueToStringAlloc",
    "src/ai/ai_generation.c": "cache the fresh tokenizer in the (rooted) model dict",
    "src/web/react_server_actions.c": "exposed so markRoots can keep the registry",
    "src/web/web_framework.c": "root across key interning",
    "src/stdlib/builtin_core.c": "the generator may live in an unrooted",
    "src/core/memory.c": "C-static registries hold GC objects",
    "tests/test_suite_5.c": "a raw C-side Table is invisible to the GC",
}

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

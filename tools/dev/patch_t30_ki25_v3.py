#!/usr/bin/env python3
"""Task 30 / KI-25 follow-up (KI-27 class): root the two runtime
construction windows that DEBUG_STRESS_GC now reaches.

With the boot window guarded (v1+v2), stress-GC boots and executes - and
immediately exposes the next two unrooted-temporary windows, proven by
ASan+stress (build/zai/rudy30_test_stress_asan):

  1. exceptions.c baseExceptionInit - tableSet(&self->fields,
     copyString("args"/"message"/"__notes__"/"__cause__"/"__context__"), ...)
     with fresh, unrooted keys (and an unrooted "message" value). Crash:
     heap-use-after-free in findEntry (table.c:20) <- tableSet <-
     baseExceptionInit:17 <- newExceptionInstance <- runtimeError
     (vm_core.c:90) <- vmExecuteDivide - i.e. every raise of an exception
     with a message under stress.

  2. object_core.c newClass - klass->mro = ALLOCATE(ObjClass*, 1) runs
     AFTER the class is linked into vm.objects but BEFORE any root
     reaches it; a forced GC there sweeps the half-built class and the
     NEXT GC hits the corrupted vm.objects node (ASan dies inside its
     own quarantine CAS on the double free). Crash site: suite 184
     class-statement path (vm.c:699 -> newClass).

Fix = the file-local canonical discipline already used for values in
these very functions: push() the temporary, tableSet/construct, pop().
Every added push/pop is pair-balanced, so the net VM-stack effect for
all callers is zero.
"""
import sys

REPO = "G:/project/rudy-lang" if sys.platform == "win32" else "/mnt/g/project/rudy-lang"
import os
os.chdir(REPO)


def patch(path, edits):
    with open(path, "r", encoding="utf-8", newline="") as f:
        src = f.read()
    for old, new in edits:
        n = src.count(old)
        if n != 1:
            print(f"ABORT: {path}: anchor found {n}x (expected 1):")
            print("  " + old[:100].replace("\n", "\\n"))
            sys.exit(1)
        src = src.replace(old, new)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(src)
    print(f"PATCHED {path}: {len(edits)} edit(s)")


EXC_OLD = """\
    tableSet(&self->fields, copyString("args", 4), OBJ_VAL(argList));
    pop();

    if (argCount > 1) {
        char* msg = valueToStringAlloc(args[1]);
        tableSet(&self->fields, copyString("message", 7), OBJ_VAL(copyString(msg ? msg : "", (int)strlen(msg ? msg : ""))));
        if (msg) free(msg);
    } else {
        tableSet(&self->fields, copyString("message", 7), OBJ_VAL(copyString("", 0)));
    }

    ObjList* notes = newList();
    push(OBJ_VAL(notes));
    tableSet(&self->fields, copyString("__notes__", 9), OBJ_VAL(notes));
    pop();

    tableSet(&self->fields, copyString("__cause__", 9), NONE_VAL);
    tableSet(&self->fields, copyString("__context__", 11), NONE_VAL);
"""

EXC_NEW = """\
    /* KI-25 follow-up (KI-27 class): tableSet's adjustCapacity can force a
     * GC that sweeps a fresh, not-yet-stored key (DEBUG_STRESS_GC proved
     * this on the "args" entry: heap-use-after-free in findEntry via
     * runtimeError -> newExceptionInstance -> baseExceptionInit). The
     * values were already rooted by the pushes below/above; root every
     * key - and the message value - the same way. All pushes are
     * pair-balanced, so the net stack effect for callers is zero. */
    ObjString* argsKey = copyString("args", 4);
    push(OBJ_VAL(argsKey));
    tableSet(&self->fields, argsKey, OBJ_VAL(argList));
    pop();
    pop();

    if (argCount > 1) {
        char* msg = valueToStringAlloc(args[1]);
        ObjString* messageKey = copyString("message", 7);
        push(OBJ_VAL(messageKey));
        ObjString* messageStr = copyString(msg ? msg : "", (int)strlen(msg ? msg : ""));
        push(OBJ_VAL(messageStr));
        tableSet(&self->fields, messageKey, OBJ_VAL(messageStr));
        pop();
        pop();
        if (msg) free(msg);
    } else {
        ObjString* messageKey = copyString("message", 7);
        push(OBJ_VAL(messageKey));
        ObjString* messageStr = copyString("", 0);
        push(OBJ_VAL(messageStr));
        tableSet(&self->fields, messageKey, OBJ_VAL(messageStr));
        pop();
        pop();
    }

    ObjList* notes = newList();
    push(OBJ_VAL(notes));
    ObjString* notesKey = copyString("__notes__", 9);
    push(OBJ_VAL(notesKey));
    tableSet(&self->fields, notesKey, OBJ_VAL(notes));
    pop();
    pop();

    ObjString* causeKey = copyString("__cause__", 9);
    push(OBJ_VAL(causeKey));
    tableSet(&self->fields, causeKey, NONE_VAL);
    pop();

    ObjString* contextKey = copyString("__context__", 11);
    push(OBJ_VAL(contextKey));
    tableSet(&self->fields, contextKey, NONE_VAL);
    pop();
"""

patch("src/core/exceptions.c", [(EXC_OLD, EXC_NEW)])

CLS_OLD = """\
ObjClass* newClass(ObjString* name) {
    ObjClass* klass = ALLOCATE_OBJ(ObjClass, OBJ_CLASS);
    klass->name = name;
    initTable(&klass->methods);
    klass->superclass = NULL;
    klass->bases = NULL;
    klass->baseCount = 0;
    klass->mro = ALLOCATE(ObjClass*, 1);
    klass->mro[0] = klass;
    klass->mroCount = 1;
    klass->initializer = NULL;
    return klass;
}"""

CLS_NEW = """\
ObjClass* newClass(ObjString* name) {
    ObjClass* klass = ALLOCATE_OBJ(ObjClass, OBJ_CLASS);
    /* KI-25 follow-up (KI-27 class): the mro array is allocated AFTER the
     * class is linked into vm.objects but BEFORE any root reaches it - a
     * forced GC there sweeps the half-built class and the next GC walks
     * the corrupted vm.objects node (DEBUG_STRESS_GC proved this in
     * suite 184's class-statement path). Root the class for the whole
     * construction window; the push/pop pair is balanced so every caller
     * sees an unchanged stack (same discipline the string/intern
     * constructors in this file already follow). */
    push(OBJ_VAL(klass));
    klass->name = name;
    initTable(&klass->methods);
    klass->superclass = NULL;
    klass->bases = NULL;
    klass->baseCount = 0;
    klass->mro = ALLOCATE(ObjClass*, 1);
    klass->mro[0] = klass;
    klass->mroCount = 1;
    klass->initializer = NULL;
    pop();
    return klass;
}"""

patch("src/core/object_core.c", [(CLS_OLD, CLS_NEW)])

print("KI25_V3_DONE")

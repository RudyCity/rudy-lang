#!/usr/bin/env python3
"""Task 30 / KI-25 follow-up v4 (KI-27 class): root the raise path.

Evidence chain (ASan+stress, build/zai/rudy30_test_stress_asan):

    vmExecuteDivide (ZeroDivisionError)
      -> runtimeError (vm_core.c:92)
         -> newExceptionInstance returns the instance UNROOTED
            (its internal push/pop pair is balanced before return)
      -> raiseException (vm_core.c:24)
         -> vmRecordTraceback(exceptionVal)   <-- exception still unrooted
             -> dictSet -> adjustDictCapacity -> forced GC -> sweep frees
                the 64-byte exception instance -> hashValue reads it
                (heap-use-after-free, object.h:444 via dictSet)

Native builds fail SILENTLY instead: the handler search/propagation runs
with a freed instance, the except never matches, and the trace-jit T4
scenario ends with res=0 (neither the loop tail nor the handler ran).

Fix (canonical rooting, matches the push/pop discipline already used for
tbList and frameDict in this very code):

  1. raiseException(): push(exceptionVal) before vmRecordTraceback. Both
     exit paths reset the stack (handler match restores stackTop then
     re-pushes the exception; unhandled path ends in resetStack()), so no
     balanced pop is needed and every caller-visible behavior is intact.
  2. vmRecordTraceback(): root the per-frame dict keys/values ("file",
     "line", "name") and the final "__traceback__" key around the
     dictSet/tableSet calls that can force a GC.

vm.lastTraceback itself is already a GC root (markValue in markRoots,
memory.c:565) - verified, no change needed there.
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


patch("src/runtime/vm_core.c", [
    (
        """void raiseException(Value exceptionVal) {
    // Record execution traceback and active exception before handler search
    vmRecordTraceback(exceptionVal);""",
        """void raiseException(Value exceptionVal) {
    /* KI-25 follow-up (KI-27 class): the incoming exception is not rooted
     * yet - runtimeError() receives it straight from newExceptionInstance(),
     * whose internal root is popped before returning. vmRecordTraceback()
     * then allocates (traceback list + per-frame dicts), and under
     * DEBUG_STRESS_GC the very first dictSet growth sweeps the instance:
     * the raise continues with a freed exception (native builds lose the
     * exception silently - trace-jit T4 ended with res=0; ASan reports
     * heap-use-after-free in hashValue via dictSet). Root it for the
     * whole raise window. Both exit paths reset the stack - the handler
     * match restores stackTop before re-pushing the exception, the
     * unhandled path ends in resetStack() - so no balanced pop is needed. */
    push(exceptionVal);

    // Record execution traceback and active exception before handler search
    vmRecordTraceback(exceptionVal);""",
    ),
])

patch("src/core/exceptions.c", [
    (
        """        ObjDict* frameDict = newDict();
        push(OBJ_VAL(frameDict));
        dictSet(frameDict, OBJ_VAL(copyString("file", 4)), OBJ_VAL(copyString(filename, (int)strlen(filename))));
        dictSet(frameDict, OBJ_VAL(copyString("line", 4)), INT_VAL(line));
        dictSet(frameDict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(fnName, (int)strlen(fnName))));
        listAppend(tbList, OBJ_VAL(frameDict));
        pop(); // frameDict""",
        """        ObjDict* frameDict = newDict();
        push(OBJ_VAL(frameDict));
        /* KI-25 follow-up (KI-27 class): dictSet growth can force a GC that
         * sweeps fresh, not-yet-stored keys and values - root each
         * temporary the same way frameDict itself already is. Every
         * push/pop pair brackets the dictSet that consumes the value. */
        ObjString* fileKey = copyString("file", 4);
        push(OBJ_VAL(fileKey));
        ObjString* fileVal = copyString(filename, (int)strlen(filename));
        push(OBJ_VAL(fileVal));
        dictSet(frameDict, OBJ_VAL(fileKey), OBJ_VAL(fileVal));
        pop();
        pop();
        ObjString* lineKey = copyString("line", 4);
        push(OBJ_VAL(lineKey));
        dictSet(frameDict, OBJ_VAL(lineKey), INT_VAL(line));
        pop();
        ObjString* nameKey = copyString("name", 4);
        push(OBJ_VAL(nameKey));
        ObjString* nameVal = copyString(fnName, (int)strlen(fnName));
        push(OBJ_VAL(nameVal));
        dictSet(frameDict, OBJ_VAL(nameKey), OBJ_VAL(nameVal));
        pop();
        pop();
        listAppend(tbList, OBJ_VAL(frameDict));
        pop(); // frameDict""",
    ),
    (
        """    if (IS_INSTANCE(exVal)) {
        tableSet(&AS_INSTANCE(exVal)->fields, copyString("__traceback__", 13), vm.lastTraceback);
    }
}""",
        """    if (IS_INSTANCE(exVal)) {
        /* KI-25 follow-up (KI-27 class): same fresh-key hazard as above;
         * exVal itself is rooted by raiseException()'s prologue push. */
        ObjString* tbKey = copyString("__traceback__", 13);
        push(OBJ_VAL(tbKey));
        tableSet(&AS_INSTANCE(exVal)->fields, tbKey, vm.lastTraceback);
        pop();
    }
}""",
    ),
])

print("KI25_V4_DONE")

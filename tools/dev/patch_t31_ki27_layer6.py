#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 6: runtime hot-path construction windows.

Sites (each proven or directly implicated by the stress suite-184 onion):
  1. vmSetupCallFrame generator path (vm_call.c): newGenerator() returned
     unrooted, then ALLOCATE(frameSlots) GC'd it before the field landed
     - the UAF WRITE at vm_call.c:17 from the stress run.
  2. callValue OBJ_INSTANCE (vm_call.c): cName fresh, then fName's
     interning allocation can sweep it before the MRO lookup loop.
  3. vmExecuteImport (vm_ops_import.c): topName fresh across
     newModule()'s allocation; the synthetic parent module's name and
     both tableSet targets would dangle.
  4. import __file__ tableSet (vm_ops_import.c): both-fresh tableSet
     (key interned, value freshly built) - the between-args window.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARK = "KI-27 (T31)"


def patch(path, hunks):
    full = os.path.join(ROOT, path)
    with open(full, encoding="utf-8", newline="") as f:
        text = f.read()
    orig = text
    crlf = "\r\n" in text
    for i, (old, new, what) in enumerate(hunks):
        key_lines = [l for l in new.split("\n") if MARK in l]
        if key_lines and all(k in text for k in key_lines):
            print("  [skip] %s (%s)" % (path, what))
            continue
        old_m = old.replace("\n", "\r\n") if crlf else old
        new_m = new.replace("\n", "\r\n") if crlf else new
        n = text.count(old_m)
        assert n == 1, "%s: hunk %d (%s) matched %d times, expected 1" % (
            path, i + 1, what, n)
        text = text.replace(old_m, new_m, 1)
        print("  [ ok ] %s (%s)" % (path, what))
    if text != orig:
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print("  wrote %s" % path)
    else:
        print("  no changes to %s" % path)


H_VM_CALL = [
    (
        """    if (closure->function->isGenerator) {
        ObjGenerator* gen = newGenerator(closure);
        gen->slotCount = totalSlots + 1;
        gen->frameSlots = ALLOCATE(Value, gen->slotCount);
        for (int i = 0; i < gen->slotCount; i++) {
            gen->frameSlots[i] = vm.stackTop[-gen->slotCount + i];
        }
        vm.stackTop -= (totalSlots + 1);
        push(OBJ_VAL(gen));
        return true;
    }
""",
        """    if (closure->function->isGenerator) {
        /* KI-27 (T31): the old order created the generator unrooted and
         * then allocated frameSlots - a GC in that window swept the
         * generator before gen->frameSlots landed (stress UAF write).
         * Copy the slot window into raw memory first (GC-invisible),
         * then create, root and fill the generator. Final stack state
         * is identical to the original sequence. */
        int genSlotCount = totalSlots + 1;
        Value* genSlots = ALLOCATE(Value, genSlotCount);
        for (int i = 0; i < genSlotCount; i++) {
            genSlots[i] = vm.stackTop[-genSlotCount + i];
        }
        ObjGenerator* gen = newGenerator(closure);
        push(OBJ_VAL(gen));
        gen->slotCount = genSlotCount;
        gen->frameSlots = genSlots;
        vm.stackTop -= genSlotCount;
        return true;
    }
""",
        "generator setup reorder",
    ),
    (
        """                ObjInstance* inst = AS_INSTANCE(callee);
                ObjClass* k = inst->klass;
                ObjString* cName = copyString("__call__", 8);
                ObjString* fName = copyString("forward", 7);
                Value m = NONE_VAL;
                for (int _idx = 0; _idx < k->mroCount; _idx++) {
                    ObjClass* current_k = k->mro[_idx];
                    if (tableGet(&current_k->methods, cName, &m) || tableGet(&current_k->methods, fName, &m)) {
                        vm.stackTop[-argCount - 1] = callee;
                        if (IS_CLOSURE(m)) return vmCall(AS_CLOSURE(m), argCount);
                        if (IS_NATIVE(m)) return invokeNativeMethod(AS_NATIVE(m), argCount);
                        break;
                    }
                }
                break;
""",
        """                ObjInstance* inst = AS_INSTANCE(callee);
                ObjClass* k = inst->klass;
                /* KI-27 (T31): root both lookup keys - fName's interning
                 * allocation can otherwise sweep the fresh cName before
                 * the MRO loop reads it. Popped before the stack fixup
                 * so vm.stackTop[-argCount-1] still addresses callee. */
                ObjString* cName = copyString("__call__", 8);
                push(OBJ_VAL(cName));
                ObjString* fName = copyString("forward", 7);
                push(OBJ_VAL(fName));
                Value m = NONE_VAL;
                for (int _idx = 0; _idx < k->mroCount; _idx++) {
                    ObjClass* current_k = k->mro[_idx];
                    if (tableGet(&current_k->methods, cName, &m) || tableGet(&current_k->methods, fName, &m)) {
                        pop(); /* fName */
                        pop(); /* cName */
                        vm.stackTop[-argCount - 1] = callee;
                        if (IS_CLOSURE(m)) return vmCall(AS_CLOSURE(m), argCount);
                        if (IS_NATIVE(m)) return invokeNativeMethod(AS_NATIVE(m), argCount);
                        break;
                    }
                }
                pop(); /* fName */
                pop(); /* cName */
                break;
""",
        "callValue instance __call__/forward key rooting",
    ),
]

H_VM_IMPORT = [
    (
        """        int prefixLen = (int)(dot - name->chars);
        ObjString* topName = copyString(name->chars, prefixLen);
        Value topModVal;
        ObjModule* topMod;
        if (tableGet(&vm.modules, topName, &topModVal) && IS_MODULE(topModVal)) {
            topMod = AS_MODULE(topModVal);
        } else {
            // No parent package module loaded (plain pkg/mod.rdy file):
            // create a synthetic parent to hold the submodule attribute.
            topMod = newModule(topName);
            tableSet(&vm.modules, topName, OBJ_VAL(topMod));
        }
        tableSet(curGlobals, topName, OBJ_VAL(topMod));
""",
        """        int prefixLen = (int)(dot - name->chars);
        ObjString* topName = copyString(name->chars, prefixLen);
        /* KI-27 (T31): root the fresh name across newModule()'s
         * allocation - otherwise the synthetic parent's name and both
         * tableSet targets dangle after a mid-construction GC. */
        push(OBJ_VAL(topName));
        Value topModVal;
        ObjModule* topMod;
        if (tableGet(&vm.modules, topName, &topModVal) && IS_MODULE(topModVal)) {
            topMod = AS_MODULE(topModVal);
        } else {
            // No parent package module loaded (plain pkg/mod.rdy file):
            // create a synthetic parent to hold the submodule attribute.
            topMod = newModule(topName);
            tableSet(&vm.modules, topName, OBJ_VAL(topMod));
        }
        tableSet(curGlobals, topName, OBJ_VAL(topMod));
        pop(); /* topName */
""",
        "vmExecuteImport topName rooting",
    ),
    (
        """            tableSet(&module->globals, copyString("__file__", 8), OBJ_VAL(copyString(resolvedPath, (int)strlen(resolvedPath))));
""",
        """            {   /* KI-27 (T31): key-first rooting - the value's
                 * construction allocates after the key is interned. */
                ObjString* fileKey = copyString("__file__", 8);
                push(OBJ_VAL(fileKey));
                tableSet(&module->globals, fileKey, OBJ_VAL(copyString(resolvedPath, (int)strlen(resolvedPath))));
                pop();
            }
""",
        "import __file__ key-first rooting",
    ),
]


def main():
    print("patch_t31_ki27_layer6: runtime hot-path windows")
    patch(os.path.join("src", "runtime", "vm_call.c"), H_VM_CALL)
    patch(os.path.join("src", "runtime", "vm_ops_import.c"), H_VM_IMPORT)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

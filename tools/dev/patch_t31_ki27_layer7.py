#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 7: root the OP_CALL_KW kwargs dict.

vmExecuteCallKw pops the kwargs dict into a C local at entry and then
allocates (userKwargs newDict, newInstance, delegate paths, error
formatting) while it is the ONLY reference - a GC in any of those
windows sweeps it and the matching loop reads freed entries (stress:
UAF READ at vm_call.c:914, fn->paramNames compare loop).

Fix: a VM-slot root in the codebase's established lastTraceback style -
the slot is marked unconditionally by markRoots and overwritten by each
OP_CALL_KW, so at most ONE dict (the most recent) is retained between
calls; no stack-layout change, no exit discipline. vmExecuteCallKw sets
it right after the IS_DICT validation.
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


H_VM_H = [
    (
        """    Value activeExceptionStack[32];
    int activeExceptionCount;
    Value lastTraceback;
    bool exceptionRaised;
""",
        """    Value activeExceptionStack[32];
    int activeExceptionCount;
    Value lastTraceback;
    /* KI-27 (T31): the kwargs dict of the most recent OP_CALL_KW. It is
     * popped into a C local by vmExecuteCallKw and would otherwise be
     * unrooted across that function's allocations. Marked
     * unconditionally like lastTraceback; each call overwrites it, so
     * retention is bounded to the single most recent dict. */
    Value kwCallDict;
    bool exceptionRaised;
""",
        "VM struct kwCallDict slot",
    ),
]

H_MEMORY = [
    (
        """    markValue(vm.lastTraceback);
""",
        """    markValue(vm.lastTraceback);
    markValue(vm.kwCallDict); /* KI-27 (T31): OP_CALL_KW root */
""",
        "markRoots kwCallDict",
    ),
]

H_VM_CORE = [
    (
        """    vm.lastTraceback = NONE_VAL;
""",
        """    vm.lastTraceback = NONE_VAL;
    vm.kwCallDict = NONE_VAL; /* KI-27 (T31) */
""",
        "initVM kwCallDict init",
    ),
]

H_VM_CALL = [
    (
        """    ObjDict* kwDict = AS_DICT(kwVal);
    Value callee = vm.stackTop[-posArgCount - 1];
    bool isBoundMethod = false;
""",
        """    ObjDict* kwDict = AS_DICT(kwVal);
    /* KI-27 (T31): kwDict is popped into this C local and every later
     * allocation (userKwargs, newInstance, delegate paths) can GC it -
     * park it in the VM-slot root (overwritten by the next OP_CALL_KW,
     * so retention is bounded; see vm.h). */
    vm.kwCallDict = kwVal;
    Value callee = vm.stackTop[-posArgCount - 1];
    bool isBoundMethod = false;
""",
        "vmExecuteCallKw root parking",
    ),
]


def main():
    print("patch_t31_ki27_layer7: kwargs dict VM-slot root")
    patch(os.path.join("include", "rudy", "runtime", "vm.h"), H_VM_H)
    patch(os.path.join("src", "core", "memory.c"), H_MEMORY)
    patch(os.path.join("src", "runtime", "vm_core.c"), H_VM_CORE)
    patch(os.path.join("src", "runtime", "vm_call.c"), H_VM_CALL)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

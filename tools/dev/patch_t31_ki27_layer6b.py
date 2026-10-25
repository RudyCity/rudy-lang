#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 6b: fix the generator reorder stack discipline.

Layer 6's generator hunk pushed gen BEFORE popping the slot window, so
`stackTop -= genSlotCount` removed the generator and left the callee on
the stack - `next(g)` then received a closure ("next() requires a
generator", suite 184 script line 314, normal AND stress mode).

Correct order (allocation+copy hoisted, stack sequence unchanged from
the original): copy window into raw memory, create the generator (GC
safe - closure/args still on stack), pop the window, push the generator,
assign fields (no allocation in between).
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
        """        ObjGenerator* gen = newGenerator(closure);
        push(OBJ_VAL(gen));
        gen->slotCount = genSlotCount;
        gen->frameSlots = genSlots;
        vm.stackTop -= genSlotCount;
        return true;
""",
        """        ObjGenerator* gen = newGenerator(closure);
        /* KI-27 (T31) 6b: pop the window BEFORE pushing the generator -
         * the 6a order popped gen itself and left the callee on the
         * stack (next() saw a closure, suite 184 line 314). */
        vm.stackTop -= genSlotCount;
        push(OBJ_VAL(gen));
        gen->slotCount = genSlotCount;
        gen->frameSlots = genSlots;
        return true;
""",
        "generator pop-before-push fix",
    ),
]


def main():
    print("patch_t31_ki27_layer6b: generator stack discipline fix")
    patch(os.path.join("src", "runtime", "vm_call.c"), H_VM_CALL)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

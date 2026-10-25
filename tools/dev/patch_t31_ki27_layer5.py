#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 5: non-atomic live-object field mutation in the
inheritance path.

vmExecuteInherit assigned baseCount BEFORE bases, with the bases-array
allocation in between - a GC in that window blackens the live subclass
with the state (bases=NULL, baseCount=N>0) and dereferences address zero
(proven: stress suite 184, SEGV blackenObject:320 <- vmExecuteInherit
vm_ops_oop.c:465). calculateMRO's tail has the mirror hazard when the
new MRO is shorter than the old one (pointer swapped before the count
shrink lets blackenObject overread the new array).

Fix: build the new array fully in a C local first, then install with the
universally safe order - shrink count, swap pointer, grow count - so
every intermediate state is (valid array, valid-for-that-array count).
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


H_VM_OOP = [
    (
        """    if (baseCount > 0) {
        subclass->baseCount = baseCount;
        subclass->bases = ALLOCATE(ObjClass*, baseCount);
        for (int i = 0; i < baseCount; i++) {
            Value sup = peek(baseCount - i);
            if (!IS_CLASS(sup)) {
                runtimeError("Superclass must be a class.");
                return false;
            }
            subclass->bases[i] = AS_CLASS(sup);
        }
        subclass->superclass = subclass->bases[0];
""",
        """    if (baseCount > 0) {
        /* KI-27 (T31): build the array BEFORE touching the live pair.
         * The old order (count, then ALLOCATE, then bases) let a GC in
         * the allocation window blacken the subclass with
         * (bases=NULL, baseCount=N>0) - stress suite 184 SEGV at
         * address zero. Install with shrink-count/swap/grow-count so
         * every intermediate state is self-consistent. */
        ObjClass** newBases = ALLOCATE(ObjClass*, baseCount);
        for (int i = 0; i < baseCount; i++) {
            Value sup = peek(baseCount - i);
            if (!IS_CLASS(sup)) {
                runtimeError("Superclass must be a class.");
                return false;
            }
            newBases[i] = AS_CLASS(sup);
        }
        if (baseCount < subclass->baseCount) subclass->baseCount = baseCount;
        subclass->bases = newBases;
        subclass->baseCount = baseCount;
        subclass->superclass = newBases[0];
""",
        "vmExecuteInherit bases pair atomic install",
    ),
    (
        """    FREE_ARRAY(MROList, lists, numLists);
    if (cls->mro != NULL) FREE_ARRAY(ObjClass*, cls->mro, cls->mroCount);
    cls->mro = mro;
    cls->mroCount = count;
    return true;
}
""",
        """    FREE_ARRAY(MROList, lists, numLists);
    if (cls->mro != NULL) FREE_ARRAY(ObjClass*, cls->mro, cls->mroCount);
    /* KI-27 (T31): shrink the count before swapping the pointer so a GC
     * between the two assignments can never overread the new array. */
    if (count < cls->mroCount) cls->mroCount = count;
    cls->mro = mro;
    cls->mroCount = count;
    return true;
}
""",
        "calculateMRO tail pair-safe install",
    ),
]


def main():
    print("patch_t31_ki27_layer5: inherit-path pair mutation")
    patch(os.path.join("src", "runtime", "vm_ops_oop.c"), H_VM_OOP)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

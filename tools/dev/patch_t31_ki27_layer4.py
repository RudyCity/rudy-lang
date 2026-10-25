#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 4: the half-initialized-object hazard.

ROOT CAUSE (closes the suite-184 stress SEGV that survived T30):
  allocateObject()'s freelist path memsets the recycled object to zero,
  but the fresh-allocation path does not. Every constructor therefore
  receives GARBAGE memory (recycled heap) on the fresh path, and any
  object that becomes GC-reachable before all fields are assigned -
  e.g. newClass pushing the class before assigning mro/mroCount/
  initializer, with the mro-array allocation GCing in between - lets
  blackenObject() read garbage pointers:
      markObject <- blackenObject(OBJ_CLASS, initializer garbage)
      <- traceReferences <- collectGarbage <- reallocate
      <- newClass object_core.c:741 (klass->mro = ALLOCATE(...))
  Nondeterministic by heap history (fresh mmap = zeros = benign;
  recycled = wild pointers), which is why it dodged bisection.

Fix (defense in depth):
  1. allocateObject(): zero the fresh path too - restores the zeroed-
     object invariant the freelist path already promises. This makes
     EVERY push-early constructor safe against mid-construction GC.
  2. newClass(): assign all GC-visible fields BEFORE the push, so the
     class is never visible to blackenObject in a half-built state even
     if a future field is added without a zeroing allocator.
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
    for i, hunk in enumerate(hunks):
        old, new, what = hunk[0], hunk[1], hunk[2]
        key_lines = [l for l in new.split("\n") if MARK in l]
        if key_lines and all(k in text for k in key_lines):
            print("  [skip] %s (%s)" % (path, what))
            continue
        n = text.count(old)
        assert n == 1, "%s: hunk %d (%s) matched %d times, expected 1" % (
            path, i + 1, what, n)
        text = text.replace(old, new, 1)
        print("  [ ok ] %s (%s)" % (path, what))
    if text != orig:
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print("  wrote %s" % path)
    else:
        print("  no changes to %s" % path)


H_OBJECT_CORE = [
    (
        """Obj* allocateObject(size_t size, ObjType type) {
    Obj* object = popObjFromFreelist(type);
    if (object == NULL) {
        object = (Obj*)reallocate(NULL, 0, size);
    } else {
        memset(object, 0, size);
    }
""",
        """Obj* allocateObject(size_t size, ObjType type) {
    Obj* object = popObjFromFreelist(type);
    if (object == NULL) {
        object = (Obj*)reallocate(NULL, 0, size);
        /* KI-27 (T31): the freelist path below promises zeroed memory;
         * the fresh path must too. A constructor that makes the object
         * GC-reachable before every field is assigned (newClass pushes
         * before mro/mroCount/initializer) lets blackenObject read
         * recycled-heap garbage - the nondeterministic suite-184 stress
         * SEGV (markObject <- blackenObject <- newClass's mro ALLOC). */
        if (object != NULL) memset(object, 0, size);
    } else {
        memset(object, 0, size);
    }
""",
        "allocateObject fresh-path zeroing",
    ),
    (
        """    push(OBJ_VAL(klass));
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
""",
        """    /* KI-27 (T31): assign every GC-visible field BEFORE the push - the
     * mro allocation below can GC, and blackenObject(OBJ_CLASS) reads
     * name/methods/superclass/bases/mro/mroCount/initializer. */
    klass->name = name;
    initTable(&klass->methods);
    klass->superclass = NULL;
    klass->bases = NULL;
    klass->baseCount = 0;
    klass->mro = NULL;
    klass->mroCount = 0;
    klass->initializer = NULL;
    push(OBJ_VAL(klass));
    klass->mro = ALLOCATE(ObjClass*, 1);
    klass->mro[0] = klass;
    klass->mroCount = 1;
    pop();
    return klass;
""",
        "newClass init-before-push",
    ),
]


def main():
    print("patch_t31_ki27_layer4: zeroed-object invariant + newClass hardening")
    patch(os.path.join("src", "core", "object_core.c"), H_OBJECT_CORE)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

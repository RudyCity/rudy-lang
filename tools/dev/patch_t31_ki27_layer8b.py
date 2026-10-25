#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 8b: complete the Layer-8 brackets that were
skipped by generic-marker collisions (allocateBytes pop, allocateByteArray
push+pop, newRecordDef pop). Layer 8's generic `pop(); /* KI-27 (T31) */`
marker line matched already-applied hunks; every marker here is unique.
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


H = [
    # allocateBytes tail pop + allocateByteArray head push (one contiguous
    # region around the two constructors)
    (
        """    } else {
        obj->bytes = NULL;
    }
    return obj;
}

ObjByteArray* allocateByteArray(int capacity) {
    ObjByteArray* obj = ALLOCATE_OBJ(ObjByteArray, OBJ_BYTEARRAY);
    obj->count = 0;
    obj->capacity = capacity;
""",
        """    } else {
        obj->bytes = NULL;
    }
    pop(); /* KI-27 (T31): bytes */
    return obj;
}

ObjByteArray* allocateByteArray(int capacity) {
    ObjByteArray* obj = ALLOCATE_OBJ(ObjByteArray, OBJ_BYTEARRAY);
    push(OBJ_VAL(obj)); /* KI-27 (T31): bytearray buffer allocates after */
    obj->count = 0;
    obj->capacity = capacity;
""",
        "allocateBytes pop + allocateByteArray push",
    ),
    (
        """    } else {
        obj->bytes = NULL;
    }
    return obj;
}

ObjComplex* allocateComplex(double real, double imag) {
""",
        """    } else {
        obj->bytes = NULL;
    }
    pop(); /* KI-27 (T31): bytearray */
    return obj;
}

ObjComplex* allocateComplex(double real, double imag) {
""",
        "allocateByteArray pop",
    ),
    (
        """    for (int i = 0; i < fieldCount; i++) {
        def->fieldNames[i] = fieldNames[i];
    }
    return def;
}
""",
        """    for (int i = 0; i < fieldCount; i++) {
        def->fieldNames[i] = fieldNames[i];
    }
    pop(); /* KI-27 (T31): recorddef */
    return def;
}
""",
        "newRecordDef pop",
    ),
]


def main():
    print("patch_t31_ki27_layer8b: complete skipped brackets")
    patch(os.path.join("src", "core", "object_core.c"), H)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

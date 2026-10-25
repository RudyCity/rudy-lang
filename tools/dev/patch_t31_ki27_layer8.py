#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 8: multi-allocation constructors in object_core.c.

The constructors below allocate their payload arrays AFTER allocating
the object itself while the object is still un-rooted - a GC in any of
those windows sweeps the half-built object and the next field write is
a UAF (stress-proven at newRegexMatch object_core.c:1002 via
reMatchNative; the siblings share the identical shape).

Discipline (same as newClass since Layer 4): push the fresh object
immediately after ALLOCATE_OBJ, pop before return.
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
    (
        """ObjRegexMatch* newRegexMatch(ObjString* string, int groupCount) {
    ObjRegexMatch* match = ALLOCATE_OBJ(ObjRegexMatch, OBJ_REGEX_MATCH);
    match->string = string;
""",
        """ObjRegexMatch* newRegexMatch(ObjString* string, int groupCount) {
    ObjRegexMatch* match = ALLOCATE_OBJ(ObjRegexMatch, OBJ_REGEX_MATCH);
    push(OBJ_VAL(match)); /* KI-27 (T31): group arrays allocate after */
    match->string = string;
""",
        "newRegexMatch push",
    ),
    (
        """        match->starts = ALLOCATE(int, groupCount);
        match->ends = ALLOCATE(int, groupCount);
    }
    return match;
}
""",
        """        match->starts = ALLOCATE(int, groupCount);
        match->ends = ALLOCATE(int, groupCount);
    }
    pop(); /* KI-27 (T31) */
    return match;
}
""",
        "newRegexMatch pop",
    ),
    (
        """ObjBytes* allocateBytes(const uint8_t* bytes, int length) {
    ObjBytes* obj = ALLOCATE_OBJ(ObjBytes, OBJ_BYTES);
    obj->length = length;
""",
        """ObjBytes* allocateBytes(const uint8_t* bytes, int length) {
    ObjBytes* obj = ALLOCATE_OBJ(ObjBytes, OBJ_BYTES);
    push(OBJ_VAL(obj)); /* KI-27 (T31): buffer allocates after */
    obj->length = length;
""",
        "allocateBytes push",
    ),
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
    pop(); /* KI-27 (T31) */
    return obj;
}

ObjByteArray* allocateByteArray(int capacity) {
    ObjByteArray* obj = ALLOCATE_OBJ(ObjByteArray, OBJ_BYTEARRAY);
    push(OBJ_VAL(obj)); /* KI-27 (T31): buffer allocates after */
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

ObjComplex* objComplex(double real, double imag) {
""",
        """    } else {
        obj->bytes = NULL;
    }
    pop(); /* KI-27 (T31) */
    return obj;
}

ObjComplex* objComplex(double real, double imag) {
""",
        "allocateByteArray pop",
    ),
    (
        """ObjRecordDef* newRecordDef(ObjString* name, int fieldCount, ObjString** fieldNames) {
    ObjRecordDef* def = ALLOCATE_OBJ(ObjRecordDef, OBJ_RECORD_DEF);
    def->name = name;
""",
        """ObjRecordDef* newRecordDef(ObjString* name, int fieldCount, ObjString** fieldNames) {
    ObjRecordDef* def = ALLOCATE_OBJ(ObjRecordDef, OBJ_RECORD_DEF);
    push(OBJ_VAL(def)); /* KI-27 (T31): name array allocates after */
    def->name = name;
""",
        "newRecordDef push",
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
    pop(); /* KI-27 (T31) */
    return def;
}
""",
        "newRecordDef pop",
    ),
    (
        """ObjRecord* newRecord(ObjRecordDef* def) {
    ObjRecord* rec = ALLOCATE_OBJ(ObjRecord, OBJ_RECORD);
    rec->def = def;
    rec->fieldCount = def->fieldCount;
    rec->fields = ALLOCATE(Value, def->fieldCount);
    for (int i = 0; i < def->fieldCount; i++) {
        rec->fields[i] = NONE_VAL;
    }
    return rec;
}
""",
        """ObjRecord* newRecord(ObjRecordDef* def) {
    ObjRecord* rec = ALLOCATE_OBJ(ObjRecord, OBJ_RECORD);
    push(OBJ_VAL(rec)); /* KI-27 (T31): fields array allocates after */
    rec->def = def;
    rec->fieldCount = def->fieldCount;
    rec->fields = ALLOCATE(Value, def->fieldCount);
    for (int i = 0; i < def->fieldCount; i++) {
        rec->fields[i] = NONE_VAL;
    }
    pop(); /* KI-27 (T31) */
    return rec;
}
""",
        "newRecord bracket",
    ),
]


def main():
    print("patch_t31_ki27_layer8: multi-alloc constructor brackets")
    patch(os.path.join("src", "core", "object_core.c"), H)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

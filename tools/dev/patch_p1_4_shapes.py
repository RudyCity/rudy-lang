#!/usr/bin/env python3
"""patch_p1_4_shapes.py - Grand Plan P1-4: hidden-classes-lite for instances.

Step 1 of the shapes moonshot (CPython-style key-sharing direction):

- ObjInstance embedded a fixed 64-slot fieldKeys[64] + fieldVals[64] blob
  (~1.6KB) PLUS a hash table, for every instance regardless of field count,
  while only the first 4 slots were ever used by the define path.
- Replace with exact-fit heap arrays (fieldKeys/fieldVals/fieldCap) grown on
  demand via the new instanceDefineField() helper; define threshold raised
  4 -> MAX_INSTANCE_FIELDS(64); the Table becomes dictionary mode beyond 64.
- All define/append sites route through the helper (vm define, reflect setattr,
  both Namespace constructor paths, copy/deepcopy).
- KI-20 fix: copy/deepcopy silently DROPPED table-mode fields (>4 attributes);
  they are now carried over.
- GC: instance free releases the two arrays; mark path unchanged; grow is
  collect-before-realloc safe (instance keeps old pointers until new stored);
  deepcopy roots freshly deep-copied values on the VM stack across the grow.

Idempotent, line-ending tolerant (LF/CRLF), atomic per file (a file with a
failing pattern is never written; failing files abort with exit 1).
"""
import sys, io

FILES = {}

FILES["include/rudy/core/object.h"] = [
("""typedef struct {
    Obj obj;
    ObjClass* klass;
    Table fields;
    ObjString* fieldKeys[MAX_INSTANCE_FIELDS];
    Value fieldVals[MAX_INSTANCE_FIELDS];
    int fieldCount;
} ObjInstance;""",
"""typedef struct {
    Obj obj;
    ObjClass* klass;
    Table fields;
    /* P1-4 (hidden-classes-lite): exact-fit heap storage grown on demand.
       Replaces the fixed 64-slot inline blob (~1.6KB per instance) that was
       only ever used up to 4 slots by the define path. */
    ObjString** fieldKeys;
    Value* fieldVals;
    int fieldCount;
    int fieldCap;
} ObjInstance;"""),
("""ObjInstance* newInstance(ObjClass* klass);""",
"""ObjInstance* newInstance(ObjClass* klass);
/* P1-4: define one field, growing the exact-fit storage as needed; returns
   false when the inline layout is exhausted (caller falls back to the
   instance->fields table, i.e. dictionary mode). */
bool instanceDefineField(ObjInstance* inst, ObjString* name, Value value);"""),
]

FILES["src/core/object_core.c"] = [
("""    instance->fieldCount = 0;
    for (int i = 0; i < MAX_INSTANCE_FIELDS; i++) {
        instance->fieldKeys[i] = NULL;
        instance->fieldVals[i] = NONE_VAL;
    }
    return instance;
}

ObjBoundMethod* newBoundMethod(Value receiver, ObjClosure* method) {""",
"""    instance->fieldCount = 0;
    instance->fieldCap = 0; /* P1-4: exact-fit heap arrays, grown on demand */
    instance->fieldKeys = NULL;
    instance->fieldVals = NULL;
    return instance;
}

/* P1-4 (hidden-classes-lite): define one field on an instance, growing the
   exact-fit key/value storage as needed. Storage starts at 4 slots and
   doubles up to MAX_INSTANCE_FIELDS; beyond that the caller falls back to
   the instance->fields table (dictionary mode), preserving old semantics.
   GC-safe: reallocate() collects BEFORE growing, and the instance keeps
   pointing at the old (still reachable) arrays until the new pointer is
   stored, so a collection triggered inside the grow cannot free either
   generation of the arrays. Callers must hold the instance reachable
   (stack/pushed) across the call. */
bool instanceDefineField(ObjInstance* inst, ObjString* name, Value value) {
    if (inst->fieldCount >= MAX_INSTANCE_FIELDS) return false;
    if (inst->fieldCount >= inst->fieldCap) {
        int newCap = inst->fieldCap == 0 ? 4 : inst->fieldCap * 2;
        if (newCap > MAX_INSTANCE_FIELDS) newCap = MAX_INSTANCE_FIELDS;
        int oldCap = inst->fieldCap;
        inst->fieldKeys = GROW_ARRAY(ObjString*, inst->fieldKeys, oldCap, newCap);
        inst->fieldVals = GROW_ARRAY(Value, inst->fieldVals, oldCap, newCap);
        inst->fieldCap = newCap;
    }
    inst->fieldKeys[inst->fieldCount] = name;
    inst->fieldVals[inst->fieldCount] = value;
    inst->fieldCount++;
    return true;
}

ObjBoundMethod* newBoundMethod(Value receiver, ObjClosure* method) {"""),
]

FILES["src/runtime/vm_ops_oop.c"] = [
("""        if (instance->fieldCount < 4) {
            int idx = instance->fieldCount++;
            instance->fieldKeys[idx] = name;
            instance->fieldVals[idx] = value;
            gcWriteBarrier((Obj*)instance, value);
            vm.stackTop -= 2;
            push(value);
            return true;
        }
        tableSet(&instance->fields, name, value);""",
"""        if (instanceDefineField(instance, name, value)) { /* P1-4: exact-fit storage, inline up to MAX_INSTANCE_FIELDS */
            gcWriteBarrier((Obj*)instance, value);
            vm.stackTop -= 2;
            push(value);
            return true;
        }
        tableSet(&instance->fields, name, value);"""),
]

FILES["src/stdlib/builtin_reflect.c"] = [
("""        if (instance->fieldCount < 4) {
            int idx = instance->fieldCount++;
            instance->fieldKeys[idx] = name;
            instance->fieldVals[idx] = val;
            gcWriteBarrier((Obj*)instance, val);
            return true;
        }
        tableSet(&instance->fields, name, val);""",
"""        if (instanceDefineField(instance, name, val)) { /* P1-4: exact-fit storage */
            gcWriteBarrier((Obj*)instance, val);
            return true;
        }
        tableSet(&instance->fields, name, val);"""),
]

FILES["src/runtime/vm_call.c"] = [
("""                            if (e->isOccupied && IS_STRING(e->key) && inst->fieldCount < 64) {
                                inst->fieldKeys[inst->fieldCount] = AS_STRING(e->key);
                                inst->fieldVals[inst->fieldCount++] = e->value;
                            }""",
"""                            if (e->isOccupied && IS_STRING(e->key)) {
                                /* P1-4: route through the growing define helper;
                                   beyond MAX_INSTANCE_FIELDS falls back to the table
                                   instead of silently dropping the attribute. */
                                if (!instanceDefineField(inst, AS_STRING(e->key), e->value)) {
                                    tableSet(&inst->fields, AS_STRING(e->key), e->value);
                                }
                            }"""),
("""                            if (instance->fieldCount < 64) {
                                instance->fieldKeys[instance->fieldCount] = AS_STRING(e->key);
                                instance->fieldVals[instance->fieldCount] = e->value;
                                instance->fieldCount++;
                            }""",
"""                            /* P1-4: growing define helper + table fallback. */
                            if (!instanceDefineField(instance, AS_STRING(e->key), e->value)) {
                                tableSet(&instance->fields, AS_STRING(e->key), e->value);
                            }"""),
]

FILES["src/stdlib/builtin_stdlib_data.c"] = [
("""static Value copyInternal(Value val) {""",
"""/* P1-4/KI-20: table-mode (dictionary) fields must survive copy/deepcopy.
   Before P1-4, instances with >4 attributes kept the overflow entries in
   instance->fields and copy/deepcopy silently dropped them. */
static void copyInstanceTableFields(ObjInstance* out, ObjInstance* in) {
    for (int i = 0; i < in->fields.capacity; i++) {
        Entry* e = &in->fields.entries[i];
        if (e->key != NULL) tableSet(&out->fields, e->key, e->value);
    }
}

static Value copyInternal(Value val) {"""),
("""        ObjInstance* out = newInstance(in->klass);
        push(OBJ_VAL(out));
        for (int i = 0; i < in->fieldCount; i++) {
            out->fieldKeys[i] = in->fieldKeys[i];
            out->fieldVals[i] = in->fieldVals[i];
        }
        out->fieldCount = in->fieldCount;
        pop();
        return OBJ_VAL(out);""",
"""        ObjInstance* out = newInstance(in->klass);
        push(OBJ_VAL(out));
        for (int i = 0; i < in->fieldCount; i++) {
            instanceDefineField(out, in->fieldKeys[i], in->fieldVals[i]); /* P1-4 */
        }
        copyInstanceTableFields(out, in); /* P1-4/KI-20 */
        pop();
        return OBJ_VAL(out);"""),
("""        ObjInstance* out = newInstance(in->klass);
        push(OBJ_VAL(out));
        for (int i = 0; i < in->fieldCount; i++) {
            out->fieldKeys[i] = in->fieldKeys[i];
            out->fieldVals[i] = deepCopyInternal(in->fieldVals[i], depth + 1);
        }
        out->fieldCount = in->fieldCount;
        pop();
        return OBJ_VAL(out);""",
"""        ObjInstance* out = newInstance(in->klass);
        push(OBJ_VAL(out));
        for (int i = 0; i < in->fieldCount; i++) {
            /* P1-4: root the freshly deep-copied value on the VM stack across
               the storage grow - instanceDefineField may allocate (and thus
               collect) before the value lands in the array. */
            Value dv = deepCopyInternal(in->fieldVals[i], depth + 1);
            push(dv);
            instanceDefineField(out, in->fieldKeys[i], dv);
            pop();
        }
        copyInstanceTableFields(out, in); /* P1-4/KI-20 */
        pop();
        return OBJ_VAL(out);"""),
]

FILES["src/core/memory.c"] = [
("""        case OBJ_INSTANCE: {
            ObjInstance* instance = (ObjInstance*)object;
            freeTable(&instance->fields);
            FREE(ObjInstance, object);
            break;
        }""",
"""        case OBJ_INSTANCE: {
            ObjInstance* instance = (ObjInstance*)object;
            freeTable(&instance->fields);
            /* P1-4: release the exact-fit field storage. */
            FREE_ARRAY(ObjString*, instance->fieldKeys, instance->fieldCap);
            FREE_ARRAY(Value, instance->fieldVals, instance->fieldCap);
            FREE(ObjInstance, object);
            break;
        }"""),
]

FILES["benchmarks/run.py"] = [
("""    {"id": "attribute_heavy", "rudy": "attribute_heavy.rdy", "py": "py_attribute_heavy.py", "expected": "3000000",
     "tag": "oop"},""",
"""    {"id": "attribute_heavy", "rudy": "attribute_heavy.rdy", "py": "py_attribute_heavy.py", "expected": "3000000",
     "tag": "oop"},
    {"id": "instance_create", "rudy": "instance_create.rdy", "py": "py_instance_create.py", "expected": "19999900000",
     "tag": "oop"},
    {"id": "attribute_wide", "rudy": "attribute_wide.rdy", "py": "py_attribute_wide.py", "expected": "900000",
     "tag": "oop"},"""),
]

WRITES = {}

WRITES["benchmarks/instance_create.rdy"] = """# instance_create.rdy - object churn: constructor + field definition (P1-4)
# Measures: per-instance allocation + define cost. Pre-P1-4 every instance
# embedded a fixed 64-slot key/value blob (~1.6KB) plus a hash table; post
# P1-4 storage is exact-fit heap arrays grown on demand.
import time

class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

start = time.time()

acc = 0
for i in range(200000):
    p = Point(i, i + 1)
    acc += p.x

elapsed = time.time() - start

print("result =", acc)
print("elapsed_ms =", elapsed * 1000.0)
"""

WRITES["benchmarks/py_instance_create.py"] = """# py_instance_create.py - CPython twin of instance_create.rdy (P1-4)
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

import time

start = time.time()

acc = 0
for i in range(200000):
    p = Point(i, i + 1)
    acc += p.x

elapsed = time.time() - start

print("result =", acc)
print("elapsed_ms =", elapsed * 1000.0)
"""

WRITES["benchmarks/attribute_wide.rdy"] = """# attribute_wide.rdy - 10-field instance get/set churn (Grand Plan P1-4)
# Measures: field access on a WIDE instance. Pre-P1-4 the 5th+ field fell to
# the per-instance hash table; post-P1-4 the exact-fit array layout keeps all
# <=64 fields on the linear interned-name scan.
import time

class Wide:
    def __init__(self):
        self.a1 = 0
        self.a2 = 1
        self.a3 = 2
        self.a4 = 3
        self.a5 = 4
        self.a6 = 5
        self.a7 = 6
        self.a8 = 7
        self.a9 = 8
        self.a10 = 9

w = Wide()

start = time.time()

for i in range(300000):
    w.a1 = w.a1 + 1
    w.a5 = w.a5 + 2

elapsed = time.time() - start

print("result =", w.a1 + w.a5)
print("elapsed_ms =", elapsed * 1000.0)
"""

WRITES["benchmarks/py_attribute_wide.py"] = """# py_attribute_wide.py - CPython twin of attribute_wide.rdy (P1-4)
class Wide:
    def __init__(self):
        self.a1 = 0
        self.a2 = 1
        self.a3 = 2
        self.a4 = 3
        self.a5 = 4
        self.a6 = 5
        self.a7 = 6
        self.a8 = 7
        self.a9 = 8
        self.a10 = 9

w = Wide()

import time

start = time.time()

for i in range(300000):
    w.a1 = w.a1 + 1
    w.a5 = w.a5 + 2

elapsed = time.time() - start

print("result =", w.a1 + w.a5)
print("elapsed_ms =", elapsed * 1000.0)
"""


def main():
    failures = []
    for path, edits in FILES.items():
        with io.open(path, "r", encoding="utf-8", newline="") as f:
            src = f.read()
        skipped = 0
        for i, (old, new) in enumerate(edits):
            old_crlf = old.replace("\n", "\r\n")
            new_crlf = new.replace("\n", "\r\n")
            if src.count(new) == 1 or src.count(new_crlf) == 1:
                skipped += 1  # already applied (idempotent re-run)
                continue
            if src.count(old) == 1:
                src = src.replace(old, new)
            elif src.count(old_crlf) == 1:
                src = src.replace(old_crlf, new_crlf)
            else:
                n = src.count(old) + src.count(old_crlf)
                failures.append(f"{path} edit#{i}: pattern matched {n}x (expected 1)")
                continue
        if not any(f.startswith(path + " ") for f in failures):
            with io.open(path, "w", encoding="utf-8", newline="") as f:
                f.write(src)
            print(f"PATCHED  {path} ({len(edits) - skipped} applied, {skipped} already)")
    # conditional include for Entry visibility in stdlib_data.c
    try:
        with io.open("src/stdlib/builtin_stdlib_data.c", "r", encoding="utf-8", newline="") as f:
            sd = f.read()
        if "table.h" not in sd:
            idx = sd.find("#include")
            if idx >= 0:
                eol = sd.find("\n", idx)
                sd = sd[:eol + 1] + '#include "rudy/core/table.h" /* P1-4: Entry visibility for copyInstanceTableFields */\n' + sd[eol + 1:]
                with io.open("src/stdlib/builtin_stdlib_data.c", "w", encoding="utf-8", newline="") as f:
                    f.write(sd)
                print("PATCHED  src/stdlib/builtin_stdlib_data.c (table.h include added)")
    except OSError as e:
        print(f"WARN include probe failed: {e}")
    for path, content in WRITES.items():
        import os
        if not os.path.exists(path):
            with io.open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(content)
            print(f"WROTE    {path}")
        else:
            print(f"EXISTS   {path}")
    if failures:
        print("\nFAILED (files with errors were NOT written):")
        for f in failures:
            print("  " + f)
        sys.exit(1)
    print("\nAll P1-4 patches applied. Verify with: git diff --stat")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Task 31 / KI-27 Layer 1: central GC rooting in the container mutators.

The KI-27 hazard class (proven by T30's stress-GC ASan traces): a fresh,
un-rooted heap value passed to a container mutator can be swept by a GC
that fires INSIDE the callee - table/dict/set growth reallocates through
the GC-aware allocator, listInsert/newTuple grow their value arrays, and
gcWriteBarrierSlow can fire a full collect when the remembered set
overflows. The entry then lands with a dangling pointer (wild-pointer
crashes in markObject / UAF in gcWriteBarrierSlow).

Fix strategy: root the arguments around exactly the allocating region.
Steady-state cost is zero - the pushes only run on the (amortized rare)
growth path. This single layer protects every one of the ~1300
key-fresh call sites the T31 sweep inventoried, without touching them.

Sites:
  1. dictSet          (object_core.c) - bracket adjustDictCapacity
  2. listAppend       (object_core.c) - bracket writeValueArray growth
  3. listInsert       (object_core.c) - bracket body (growth at entry)
  4. setSet           (object_core.c) - bracket entry-array growth
  5. newTuple         (object_core.c) - bracket fill loop (fresh tuple)
  6. tableSet         (table.c)       - bracket adjustCapacity
  7. gcWriteBarrierSlow (memory.c)    - bracket overflow collectGarbage

Idempotent: each hunk is skipped if its KI-27 marker is already present.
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
        optional = len(hunk) > 3 and hunk[3]
        # Idempotency: a hunk is already applied when ALL of its unique
        # marker comment lines (containing KI-27 (T31)) are present.
        key_lines = [l for l in new.split("\n") if MARK in l]
        if key_lines and all(k in text for k in key_lines):
            print("  [skip] %s (%s)" % (path, what))
            continue
        n = text.count(old)
        if optional and n == 0:
            print("  [n/a ] %s (%s)" % (path, what))
            continue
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
        """bool dictSet(ObjDict* dict, Value key, Value value) {
    /* P1-7: writing "_type" may (un)become a deque view; drop the memo. */
    if (IS_STRING(key)) {
        ObjString* dk = AS_STRING(key);
        if (dk->length == 5 && memcmp(dk->chars, "_type", 5) == 0) dict->dequeState = 0;
    }
    if (dict->count + 1 > (dict->capacity * 3) / 4) {
        int capacity = GROW_CAPACITY(dict->capacity);
        adjustDictCapacity(dict, capacity);
    }
""",
        """bool dictSet(ObjDict* dict, Value key, Value value) {
    /* P1-7: writing "_type" may (un)become a deque view; drop the memo. */
    if (IS_STRING(key)) {
        ObjString* dk = AS_STRING(key);
        if (dk->length == 5 && memcmp(dk->chars, "_type", 5) == 0) dict->dequeState = 0;
    }
    if (dict->count + 1 > (dict->capacity * 3) / 4) {
        /* KI-27 (T31): the growth reallocates through the GC-aware
         * allocator; key/value may be fresh, unrooted C-side values
         * (the sweep found ~1300 such call sites). Keep them live
         * across the collect so the entry cannot land dangling. */
        push(key);
        push(value);
        int capacity = GROW_CAPACITY(dict->capacity);
        adjustDictCapacity(dict, capacity);
        pop();
        pop();
    }
""",
        "dictSet growth bracket",
    ),
    (
        """void listAppend(ObjList* list, Value value) {
    if (list->items.count < list->items.capacity) {
        list->items.values[list->items.count++] = value;
    } else {
        writeValueArray(&list->items, value);
    }
""",
        """void listAppend(ObjList* list, Value value) {
    if (list->items.count < list->items.capacity) {
        list->items.values[list->items.count++] = value;
    } else {
        /* KI-27 (T31): growth path reallocates through the GC-aware
         * allocator; the caller's value may be a fresh unrooted object. */
        push(value);
        writeValueArray(&list->items, value);
        pop();
    }
""",
        "listAppend growth bracket",
    ),
    (
        """bool listInsert(ObjList* list, int index, Value value) {
    if (index < 0) index = 0;
    if (index > list->items.count) index = list->items.count;

    writeValueArray(&list->items, NONE_VAL);
""",
        """bool listInsert(ObjList* list, int index, Value value) {
    if (index < 0) index = 0;
    if (index > list->items.count) index = list->items.count;

    /* KI-27 (T31): the capacity growth below reallocates while the
     * caller's value has not landed yet - keep it rooted throughout. */
    push(value);
    writeValueArray(&list->items, NONE_VAL);
""",
        "listInsert entry push",
    ),
    (
        """    list->items.values[index] = value;
    pop(); /* KI-27 (T31) */
    gcWriteBarrier((Obj*)list, value);
""",
        """    list->items.values[index] = value;
    pop(); /* KI-27 (T31): listInsert */
    gcWriteBarrier((Obj*)list, value);
""",
        "listInsert pop marker migration (v1 applied generic marker)",
        True,  # optional: only present when v1 of this patch already ran
    ),
    (
        """    list->items.values[index] = value;
    gcWriteBarrier((Obj*)list, value);
""",
        """    list->items.values[index] = value;
    pop(); /* KI-27 (T31): listInsert */
    gcWriteBarrier((Obj*)list, value);
""",
        "listInsert exit pop",
    ),
    (
        """bool setSet(ObjSet* set, Value key) {
    if (set->count + 1 > (set->capacity * 3) / 4) {
        int capacity = GROW_CAPACITY(set->capacity);
        SetEntry* entries = ALLOCATE(SetEntry, capacity);
""",
        """bool setSet(ObjSet* set, Value key) {
    if (set->count + 1 > (set->capacity * 3) / 4) {
        /* KI-27 (T31): entry-array growth reallocates through the GC
         * allocator; the caller's key may be a fresh unrooted value. */
        push(key);
        int capacity = GROW_CAPACITY(set->capacity);
        SetEntry* entries = ALLOCATE(SetEntry, capacity);
""",
        "setSet growth push",
    ),
]

H_OBJECT_CORE_2 = [
    # setSet: close the push after the rehash loop ends (the tail of the
    # growth block). Anchored on the FREE_ARRAY + assignment that closes it.
    # NOTE: carries its own unique marker - a generic marker here collided
    # with listInsert's pop in v1 of this patch and was wrongly skipped.
    (
        """        FREE_ARRAY(SetEntry, set->entries, set->capacity);
        set->entries = entries;
        set->capacity = capacity;
    }

    uint32_t hash = hashValue(key);
    uint32_t index = hash & (set->capacity - 1);
""",
        """        FREE_ARRAY(SetEntry, set->entries, set->capacity);
        set->entries = entries;
        set->capacity = capacity;
        pop(); /* KI-27 (T31): setSet */
    }

    uint32_t hash = hashValue(key);
    uint32_t index = hash & (set->capacity - 1);
""",
        "setSet growth pop",
    ),
    (
        """ObjTuple* newTuple(int count) {
    ObjTuple* tuple = ALLOCATE_OBJ(ObjTuple, OBJ_TUPLE);
    initValueArray(&tuple->items);
    for (int i = 0; i < count; i++) {
        writeValueArray(&tuple->items, NONE_VAL);
    }
    return tuple;
}
""",
        """ObjTuple* newTuple(int count) {
    ObjTuple* tuple = ALLOCATE_OBJ(ObjTuple, OBJ_TUPLE);
    initValueArray(&tuple->items);
    /* KI-27 (T31): the fill loop grows the value array while the fresh
     * tuple is not yet reachable from any root - bracket it. */
    push(OBJ_VAL(tuple));
    for (int i = 0; i < count; i++) {
        writeValueArray(&tuple->items, NONE_VAL);
    }
    pop();
    return tuple;
}
""",
        "newTuple fill-loop bracket",
    ),
]

H_TABLE = [
    (
        """#include "rudy/core/table.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
""",
        """#include "rudy/core/table.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
/* KI-27 (T31): tableSet roots its key/value across growth - needs the
 * VM stack. object_core.c already reaches the runtime layer this way. */
#include "rudy/runtime/vm.h"
""",
        "table.c vm.h include",
    ),
    (
        """bool tableSet(Table* table, ObjString* key, Value value) {
    if (table->count + 1 > (table->capacity * 3) / 4) {
        int capacity = GROW_CAPACITY(table->capacity);
        adjustCapacity(table, capacity);
    }
""",
        """bool tableSet(Table* table, ObjString* key, Value value) {
    if (table->count + 1 > (table->capacity * 3) / 4) {
        /* KI-27 (T31): growth reallocates through the GC-aware
         * allocator; the key/value may be fresh C-side values (this
         * also covers string interning from copyString itself). */
        push(OBJ_VAL(key));
        push(value);
        int capacity = GROW_CAPACITY(table->capacity);
        adjustCapacity(table, capacity);
        pop();
        pop();
    }
""",
        "tableSet growth bracket",
    ),
]

H_MEMORY = [
    (
        """    if (vm.rememberedSetCount >= 1024) {
        collectGarbage();
        return;
    }
""",
        """    if (vm.rememberedSetCount >= 1024) {
        /* KI-27 (T31): this collect can run while the caller's
         * container/stored pair is only reachable from C locals - the
         * dictSet entry has landed, but a freshly built container may
         * not be rooted by the caller yet. Keep both live across it. */
        push(OBJ_VAL(container));
        push(stored);
        collectGarbage();
        pop();
        pop();
        return;
    }
""",
        "gcWriteBarrierSlow overflow bracket",
    ),
]


def main():
    print("patch_t31_ki27_layer1: central container-mutator rooting")
    patch(os.path.join("src", "core", "object_core.c"), H_OBJECT_CORE)
    patch(os.path.join("src", "core", "object_core.c"), H_OBJECT_CORE_2)
    patch(os.path.join("src", "core", "table.c"), H_TABLE)
    patch(os.path.join("src", "core", "memory.c"), H_MEMORY)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

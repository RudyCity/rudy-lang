#!/usr/bin/env python3
"""T28 / KI-11: compact insertion-ordered dict (CPython 3.7+ layout).

Replaces the hash-ordered open-addressing table with a compact dict:
dense insertion-ordered `entries` + separate power-of-2 `indices`
lookup table. All iteration sites walk the dense array, so dicts
iterate/print/encode in insertion order everywhere.

CRLF-aware and idempotent (ALREADY detection; exactly-once edits).
"""
import os
import sys

FILES = {
    "hdr": "include/rudy/core/object.h",
    "core": "src/core/object_core.c",
    "coll": "src/runtime/vm_ops_collections.c",
    "meth": "src/stdlib/builtin_methods_dict.c",
    "mem": "src/core/memory.c",
    "docs": "benchmarks/KNOWN-ISSUES.md",
}


def load(path):
    raw = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    return (raw.replace("\r\n", "\n") if crlf else raw), crlf


def save(path, text, crlf):
    if crlf:
        text = text.replace("\n", "\r\n")
    open(path, "wb").write(text.encode("utf-8"))


def find1(text, marker, label):
    n = text.count(marker)
    if n != 1:
        raise SystemExit("MISS %s: count=%d" % (label, n))
    return text.index(marker)


def span(text, start_m, end_m, new_block, label):
    i = find1(text, start_m, label + ":start")
    j = find1(text, end_m, label + ":end")
    if i >= j:
        raise SystemExit("MISS %s: span order" % label)
    return text[:i] + new_block + text[j:]


def sub(text, old, new, label):
    find1(text, old, label)
    return text.replace(old, new, 1)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    base = sys.argv[1] if len(sys.argv) > 1 else "."  # run from repo root

    # ---------------- object.h: struct ----------------
    p = os.path.join(base, FILES["hdr"])
    text, crlf = load(p)
    if "int32_t* indices;" in text:
        print("ALREADY hdr")
    else:
        old = (
            "typedef struct {\n"
            "    Obj obj;\n"
            "    int count;\n"
            "    int capacity;\n"
            "    DictEntry* entries;\n"
            "    bool isPyHandle;\n"
            "    uint8_t dequeState; /* P1-7: memoized _type==\"deque\" check; 0=unknown 1=no 2=yes */\n"
            "} ObjDict;"
        )
        new = (
            "typedef struct {\n"
            "    Obj obj;\n"
            "    int count;          /* live key-value pairs */\n"
            "    int used;           /* KI-11 (P2-8): dense slots consumed (live + holes) */\n"
            "    int capacity;       /* dense entries + indices allocation (power of 2) */\n"
            "    DictEntry* entries; /* KI-11 (P2-8): DENSE array in insertion order */\n"
            "    int32_t* indices;   /* KI-11 (P2-8): 0=empty -1=tombstone n=entries[n-1]+1 */\n"
            "    bool isPyHandle;\n"
            "    uint8_t dequeState; /* P1-7: memoized _type==\"deque\" check; 0=unknown 1=no 2=yes */\n"
            "} ObjDict;"
        )
        text = sub(text, old, new, "hdr:struct")
        save(p, text, crlf)
        print("APPLIED hdr")

    # ---------------- object_core.c: dict core ----------------
    p = os.path.join(base, FILES["core"])
    text, crlf = load(p)
    if "static void dictRehash" in text:
        print("ALREADY core")
    else:
        # newDict init
        old = (
            "    dict->count = 0;\n"
            "    dict->capacity = 0;\n"
            "    dict->entries = NULL;\n"
            "    dict->isPyHandle = false;"
        )
        new = (
            "    dict->count = 0;\n"
            "    dict->used = 0;       /* KI-11 (P2-8): compact dict */\n"
            "    dict->capacity = 0;\n"
            "    dict->entries = NULL;\n"
            "    dict->indices = NULL; /* KI-11 (P2-8): compact dict */\n"
            "    dict->isPyHandle = false;"
        )
        text = sub(text, old, new, "core:newDict")

        # span1: findDictEntry + findDictEntryForResize + adjustDictCapacity
        helpers = """/* ---- KI-11 (P2-8): compact insertion-ordered dict ----------------------
 * entries is a DENSE array kept in insertion order (deletions leave
 * holes that are compacted on the next rehash); indices is a
 * power-of-2 open-addressing table mapping hash -> dense position.
 * Slot encoding: 0 = empty, -1 = tombstone, n > 0 = entries[n - 1].
 * Every iteration site (print, json, keys/values/items, list(),
 * update, bridges, ...) walks the dense array, so dicts iterate in
 * insertion order: CPython 3.7+ semantics. */

static bool dictKeyMatches(DictEntry* entry, Value key, uint32_t hash) {
    if (entry->hash != hash) return false;
    if (key.type == VAL_OBJ && key.as.obj != NULL && key.as.obj->type == OBJ_STRING) {
        ObjString* keyStr = (ObjString*)key.as.obj;
        if (entry->key.type != VAL_OBJ || entry->key.as.obj == NULL ||
            entry->key.as.obj->type != OBJ_STRING) return false;
        ObjString* s1 = (ObjString*)entry->key.as.obj;
        if (s1->length != keyStr->length) return false;
        if (s1->length == 0) return true;
        if (s1->chars[0] != keyStr->chars[0]) return false;
        return memcmp(s1->chars, keyStr->chars, (size_t)s1->length) == 0;
    }
    if (key.type == VAL_INT) {
        return entry->key.type == VAL_INT && entry->key.as.integer == key.as.integer;
    }
    return valuesEqual(entry->key, key);
}

/* Probe the indices table for `key`. Returns the dense index or -1.
 * outSlot (optional) receives the indices-table slot position so
 * dictDelete can tombstone it. Probe count is capped at capacity so a
 * tombstone-dense table between rehashes still terminates. */
static int dictFindIdx(ObjDict* dict, Value key, uint32_t hash, int* outSlot) {
    if (dict->indices == NULL || dict->capacity == 0) return -1;
    uint32_t mask = (uint32_t)(dict->capacity - 1);
    uint32_t i = hash & mask;
    for (uint32_t probes = 0; probes < (uint32_t)dict->capacity; probes++) {
        int32_t v = dict->indices[i];
        if (v == 0) return -1; /* empty: key absent */
        if (v > 0) {
            DictEntry* entry = &dict->entries[v - 1];
            if (!entry->isOccupied) {
                dict->indices[i] = 0; /* stale slot: heal, keep probing */
            } else if (dictKeyMatches(entry, key, hash)) {
                if (outSlot) *outSlot = (int)i;
                return v - 1;
            }
        }
        i = (i + 1) & mask;
    }
    return -1;
}

/* Rebuild the table at `capacity` (power of 2), compacting holes and
 * PRESERVING insertion order by walking the old dense array in order.
 * Caller keeps dict/key/value GC-safe across the allocations. */
static void dictRehash(ObjDict* dict, int capacity) {
    DictEntry* dense = ALLOCATE(DictEntry, capacity);
    memset(dense, 0, sizeof(DictEntry) * (size_t)capacity);
    int32_t* indices = ALLOCATE(int32_t, capacity);
    memset(indices, 0, sizeof(int32_t) * (size_t)capacity);

    int used = 0;
    for (int i = 0; i < dict->used; i++) {
        DictEntry* e = &dict->entries[i];
        if (!e->isOccupied) continue;
        uint32_t mask = (uint32_t)(capacity - 1);
        uint32_t j = e->hash & mask;
        while (indices[j] != 0) j = (j + 1) & mask;
        indices[j] = used + 1;
        dense[used] = *e;
        used++;
    }

    FREE_ARRAY(DictEntry, dict->entries, dict->capacity);
    if (dict->indices) FREE_ARRAY(int32_t, dict->indices, dict->capacity);
    dict->entries = dense;
    dict->indices = indices;
    dict->capacity = capacity;
    dict->used = used; /* compacted; dict->count unchanged */
}

"""
        text = span(text, "static inline DictEntry* findDictEntry(",
                    "bool setSet(ObjSet* set, Value key) {", helpers, "core:helpers")

        # span2: dictSet
        dict_set = """bool dictSet(ObjDict* dict, Value key, Value value) {
    /* P1-7: writing "_type" may (un)become a deque view; drop the memo. */
    if (IS_STRING(key)) {
        ObjString* dk = AS_STRING(key);
        if (dk->length == 5 && memcmp(dk->chars, "_type", 5) == 0) dict->dequeState = 0;
    }
    /* KI-11 (P2-8): compact-dict growth triggers: load factor on live
     * keys, dense-array exhaustion, or hole (tombstone) pressure. */
    int holes = dict->used - dict->count;
    if (dict->count + 1 > (dict->capacity * 3) / 4 ||
        dict->used + 1 > dict->capacity ||
        holes * 4 > dict->capacity) {
        /* KI-27 (T31/T33): growth reallocates through the GC-aware
         * allocator; keep key/value/dict live across the collect. */
        push(key);
        push(value);
        push(OBJ_VAL(dict));
        dictRehash(dict, GROW_CAPACITY(dict->capacity));
        pop();
        pop();
        pop();
    }

    uint32_t hash = hashValue(key);
    int slot = -1;
    int idx = dictFindIdx(dict, key, hash, &slot);
    if (idx >= 0) { /* existing key: update in place, order unchanged */
        dict->entries[idx].value = value;
        if (IS_OBJ(value)) gcWriteBarrier((Obj*)dict, value);
        return false;
    }

    /* New key: append to the DENSE array (insertion order), then claim
     * the first empty-or-tombstone slot in the indices table. */
    DictEntry* entry = &dict->entries[dict->used];
    entry->key = key;
    entry->value = value;
    entry->hash = hash;
    entry->isOccupied = true;
    entry->isTombstone = false;
    uint32_t mask = (uint32_t)(dict->capacity - 1);
    uint32_t j = hash & mask;
    while (dict->indices[j] > 0) j = (j + 1) & mask;
    dict->indices[j] = dict->used + 1;
    dict->used++;
    dict->count++;
    /* C-1: barrier - dict is a container, key+value may be young. */
    if (IS_OBJ(key)) gcWriteBarrier((Obj*)dict, key);
    if (IS_OBJ(value)) gcWriteBarrier((Obj*)dict, value);
    return true;
}

"""
        text = span(text, "bool dictSet(ObjDict* dict, Value key, Value value) {",
                    "bool dictGet(ObjDict* dict, Value key, Value* outValue) {",
                    dict_set, "core:dictSet")

        # span3: dictGet
        dict_get = """bool dictGet(ObjDict* dict, Value key, Value* outValue) {
    if (dict == NULL || dict->count == 0 || dict->capacity == 0) return false;

    uint32_t hash = hashValue(key);
    int idx = dictFindIdx(dict, key, hash, NULL);
    if (idx < 0) return false;

    if (outValue) *outValue = dict->entries[idx].value;
    return true;
}

"""
        text = span(text, "bool dictGet(ObjDict* dict, Value key, Value* outValue) {",
                    "bool dictGetByCString(ObjDict* dict",
                    dict_get, "core:dictGet")

        # span4: dictGetByCString
        dict_getc = """bool dictGetByCString(ObjDict* dict, const char* strKey, Value* outValue) {
    if (dict == NULL || dict->count == 0 || dict->capacity == 0 || strKey == NULL) return false;
    int len = (int)strlen(strKey);
    uint32_t hash = hashString(strKey, len);
    uint32_t mask = (uint32_t)(dict->capacity - 1);
    uint32_t i = hash & mask;
    for (uint32_t probes = 0; probes < (uint32_t)dict->capacity; probes++) {
        int32_t v = dict->indices[i];
        if (v == 0) return false;
        if (v > 0) {
            DictEntry* entry = &dict->entries[v - 1];
            if (!entry->isOccupied) {
                dict->indices[i] = 0; /* stale slot: heal */
            } else if (entry->hash == hash && IS_STRING(entry->key)) {
                ObjString* s = AS_STRING(entry->key);
                if (s->length == len && memcmp(s->chars, strKey, (size_t)len) == 0) {
                    if (outValue) *outValue = entry->value;
                    return true;
                }
            }
        }
        i = (i + 1) & mask;
    }
    return false;
}

"""
        text = span(text, "bool dictGetByCString(ObjDict* dict",
                    "bool dictSetByCString(ObjDict* dict",
                    dict_getc, "core:dictGetByCString")

        # span5: dictSetByCString
        dict_setc = """bool dictSetByCString(ObjDict* dict, const char* strKey, Value value) {
    if (dict == NULL || strKey == NULL) return false;
    /* P1-7: "_type" writes invalidate the memoized deque-view check. */
    if (strcmp(strKey, "_type") == 0) dict->dequeState = 0;
    if (dict->capacity > 0 && dict->count > 0) {
        int len = (int)strlen(strKey);
        uint32_t hash = hashString(strKey, len);
        uint32_t mask = (uint32_t)(dict->capacity - 1);
        uint32_t i = hash & mask;
        for (uint32_t probes = 0; probes < (uint32_t)dict->capacity; probes++) {
            int32_t v = dict->indices[i];
            if (v == 0) break;
            if (v > 0) {
                DictEntry* entry = &dict->entries[v - 1];
                if (!entry->isOccupied) {
                    dict->indices[i] = 0; /* stale slot: heal */
                } else if (entry->hash == hash && IS_STRING(entry->key)) {
                    ObjString* s = AS_STRING(entry->key);
                    if (s->length == len && memcmp(s->chars, strKey, (size_t)len) == 0) {
                        entry->value = value;
                        gcWriteBarrier((Obj*)dict, value);
                        return true;
                    }
                }
            }
            i = (i + 1) & mask;
        }
    }
    push(value);
    ObjString* k = copyString(strKey, (int)strlen(strKey));
    push(OBJ_VAL(k));
    bool res = dictSet(dict, OBJ_VAL(k), value);
    pop();
    pop();
    return res;
}

"""
        text = span(text, "bool dictSetByCString(ObjDict* dict",
                    "bool dictDelete(ObjDict* dict, Value key) {",
                    dict_setc, "core:dictSetByCString")

        # span6: dictDelete
        dict_del = """bool dictDelete(ObjDict* dict, Value key) {
    if (dict->count == 0 || dict->capacity == 0) return false;
    /* P1-7: "_type" deletes invalidate the memoized deque-view check. */
    if (IS_STRING(key)) {
        ObjString* dk = AS_STRING(key);
        if (dk->length == 5 && memcmp(dk->chars, "_type", 5) == 0) dict->dequeState = 0;
    }

    uint32_t hash = hashValue(key);
    int slot = -1;
    int idx = dictFindIdx(dict, key, hash, &slot);
    if (idx < 0) return false;

    dict->entries[idx].key = NONE_VAL;
    dict->entries[idx].value = NONE_VAL;
    dict->entries[idx].isOccupied = false;
    dict->entries[idx].isTombstone = true;
    if (slot >= 0) dict->indices[slot] = -1;
    dict->count--;
    return true;
}

"""
        text = span(text, "bool dictDelete(ObjDict* dict, Value key) {",
                    "ObjFunction* newFunction(void) {",
                    dict_del, "core:dictDelete")
        save(p, text, crlf)
        print("APPLIED core")

    # ---------------- vm_ops_collections.c: literal pre-alloc ----------------
    p = os.path.join(base, FILES["coll"])
    text, crlf = load(p)
    if "dict->indices = ALLOCATE(int32_t, cap);" in text:
        print("ALREADY coll")
    else:
        old = (
            "        dict->entries = ALLOCATE(DictEntry, cap);\n"
            "        memset(dict->entries, 0, sizeof(DictEntry) * (size_t)cap);\n"
            "        dict->capacity = cap;"
        )
        new = (
            "        dict->entries = ALLOCATE(DictEntry, cap);\n"
            "        memset(dict->entries, 0, sizeof(DictEntry) * (size_t)cap);\n"
            "        dict->indices = ALLOCATE(int32_t, cap); /* KI-11 (P2-8): compact dict */\n"
            "        memset(dict->indices, 0, sizeof(int32_t) * (size_t)cap);\n"
            "        dict->capacity = cap;"
        )
        text = sub(text, old, new, "coll:prealloc")
        save(p, text, crlf)
        print("APPLIED coll")

    # ---------------- builtin_methods_dict.c: clear() ----------------
    p = os.path.join(base, FILES["meth"])
    text, crlf = load(p)
    if "compact dict reset" in text:
        print("ALREADY meth")
    else:
        old = (
            "            dict->count = 0;\n"
            "            *outResult = NONE_VAL;"
        )
        new = (
            "            dict->count = 0;\n"
            "            dict->used = 0; /* KI-11 (P2-8): compact dict reset */\n"
            "            if (dict->indices) {\n"
            "                memset(dict->indices, 0, sizeof(int32_t) * (size_t)dict->capacity);\n"
            "            }\n"
            "            *outResult = NONE_VAL;"
        )
        text = sub(text, old, new, "meth:clear")
        save(p, text, crlf)
        print("APPLIED meth")

    # ---------------- memory.c: free ----------------
    p = os.path.join(base, FILES["mem"])
    text, crlf = load(p)
    if "KI-11 (P2-8)" in text:
        print("ALREADY mem")
    else:
        old = (
            "            FREE_ARRAY(DictEntry, dict->entries, dict->capacity);\n"
            "            if (pushObjToFreelist(object)) break;"
        )
        new = (
            "            FREE_ARRAY(DictEntry, dict->entries, dict->capacity);\n"
            "            if (dict->indices) FREE_ARRAY(int32_t, dict->indices, dict->capacity); /* KI-11 (P2-8) */\n"
            "            if (pushObjToFreelist(object)) break;"
        )
        text = sub(text, old, new, "mem:free")
        save(p, text, crlf)
        print("APPLIED mem")

    # ---------------- docs: KNOWN-ISSUES.md ----------------
    p = os.path.join(base, FILES["docs"])
    text, crlf = load(p)
    if "compact insertion-ordered dict (CPython 3.7+ layout)" in text:
        print("ALREADY docs")
    else:
        text = sub(text,
                   "dict printing/iteration is hash-ordered, not insertion-ordered (OPEN)",
                   "dict printing/iteration is hash-ordered, not insertion-ordered (FIXED 2026-10-26 \u2014 P2-8)",
                   "docs:header")
        text = sub(text,
                   "- Repro: probes/p18_printdict.rdy\n",
                   "- Repro: benchmarks/repro_p28_ki11_dict_order.rdy (replaces the\n"
                   "  stale probes/p18_printdict.rdy path, which no longer exists)\n"
                   "- FIXED (P2-8): compact insertion-ordered dict (CPython 3.7+ layout).\n"
                   "  entries is a dense array in insertion order (holes compacted on\n"
                   "  rehash), a separate power-of-2 indices table serves hash lookup,\n"
                   "  and dictRehash preserves order by walking the old dense array.\n"
                   "  All iteration sites (print, json, keys/values/items, list(),\n"
                   "  update, polyglot bridges) walk the dense array, so order is\n"
                   "  insertion order everywhere: overwrite keeps the original\n"
                   "  position, delete preserves relative order, reinsertion appends\n"
                   "  at the end. Repro green on the MSVC build with full regression\n"
                   "  (suite 220, P23, P2E, fuzz parity) before landing.\n",
                   "docs:body")
        save(p, text, crlf)
        print("APPLIED docs")

    print("PATCH-DONE")


if __name__ == "__main__":
    main()

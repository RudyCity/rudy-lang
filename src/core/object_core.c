#include "rudy/core/object.h"
#include "rudy/tooling/flutter_engine.h"
#include "rudy/runtime/gpu.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint32_t hashObjectComplex(Obj* obj) {
    int framesBefore = vm.frameCount;
    if (obj->type == OBJ_BYTES) {
        ObjBytes* bytesObj = (ObjBytes*)obj;
        uint32_t hash = 2166136261u;
        for (int i = 0; i < bytesObj->length; i++) {
            hash ^= bytesObj->bytes[i];
            hash *= 16777619u;
        }
        return hash;
    }
    if (obj->type == OBJ_COMPLEX) {
        ObjComplex* c = (ObjComplex*)obj;
        // Simple hash combination
        uint32_t hr = hashValue(NUMBER_VAL(c->real));
        uint32_t hi = hashValue(NUMBER_VAL(c->imag));
        return hr ^ (hi * 16777619u);
    }
    if (obj->type == OBJ_BYTEARRAY) {
        // bytearray is unhashable in Python, but we'll return ptr hash or 0, or just hash it.
        // Actually, Rudy allows hashing lists. So let's hash bytearrays.
        ObjByteArray* ba = (ObjByteArray*)obj;
        uint32_t hash = 2166136261u;
        for (int i = 0; i < ba->count; i++) {
            hash ^= ba->bytes[i];
            hash *= 16777619u;
        }
        return hash;
    }
    if (obj->type == OBJ_DICT) {
        ObjDict* dict = (ObjDict*)obj;
        uint32_t hash = 0;
        for (int i = 0; i < dict->capacity; i++) {
            if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
                uint32_t kvHash = hashValue(dict->entries[i].key);
                if (vm.exceptionRaised || vm.frameCount < framesBefore) return 0;
                kvHash *= 16777619u;
                kvHash ^= hashValue(dict->entries[i].value);
                if (vm.exceptionRaised || vm.frameCount < framesBefore) return 0;
                hash += kvHash;
            }
        }
        return hash;
    }
    if (obj->type == OBJ_SET) {
        ObjSet* set = (ObjSet*)obj;
        uint32_t hash = 0;
        for (int i = 0; i < set->capacity; i++) {
            if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                hash += hashValue(set->entries[i].key);
                if (vm.exceptionRaised || vm.frameCount < framesBefore) return 0;
            }
        }
        return hash;
    }
    if (obj->type == OBJ_TUPLE) {
        ObjTuple* tuple = (ObjTuple*)obj;
        uint32_t hash = 2166136261u;
        for (int i = 0; i < tuple->items.count; i++) {
            hash ^= hashValue(tuple->items.values[i]);
            if (vm.exceptionRaised || vm.frameCount < framesBefore) return 0;
            hash *= 16777619u;
        }
        return hash;
    }
    if (obj->type == OBJ_INSTANCE) {
        ObjInstance* instance = (ObjInstance*)obj;
        Value hashMethod;
        if (vm.hashStringDunder != NULL && tableGet(&instance->klass->methods, vm.hashStringDunder, &hashMethod)) {
            if (IS_CLOSURE(hashMethod)) {
                ObjBoundMethod* bound = newBoundMethod(OBJ_VAL(instance), AS_CLOSURE(hashMethod));
                Value result = vmInvokeCallable(OBJ_VAL(bound), 0, NULL);
                if (vm.exceptionRaised || vm.frameCount < framesBefore) return 0;
                if (IS_INT(result)) return (uint32_t)AS_INT(result);
                if (IS_FLOAT(result)) return (uint32_t)AS_FLOAT(result);
            }
        }
    }
    uintptr_t ptr = (uintptr_t)obj;
    return (uint32_t)(ptr ^ (ptr >> 16));
}

Obj* allocateObject(size_t size, ObjType type) {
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
    object->type = type;
    object->isMarked = false;
    object->generation = 0; // Gen 0 (Nursery)

    object->next = vm.objects;
    vm.objects = object;

#ifdef DEBUG_LOG_GC
    printf("%p allocate %zu for %d\n", (void*)object, size, type);
#endif

    return object;
}

uint32_t hashString(const char* key, int length) {
    uint32_t hash = 2166136261u;
    int i = 0;
    for (; i + 4 <= length; i += 4) {
        hash = (hash ^ (uint8_t)key[i + 0]) * 16777619u;
        hash = (hash ^ (uint8_t)key[i + 1]) * 16777619u;
        hash = (hash ^ (uint8_t)key[i + 2]) * 16777619u;
        hash = (hash ^ (uint8_t)key[i + 3]) * 16777619u;
    }
    for (; i < length; i++) {
        hash = (hash ^ (uint8_t)key[i]) * 16777619u;
    }
    return hash;
}

static ObjString* allocateString(char* chars, int length, uint32_t hash) {
    ObjString* string = ALLOCATE_OBJ(ObjString, OBJ_STRING);
    string->length = length;
    string->chars = chars;
    string->hash = hash;
    string->cachedGlobalEntry = NULL;
    string->cachedGlobalVersion = 0;
    string->isInterned = true;
    string->ssoBuffer[0] = '\0';

    push(OBJ_VAL(string));
    tableSet(&vm.strings, string, NONE_VAL);
    pop();

    return string;
}

static ObjString* allocateStringSSO(const char* chars, int length, uint32_t hash) {
    ObjString* string = ALLOCATE_OBJ(ObjString, OBJ_STRING);
    string->length = length;
    string->hash = hash;
    string->cachedGlobalEntry = NULL;
    string->cachedGlobalVersion = 0;
    string->isInterned = true;
    if (length > 0 && chars != NULL) {
        memcpy(string->ssoBuffer, chars, length);
    }
    string->ssoBuffer[length] = '\0';
    string->chars = string->ssoBuffer;

    push(OBJ_VAL(string));
    tableSet(&vm.strings, string, NONE_VAL);
    pop();

    return string;
}

static ObjString* allocateDynamicString(char* chars, int length, uint32_t hash) {
    ObjString* string = ALLOCATE_OBJ(ObjString, OBJ_STRING);
    string->length = length;
    string->chars = chars;
    string->hash = hash;
    string->cachedGlobalEntry = NULL;
    string->cachedGlobalVersion = 0;
    string->isInterned = false;
    string->ssoBuffer[0] = '\0';
    return string;
}

static ObjString* allocateDynamicStringSSO(const char* chars, int length, uint32_t hash) {
    ObjString* string = ALLOCATE_OBJ(ObjString, OBJ_STRING);
    string->length = length;
    string->hash = hash;
    string->cachedGlobalEntry = NULL;
    string->cachedGlobalVersion = 0;
    string->isInterned = false;
    if (length > 0 && chars != NULL) {
        memcpy(string->ssoBuffer, chars, length);
    }
    string->ssoBuffer[length] = '\0';
    string->chars = string->ssoBuffer;
    return string;
}

ObjString* copyString(const char* chars, int length) {
    uint32_t hash = hashString(chars, length);
    ObjString* interned = tableFindString(&vm.strings, chars, length, hash);
    if (interned != NULL) return interned;

    if (length <= RUDY_SSO_MAX) {
        return allocateStringSSO(chars, length, hash);
    }

    char* heapChars = ALLOCATE(char, length + 1);
    memcpy(heapChars, chars, length);
    heapChars[length] = '\0';
    return allocateString(heapChars, length, hash);
}

ObjString* takeString(char* chars, int length) {
    uint32_t hash = hashString(chars, length);
    ObjString* interned = tableFindString(&vm.strings, chars, length, hash);
    if (interned != NULL) {
        FREE_ARRAY(char, chars, length + 1);
        return interned;
    }

    if (length <= RUDY_SSO_MAX) {
        ObjString* res = allocateStringSSO(chars, length, hash);
        FREE_ARRAY(char, chars, length + 1);
        return res;
    }

    return allocateString(chars, length, hash);
}

ObjString* copyDynamicString(const char* chars, int length) {
    uint32_t hash = 0; /* P1-7: dynamic strings hash lazily on first use */
    if (length <= RUDY_SSO_MAX) {
        return allocateDynamicStringSSO(chars, length, hash);
    }
    char* heapChars = ALLOCATE(char, length + 1);
    memcpy(heapChars, chars, length);
    heapChars[length] = '\0';
    return allocateDynamicString(heapChars, length, hash);
}

ObjString* takeDynamicString(char* chars, int length) {
    uint32_t hash = 0; /* P1-7: dynamic strings hash lazily on first use */
    if (length <= RUDY_SSO_MAX) {
        ObjString* res = allocateDynamicStringSSO(chars, length, hash);
        FREE_ARRAY(char, chars, length + 1);
        return res;
    }
    return allocateDynamicString(chars, length, hash);
}

/* KI-3 (P1-7 full): materialize a cons cell's bytes in place. Iterative
   left-spine walk with an explicit right-subtree stack, so accumulation
   chains tens of thousands of nodes deep cannot overflow the C stack.
   The node mutates from cons to flat with identical content and length;
   children are simply unlinked and become collectable once no other
   reference keeps them alive. Never called during GC: flattening allocates. */
ObjString* objStringFlattenSlow(ObjString* s) {
    int total = s->length;
    int off = 0;
    char* buf;
    size_t cap = 64;
    size_t n = 0;
    ObjString** pending;
    ObjString* cur = s;

    if (total <= RUDY_SSO_MAX) {
        buf = s->ssoBuffer;
    } else {
        buf = ALLOCATE(char, (size_t)total + 1);
    }
    pending = ALLOCATE(ObjString*, cap);
    while (cur != NULL) {
        while (cur->isCons) {
            if (n == cap) {
                cap *= 2;
                pending = reallocate(pending, cap / 2 * sizeof(ObjString*),
                                     cap * sizeof(ObjString*));
            }
            pending[n++] = cur->consRight;
            cur = cur->consLeft;
        }
        /* cur is a flat leaf here (guaranteed: cons nodes are expanded above) */
        if (cur->length > 0) memcpy(buf + off, objStringChars(cur), (size_t)cur->length);
        off += cur->length;
        cur = (n > 0) ? pending[--n] : NULL;
    }
    FREE_ARRAY(ObjString*, pending, (int)cap);

    s->consLeft = NULL;
    s->consRight = NULL;
    s->isCons = false;
    s->chars = buf;
    buf[total] = '\0';
    return s;
}

/* KI-3 (P1-7 full): string+string production point. Small results stay
   eager-flat (identical allocation behavior to the historical code); larger
   results become an immutable cons cell. Callers must keep left and right
   reachable across the allocations inside (VM stack slots do). Returns NULL
   if the combined length would overflow the int length field. */
ObjString* newConsString(ObjString* left, ObjString* right) {
    int64_t total64 = (int64_t)left->length + (int64_t)right->length;
    int total;
    ObjString* node;

    if (total64 > 2147483647LL) return NULL;
    total = (int)total64;

    if (!left->isCons && !right->isCons && total <= RUDY_CONS_EAGER_MAX) {
        if (total <= RUDY_SSO_MAX) {
            char ssoBuf[16];
            if (left->length > 0) memcpy(ssoBuf, objStringChars(left), (size_t)left->length);
            if (right->length > 0) memcpy(ssoBuf + left->length, objStringChars(right), (size_t)right->length);
            ssoBuf[total] = '\0';
            return copyDynamicString(ssoBuf, total);
        }
        {
            char* chars = ALLOCATE(char, (size_t)total + 1);
            if (left->length > 0) memcpy(chars, objStringChars(left), (size_t)left->length);
            if (right->length > 0) memcpy(chars + left->length, objStringChars(right), (size_t)right->length);
            chars[total] = '\0';
            return takeDynamicString(chars, total);
        }
    }

    node = ALLOCATE_OBJ(ObjString, OBJ_STRING);
    node->length = total;
    node->hash = 0;
    node->chars = NULL;
    node->consLeft = left;
    node->consRight = right;
    node->cachedGlobalEntry = NULL;
    node->cachedGlobalVersion = 0;
    node->isInterned = false;
    node->isCons = true;
    return node;
}

/* P1-7: lazily compute and cache a string's hash. Dynamic (non-interned)
   strings start with hash == 0; the first hash-dependent operation fills it
   in. Idempotent and GC-safe: the cached value never changes afterwards. */
uint32_t objStringHash(ObjString* string) {
    if (string == NULL) return 0;
    if (string->isCons) string = objStringFlattenSlow(string); /* KI-3 (P1-7 full) */
    if (string->hash == 0) {
        string->hash = hashString(objStringChars(string), string->length);
    }
    return string->hash;
}

ObjBytes* allocateBytes(const uint8_t* bytes, int length) {
    ObjBytes* obj = ALLOCATE_OBJ(ObjBytes, OBJ_BYTES);
    push(OBJ_VAL(obj)); /* KI-27 (T31): buffer allocates after */
    obj->length = length;
    if (length > 0 && bytes != NULL) {
        obj->bytes = ALLOCATE(uint8_t, length);
        memcpy(obj->bytes, bytes, length);
    } else if (length > 0) {
        obj->bytes = ALLOCATE(uint8_t, length);
        memset(obj->bytes, 0, length);
    } else {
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
    if (capacity > 0) {
        obj->bytes = ALLOCATE(uint8_t, capacity);
        memset(obj->bytes, 0, capacity);
    } else {
        obj->bytes = NULL;
    }
    pop(); /* KI-27 (T31): bytearray */
    return obj;
}

ObjComplex* allocateComplex(double real, double imag) {
    ObjComplex* obj = ALLOCATE_OBJ(ObjComplex, OBJ_COMPLEX);
    obj->real = real;
    obj->imag = imag;
    return obj;
}

ObjList* newList(void) {
    ObjList* list = ALLOCATE_OBJ(ObjList, OBJ_LIST);
    initValueArray(&list->items);
    return list;
}

ObjTuple* newTuple(int count) {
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

void listAppend(ObjList* list, Value value) {
    if (list->items.count < list->items.capacity) {
        list->items.values[list->items.count++] = value;
    } else {
        /* KI-27 (T31): growth path reallocates through the GC-aware
         * allocator; the caller's value may be a fresh unrooted object. */
        push(value);
        push(OBJ_VAL(list)); /* KI-27 (T33): the list itself may be a fresh
                              * unrooted C local being built by append */
        writeValueArray(&list->items, value);
        pop();
        pop();
    }
    /* C-1: barrier — record the list if old and the value is young. */
    gcWriteBarrier((Obj*)list, value);
}

bool listPop(ObjList* list, Value* outValue) {
    if (list->items.count == 0) return false;
    list->items.count--;
    if (outValue != NULL) {
        *outValue = list->items.values[list->items.count];
    }
    return true;
}

bool listInsert(ObjList* list, int index, Value value) {
    if (index < 0) index = 0;
    if (index > list->items.count) index = list->items.count;

    /* KI-27 (T31): the capacity growth below reallocates while the
     * caller's value has not landed yet - keep it rooted throughout. */
    push(value);
    writeValueArray(&list->items, NONE_VAL);
    for (int i = list->items.count - 1; i > index; i--) {
        list->items.values[i] = list->items.values[i - 1];
    }
    list->items.values[index] = value;
    pop(); /* KI-27 (T31): listInsert */
    gcWriteBarrier((Obj*)list, value);
    return true;
}

bool listRemove(ObjList* list, int index, Value* outValue) {
    if (index < 0 || index >= list->items.count) return false;
    if (outValue != NULL) {
        *outValue = list->items.values[index];
    }
    for (int i = index; i < list->items.count - 1; i++) {
        list->items.values[i] = list->items.values[i + 1];
    }
    list->items.count--;
    return true;
}

#define DICT_MAX_LOAD 0.75

ObjDict* newDict(void) {
    ObjDict* dict = ALLOCATE_OBJ(ObjDict, OBJ_DICT);
    dict->count = 0;
    dict->used = 0;       /* KI-11 (P2-8): compact dict */
    dict->capacity = 0;
    dict->entries = NULL;
    dict->indices = NULL; /* KI-11 (P2-8): compact dict */
    dict->isPyHandle = false;
    dict->isFrozen = false;
    dict->dequeState = 0; /* P1-7: memoized deque-view check, unknown yet */
    return dict;
}

ObjSet* newSet(void) {
    ObjSet* set = ALLOCATE_OBJ(ObjSet, OBJ_SET);
    set->count = 0;
    set->capacity = 0;
    set->entries = NULL;
    return set;
}

/* ---- KI-11 (P2-8): compact insertion-ordered dict ----------------------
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
        if (objStringChars(s1)[0] != objStringChars(keyStr)[0]) return false;
        return memcmp(objStringChars(s1), objStringChars(keyStr), (size_t)s1->length) == 0;
    }
    if (key.type == VAL_INT && entry->key.type == VAL_INT) {
        return entry->key.as.integer == key.as.integer;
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

bool setSet(ObjSet* set, Value key) {
    int framesBefore = vm.frameCount;
    if (set->count + 1 > (set->capacity * 3) / 4) {
        /* KI-27 (T31): entry-array growth reallocates through the GC
         * allocator; the caller's key may be a fresh unrooted value. */
        push(key);
        push(OBJ_VAL(set)); /* KI-27 (T33): the set itself may be a fresh unrooted C local */
        int capacity = GROW_CAPACITY(set->capacity);
        SetEntry* entries = ALLOCATE(SetEntry, capacity);
        memset(entries, 0, sizeof(SetEntry) * (size_t)capacity);
        set->count = 0;
        for (int i = 0; i < set->capacity; i++) {
            SetEntry* entry = &set->entries[i];
            if (!entry->isOccupied) continue;
            uint32_t hash = entry->hash;
            uint32_t index = hash & (capacity - 1);
            for (;;) {
                SetEntry* dest = &entries[index];
                if (!dest->isOccupied) {
                    if (!dest->isTombstone) {
                        dest->key = entry->key;
                        dest->hash = entry->hash;
                        dest->isOccupied = true;
                        dest->isTombstone = false;
                        set->count++;
                        break;
                    }
                }
                index = (index + 1) & (capacity - 1);
            }
        }
        FREE_ARRAY(SetEntry, set->entries, set->capacity);
        set->entries = entries;
        set->capacity = capacity;
        pop(); /* KI-27 (T31): setSet */
        pop(); /* KI-27 (T33): set container */
    }

    uint32_t hash = hashValue(key);
    if (vm.exceptionRaised || vm.frameCount < framesBefore) return false;
    uint32_t index = hash & (set->capacity - 1);
    SetEntry* tombstone = NULL;
    for (;;) {
        SetEntry* entry = &set->entries[index];
        if (!entry->isOccupied) {
            if (!entry->isTombstone) {
                entry = tombstone != NULL ? tombstone : entry;
                entry->key = key;
                entry->hash = hash;
                entry->isOccupied = true;
                entry->isTombstone = false;
                if (tombstone == NULL) set->count++;
                if (IS_OBJ(key)) gcWriteBarrier((Obj*)set, key);
                return true;
            } else {
                if (tombstone == NULL) tombstone = entry;
            }
        } else if (entry->hash == hash && valuesEqual(entry->key, key)) {
            return false;
        }
        index = (index + 1) & (set->capacity - 1);
    }
}

bool setGet(ObjSet* set, Value key) {
    if (set->count == 0) return false;
    int framesBefore = vm.frameCount;
    uint32_t hash = hashValue(key);
    if (vm.exceptionRaised || vm.frameCount < framesBefore) return false;
    uint32_t index = hash & (set->capacity - 1);
    for (;;) {
        SetEntry* entry = &set->entries[index];
        if (!entry->isOccupied) {
            if (!entry->isTombstone) return false;
        } else if (entry->hash == hash && valuesEqual(entry->key, key)) {
            return true;
        }
        index = (index + 1) & (set->capacity - 1);
    }
}

bool setDelete(ObjSet* set, Value key) {
    if (set->count == 0) return false;
    int framesBefore = vm.frameCount;
    uint32_t hash = hashValue(key);
    if (vm.exceptionRaised || vm.frameCount < framesBefore) return false;
    uint32_t index = hash & (set->capacity - 1);
    for (;;) {
        SetEntry* entry = &set->entries[index];
        if (!entry->isOccupied) {
            if (!entry->isTombstone) return false;
        } else if (entry->hash == hash && valuesEqual(entry->key, key)) {
            entry->isOccupied = false;
            entry->isTombstone = true;
            entry->key = NONE_VAL;
            return true;
        }
        index = (index + 1) & (set->capacity - 1);
    }
}

bool dictSet(ObjDict* dict, Value key, Value value) {
    if (dict->isFrozen) {
        runtimeError("TypeError: frozendict does not support item assignment.");
        return false;
    }
    /* P1-7: writing "_type" may (un)become a deque view; drop the memo. */
    if (IS_STRING(key)) {
        ObjString* dk = AS_STRING(key);
        if (dk->length == 5 && memcmp(objStringChars(dk), "_type", 5) == 0) dict->dequeState = 0;
    }
    int framesBefore = vm.frameCount;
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
    if (vm.exceptionRaised || vm.frameCount < framesBefore) return false;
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

bool dictGet(ObjDict* dict, Value key, Value* outValue) {
    if (dict == NULL || dict->count == 0 || dict->capacity == 0) return false;

    int framesBefore = vm.frameCount;
    uint32_t hash = hashValue(key);
    if (vm.exceptionRaised || vm.frameCount < framesBefore) return false;
    int idx = dictFindIdx(dict, key, hash, NULL);
    if (idx < 0) return false;

    if (outValue) *outValue = dict->entries[idx].value;
    return true;
}

bool dictGetByCString(ObjDict* dict, const char* strKey, Value* outValue) {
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
                if (s->length == len && memcmp(objStringChars(s), strKey, (size_t)len) == 0) {
                    if (outValue) *outValue = entry->value;
                    return true;
                }
            }
        }
        i = (i + 1) & mask;
    }
    return false;
}

bool dictSetByCString(ObjDict* dict, const char* strKey, Value value) {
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
                    if (s->length == len && memcmp(objStringChars(s), strKey, (size_t)len) == 0) {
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

bool dictDelete(ObjDict* dict, Value key) {
    if (dict->isFrozen) {
        runtimeError("TypeError: frozendict does not support item deletion.");
        return false;
    }
    if (dict->count == 0 || dict->capacity == 0) return false;
    /* P1-7: "_type" deletes invalidate the memoized deque-view check. */
    if (IS_STRING(key)) {
        ObjString* dk = AS_STRING(key);
        if (dk->length == 5 && memcmp(objStringChars(dk), "_type", 5) == 0) dict->dequeState = 0;
    }

    int framesBefore = vm.frameCount;
    uint32_t hash = hashValue(key);
    if (vm.exceptionRaised || vm.frameCount < framesBefore) return false;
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

ObjFunction* newFunction(void) {
    ObjFunction* function = ALLOCATE_OBJ(ObjFunction, OBJ_FUNCTION);
    function->arity = 0;
    function->minArity = 0;
    function->defaultCount = 0;
    for (int i = 0; i < MAX_FUNCTION_PARAMS; i++) {
        function->defaults[i] = NONE_VAL;
    }
    function->upvalueCount = 0;
    function->name = NULL;
    function->isGenerator = false;
    function->isPythonDialect = false;
    function->includesSelf = true; /* KI-19: plain-function default */
    function->hasVarargs = false;
    function->hasKwargs = false;
    function->paramNameCount = 0;
    function->posOnlyCount = 0;
    function->kwOnlyStart = -1;
    for (int i = 0; i < MAX_FUNCTION_PARAMS; i++) {
        function->paramNames[i] = NULL;
        function->defaultForParam[i] = -1;
    }
    initChunk(&function->chunk);
    return function;
}

ObjClosure* newClosure(ObjFunction* function) {
    ObjUpvalue** upvalues = ALLOCATE(ObjUpvalue*, function->upvalueCount);
    for (int i = 0; i < function->upvalueCount; i++) {
        upvalues[i] = NULL;
    }

    ObjClosure* closure = ALLOCATE_OBJ(ObjClosure, OBJ_CLOSURE);
    closure->function = function;
    closure->upvalues = upvalues;
    closure->upvalueCount = function->upvalueCount;
    closure->module = NULL;
    return closure;
}

ObjUpvalue* newUpvalue(Value* slot) {
    ObjUpvalue* upvalue = ALLOCATE_OBJ(ObjUpvalue, OBJ_UPVALUE);
    upvalue->closed = NONE_VAL;
    upvalue->location = slot;
    upvalue->next = NULL;
    return upvalue;
}

ObjNative* newNative(NativeFn function, const char* name, int arity) {
    ObjNative* native = ALLOCATE_OBJ(ObjNative, OBJ_NATIVE);
    push(OBJ_VAL(native)); /* KI-27 (T25): name interning allocates -> GC may run */
    native->function = function;
    native->name = copyString(name, (int)strlen(name));
    native->arity = arity;
    pop();
    return native;
}

ObjFile* newFile(FILE* handle, const char* path, const char* mode) {
    ObjFile* file = ALLOCATE_OBJ(ObjFile, OBJ_FILE);
    file->handle = handle;
    file->isOpen = (handle != NULL);
    file->path = _strdup(path);
    file->mode = _strdup(mode);
    file->encoding = _strdup("utf-8");
    file->deleteOnClose = false; /* KI-5: opt-in via tempfile.NamedTemporaryFile */
    return file;
}

ObjClass* newClass(ObjString* name) {
    ObjClass* klass = ALLOCATE_OBJ(ObjClass, OBJ_CLASS);
    /* KI-25 follow-up (KI-27 class): the mro array is allocated AFTER the
     * class is linked into vm.objects but BEFORE any root reaches it - a
     * forced GC there sweeps the half-built class and the next GC walks
     * the corrupted vm.objects node (DEBUG_STRESS_GC proved this in
     * suite 184's class-statement path). Root the class for the whole
     * construction window; the push/pop pair is balanced so every caller
     * sees an unchanged stack (same discipline the string/intern
     * constructors in this file already follow). */
    /* KI-27 (T31): assign every GC-visible field BEFORE the push - the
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
}

ObjInstance* newInstance(ObjClass* klass) {
    ObjInstance* instance = ALLOCATE_OBJ(ObjInstance, OBJ_INSTANCE);
    instance->klass = klass;
    initTable(&instance->fields);
    instance->fieldCount = 0;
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

ObjBoundMethod* newBoundMethod(Value receiver, ObjClosure* method) {
    ObjBoundMethod* bound = ALLOCATE_OBJ(ObjBoundMethod, OBJ_BOUND_METHOD);
    bound->receiver = receiver;
    bound->method = method;
    return bound;
}

ObjProperty* newProperty(Value getter, Value setter, Value deleter) {
    ObjProperty* prop = ALLOCATE_OBJ(ObjProperty, OBJ_PROPERTY);
    prop->getter = getter;
    prop->setter = setter;
    prop->deleter = deleter;
    return prop;
}

ObjModule* newModule(ObjString* name) {
    ObjModule* module = ALLOCATE_OBJ(ObjModule, OBJ_MODULE);
    module->name = name;
    initTable(&module->globals);
    return module;
}

ObjLazyModule* newLazyModule(ObjString* name) {
    ObjLazyModule* lazy = ALLOCATE_OBJ(ObjLazyModule, OBJ_LAZY_MODULE);
    lazy->name = name;
    lazy->loaded = NULL;
    lazy->loading = false;
    return lazy;
}

ObjTypeAlias* newTypeAlias(ObjString* name, Value resolver) {
    ObjTypeAlias* result = ALLOCATE_OBJ(ObjTypeAlias, OBJ_TYPE_ALIAS);
    result->name = name;
    result->resolver = resolver;
    result->cached = NONE_VAL;
    result->evaluated = false;
    result->evaluating = false;
    return result;
}

ObjSentinel* newSentinel(ObjString* name) {
    ObjSentinel* result = ALLOCATE_OBJ(ObjSentinel, OBJ_SENTINEL);
    result->name = name;
    return result;
}

ObjIterator* newIterator(RudyIteratorKind kind) {
    ObjIterator* it = ALLOCATE_OBJ(ObjIterator, OBJ_ITERATOR);
    it->kind = kind;
    initValueArray(&it->sources);
    it->cursor = 0;
    it->ordinal = 0;
    it->completed = false;
    return it;
}

ObjGenerator* newGenerator(ObjClosure* closure) {
    ObjGenerator* gen = ALLOCATE_OBJ(ObjGenerator, OBJ_GENERATOR);
    gen->closure = closure;
    gen->ipOffset = 0;
    gen->slotCount = 0;
    gen->frameSlots = NULL;
    gen->isCompleted = false;
    return gen;
}

ObjFfiLib* newFfiLib(void* handle, const char* path) {
    ObjFfiLib* lib = ALLOCATE_OBJ(ObjFfiLib, OBJ_FFI_LIB);
    lib->handle = handle;
    lib->path = _strdup(path);
    return lib;
}

ObjFfiFunc* newFfiFunc(void* funcPtr, const char* name, const char* returnType, ObjList* argTypes) {
    ObjFfiFunc* func = ALLOCATE_OBJ(ObjFfiFunc, OBJ_FFI_FUNC);
    func->funcPtr = funcPtr;
    func->name = _strdup(name);
    func->returnType = _strdup(returnType);
    func->argTypes = argTypes;
    return func;
}

ObjSqliteDb* newSqliteDb(const char* path) {
    ObjSqliteDb* db = ALLOCATE_OBJ(ObjSqliteDb, OBJ_SQLITE_DB);
    db->path = _strdup(path);
    db->isOpen = true;
    db->nativeDb = NULL;
    initTable(&db->tables);
    return db;
}

ObjThread* newThread(Value target, Value args) {
    ObjThread* t = ALLOCATE_OBJ(ObjThread, OBJ_THREAD);
    t->handle = NULL;
    t->target = target;
    t->args = args;
    t->isAlive = false;
    return t;
}

ObjLock* newLock(void) {
    ObjLock* lock = ALLOCATE_OBJ(ObjLock, OBJ_LOCK);
    lock->mutex = NULL;
    lock->isLocked = false;
    return lock;
}

ObjActor* newActor(int actorId, Value target, Value args) {
    ObjActor* actor = ALLOCATE_OBJ(ObjActor, OBJ_ACTOR);
    actor->actorId = actorId;
    actor->target = target;
    actor->args = args;
    initValueArray(&actor->inbox);
    actor->head = 0;
    actor->tail = 0;
    actor->isRunning = false;
    actor->handle = NULL;
    actor->mutex = NULL;
    return actor;
}

ObjTask* newTask(Value target, Value args) {
    ObjTask* task = ALLOCATE_OBJ(ObjTask, OBJ_TASK);
    task->target = target;
    task->args = args;
    task->result = NONE_VAL;
    task->isDone = false;
    return task;
}

ObjRecordDef* newRecordDef(ObjString* name, int fieldCount, ObjString** fieldNames) {
    ObjRecordDef* def = ALLOCATE_OBJ(ObjRecordDef, OBJ_RECORD_DEF);
    push(OBJ_VAL(def)); /* KI-27 (T31): name array allocates after */
    def->name = name;
    def->fieldCount = fieldCount;
    def->fieldNames = ALLOCATE(ObjString*, fieldCount);
    for (int i = 0; i < fieldCount; i++) {
        def->fieldNames[i] = fieldNames[i];
    }
    pop(); /* KI-27 (T31): recorddef */
    return def;
}

ObjRecord* newRecord(ObjRecordDef* def) {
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

ObjChannel* newChannel(int capacity) {
    ObjChannel* chan = ALLOCATE_OBJ(ObjChannel, OBJ_CHANNEL);
    chan->capacity = capacity;
    chan->isClosed = false;
    initValueArray(&chan->items);
    return chan;
}

ObjActorPool* newActorPool(int size, Value workerFn) {
    ObjActorPool* pool = ALLOCATE_OBJ(ObjActorPool, OBJ_ACTOR_POOL);
    pool->size = size > 0 ? size : 1;
    pool->workerFn = workerFn;
    pool->isClosed = false;
    return pool;
}

ObjEnum* newEnum(ObjString* name) {
    ObjEnum* e = ALLOCATE_OBJ(ObjEnum, OBJ_ENUM);
    e->name = name;
    initTable(&e->values);
    return e;
}

ObjSupervisor* newSupervisor(ObjString* strategy) {
    ObjSupervisor* sup = ALLOCATE_OBJ(ObjSupervisor, OBJ_SUPERVISOR);
    sup->strategy = strategy;
    initValueArray(&sup->supervisedActors);
    initValueArray(&sup->restartCounts);
    return sup;
}

ObjRingBuffer* newRingBuffer(int capacity) {
    ObjRingBuffer* rb = ALLOCATE_OBJ(ObjRingBuffer, OBJ_RING_BUFFER);
    push(OBJ_VAL(rb)); /* KI-27 (T31): buffer allocates after */
    rb->capacity = capacity > 0 ? capacity : 16;
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;
    rb->buffer = ALLOCATE(Value, rb->capacity);
    for (int i = 0; i < rb->capacity; i++) rb->buffer[i] = NONE_VAL;
    pop(); /* KI-27 (T31): ringbuffer */
    return rb;
}

ObjDataFrame* newDataFrame(int numRows, int numCols, ObjString** colNames, ValueArray* columns) {
    ObjDataFrame* df = ALLOCATE_OBJ(ObjDataFrame, OBJ_DATAFRAME);
    df->numRows = numRows;
    df->numCols = numCols;
    df->colNames = colNames;
    df->columns = columns;
    return df;
}

ObjFlutterEngine* newFlutterEngine(ObjString* projectDir) {
    ObjFlutterEngine* fe = ALLOCATE_OBJ(ObjFlutterEngine, OBJ_FLUTTER_ENGINE);
    fe->projectDir = projectDir;
    /* No embedder -> nothing is running; the platform-channel queue still works
     * so code can be written and unit-tested without the Flutter engine. */
    fe->isRunning = isFlutterEmbedderLoaded();
    fe->pid = 0;
    fe->embedderHandle = NULL;
    initTable(&fe->channels);
    return fe;
}

ObjWebSocketServer* newWebSocketServer(ObjString* host, int port) {
    ObjWebSocketServer* ws = ALLOCATE_OBJ(ObjWebSocketServer, OBJ_WEBSOCKET_SERVER);
    ws->host = host;
    ws->port = port;
    ws->isRunning = true;
    initValueArray(&ws->inMessages);
    return ws;
}

ObjGuiWindow* newGuiWindow(ObjString* title, int width, int height) {
    ObjGuiWindow* win = ALLOCATE_OBJ(ObjGuiWindow, OBJ_GUI_WINDOW);
    win->title = title;
    win->width = width > 0 ? width : 800;
    win->height = height > 0 ? height : 600;
    win->isOpen = true;
    initValueArray(&win->drawCommands);
    return win;
}

ObjRegexMatch* newRegexMatch(ObjString* string, int groupCount) {
    ObjRegexMatch* match = ALLOCATE_OBJ(ObjRegexMatch, OBJ_REGEX_MATCH);
    push(OBJ_VAL(match)); /* KI-27 (T31): group arrays allocate after */
    match->string = string;
    match->groupCount = groupCount;
    match->groups = NULL;
    match->starts = NULL;
    match->ends = NULL;
    if (groupCount > 0) {
        match->groups = ALLOCATE(ObjString*, groupCount);
        for (int i = 0; i < groupCount; i++) match->groups[i] = NULL;
        match->starts = ALLOCATE(int, groupCount);
        match->ends = ALLOCATE(int, groupCount);
    }
    pop(); /* KI-27 (T31) */
    return match;
}

ObjArgParser* newArgParser(ObjString* prog, ObjString* description, ObjString* epilog) {
    ObjArgParser* parser = ALLOCATE_OBJ(ObjArgParser, OBJ_ARG_PARSER);
    parser->prog = prog;
    parser->description = description;
    parser->epilog = epilog;
    parser->args = NULL;
    parser->argCount = 0;
    parser->argCapacity = 0;
    return parser;
}

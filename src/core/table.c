#include "rudy/core/table.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
/* KI-27 (T31): tableSet roots its key/value across growth - needs the
 * VM stack. object_core.c already reaches the runtime layer this way. */
#include "rudy/runtime/vm.h"

#define TABLE_MAX_LOAD 0.75

void initTable(Table* table) {
    table->count = 0;
    table->capacity = 0;
    table->entries = NULL;
}

void freeTable(Table* table) {
    FREE_ARRAY(Entry, table->entries, table->capacity);
    initTable(table);
}

static inline Entry* findEntry(Entry* entries, int capacity, ObjString* key) {
    if (capacity == 0) return NULL;
    uint32_t index = key->hash & (capacity - 1);
    Entry* tombstone = NULL;

    for (;;) {
        Entry* entry = &entries[index];
        if (entry->key == NULL) {
            if (IS_NONE(entry->value)) {
                // Empty entry
                return tombstone != NULL ? tombstone : entry;
            } else {
                // We found a tombstone
                if (tombstone == NULL) tombstone = entry;
            }
        } else if (entry->key == key) {
            // We found the key
            return entry;
        }

        index = (index + 1) & (capacity - 1);
    }
}

static inline Entry* findEntrySimple(Entry* entries, int capacity, ObjString* key) {
    uint32_t index = key->hash & (capacity - 1);
    for (;;) {
        Entry* entry = &entries[index];
        if (entry->key == NULL) return entry;
        index = (index + 1) & (capacity - 1);
    }
}

static void adjustCapacity(Table* table, int capacity) {
    Entry* entries = ALLOCATE(Entry, capacity);
    for (int i = 0; i < capacity; i++) {
        entries[i].key = NULL;
        entries[i].value = NONE_VAL;
    }

    table->count = 0;
    for (int i = 0; i < table->capacity; i++) {
        Entry* entry = &table->entries[i];
        if (entry->key == NULL) continue;

        Entry* dest = findEntrySimple(entries, capacity, entry->key);
        dest->key = entry->key;
        dest->value = entry->value;
        table->count++;
    }

    FREE_ARRAY(Entry, table->entries, table->capacity);
    table->entries = entries;
    table->capacity = capacity;
}

bool tableGet(Table* table, ObjString* key, Value* value) {
    if (table->count == 0) return false;

    Entry* entry = findEntry(table->entries, table->capacity, key);
    if (entry == NULL || entry->key == NULL) return false;

    *value = entry->value;
    return true;
}

bool tableSet(Table* table, ObjString* key, Value value) {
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

    Entry* entry = findEntry(table->entries, table->capacity, key);
    bool isNewKey = entry->key == NULL;
    if (isNewKey && IS_NONE(entry->value)) table->count++;

    entry->key = key;
    entry->value = value;
    return isNewKey;
}

bool tableDelete(Table* table, ObjString* key) {
    if (table->count == 0) return false;

    Entry* entry = findEntry(table->entries, table->capacity, key);
    if (entry->key == NULL) return false;

    // Place a tombstone in the entry
    entry->key = NULL;
    entry->value = BOOL_VAL(true);
    return true;
}

void tableAddAll(Table* from, Table* to) {
    for (int i = 0; i < from->capacity; i++) {
        Entry* entry = &from->entries[i];
        if (entry->key != NULL) {
            tableSet(to, entry->key, entry->value);
        }
    }
}

ObjString* tableFindString(Table* table, const char* chars, int length, uint32_t hash) {
    if (table->count == 0 || table->capacity == 0) return NULL;

    uint32_t index = hash & (table->capacity - 1);
    for (;;) {
        Entry* entry = &table->entries[index];
        if (entry->key == NULL) {
            if (IS_NONE(entry->value)) return NULL;
        } else if (entry->key->hash == hash &&
                   entry->key->length == length &&
                   (length == 0 || objStringChars(entry->key)[0] == chars[0])) {
            if (length <= 8) {
                bool match = true;
                for (int k = 1; k < length; k++) {
                    if (objStringChars(entry->key)[k] != chars[k]) { match = false; break; }
                }
                if (match) return entry->key;
            } else if (memcmp(objStringChars(entry->key) + 1, chars + 1, (size_t)(length - 1)) == 0) {
                return entry->key;
            }
        }

        index = (index + 1) & (table->capacity - 1);
    }
}

Entry* tableFindEntry(Table* table, ObjString* key) {
    if (table->count == 0 || table->capacity == 0) return NULL;
    return findEntry(table->entries, table->capacity, key);
}

void tableRemoveWhite(Table* table) {
    for (int i = 0; i < table->capacity; i++) {
        Entry* entry = &table->entries[i];
        if (entry->key != NULL && !entry->key->obj.isMarked) {
            tableDelete(table, entry->key);
        }
    }
}

void markTable(Table* table) {
    for (int i = 0; i < table->capacity; i++) {
        Entry* entry = &table->entries[i];
        markObject((Obj*)entry->key);
        markValue(entry->value);
    }
}

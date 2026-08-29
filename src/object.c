#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/table.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#define ALLOCATE_OBJ(type, objectType) \
    (type*)allocateObject(sizeof(type), objectType)

static Obj* allocateObject(size_t size, ObjType type) {
    Obj* object = (Obj*)reallocate(NULL, 0, size);
    object->type = type;
    object->isMarked = false;

    object->next = vm.objects;
    vm.objects = object;

#ifdef DEBUG_LOG_GC
    printf("%p allocate %zu for %d\n", (void*)object, size, type);
#endif

    return object;
}

uint32_t hashString(const char* key, int length) {
    uint32_t hash = 2166136261u;
    for (int i = 0; i < length; i++) {
        hash ^= (uint8_t)key[i];
        hash *= 16777619;
    }
    return hash;
}

uint32_t hashValue(Value value) {
    switch (value.type) {
        case VAL_NONE: return 0;
        case VAL_BOOL: return AS_BOOL(value) ? 1 : 0;
        case VAL_INT: {
            uint64_t v = (uint64_t)AS_INT(value);
            return (uint32_t)(v ^ (v >> 32));
        }
        case VAL_FLOAT: {
            union { double d; uint64_t u; } u;
            u.d = AS_FLOAT(value);
            return (uint32_t)(u.u ^ (u.u >> 32));
        }
        case VAL_OBJ: {
            Obj* obj = AS_OBJ(value);
            if (obj->type == OBJ_STRING) {
                return ((ObjString*)obj)->hash;
            }
            // For other objects, hash by address
            uintptr_t ptr = (uintptr_t)obj;
            return (uint32_t)(ptr ^ (ptr >> 16));
        }
        default: return 0;
    }
}

static ObjString* allocateString(char* chars, int length, uint32_t hash) {
    ObjString* string = ALLOCATE_OBJ(ObjString, OBJ_STRING);
    string->length = length;
    string->chars = chars;
    string->hash = hash;

    push(OBJ_VAL(string));
    tableSet(&vm.strings, string, NONE_VAL);
    pop();

    return string;
}

ObjString* copyString(const char* chars, int length) {
    uint32_t hash = hashString(chars, length);
    ObjString* interned = tableFindString(&vm.strings, chars, length, hash);
    if (interned != NULL) return interned;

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

    return allocateString(chars, length, hash);
}

ObjList* newList(void) {
    ObjList* list = ALLOCATE_OBJ(ObjList, OBJ_LIST);
    initValueArray(&list->items);
    return list;
}

void listAppend(ObjList* list, Value value) {
    writeValueArray(&list->items, value);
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

    // Ensure capacity
    writeValueArray(&list->items, NONE_VAL);
    for (int i = list->items.count - 1; i > index; i--) {
        list->items.values[i] = list->items.values[i - 1];
    }
    list->items.values[index] = value;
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

// Dictionary Implementation
#define DICT_MAX_LOAD 0.75

ObjDict* newDict(void) {
    ObjDict* dict = ALLOCATE_OBJ(ObjDict, OBJ_DICT);
    dict->count = 0;
    dict->capacity = 0;
    dict->entries = NULL;
    return dict;
}

static DictEntry* findDictEntry(DictEntry* entries, int capacity, Value key, uint32_t hash) {
    uint32_t index = hash & (capacity - 1);
    DictEntry* tombstone = NULL;

    for (;;) {
        DictEntry* entry = &entries[index];
        if (!entry->isOccupied) {
            if (!entry->isTombstone) {
                return tombstone != NULL ? tombstone : entry;
            } else {
                if (tombstone == NULL) tombstone = entry;
            }
        } else if (entry->hash == hash && valuesEqual(entry->key, key)) {
            return entry;
        }

        index = (index + 1) & (capacity - 1);
    }
}

static void adjustDictCapacity(ObjDict* dict, int capacity) {
    DictEntry* entries = ALLOCATE(DictEntry, capacity);
    for (int i = 0; i < capacity; i++) {
        entries[i].key = NONE_VAL;
        entries[i].value = NONE_VAL;
        entries[i].hash = 0;
        entries[i].isOccupied = false;
        entries[i].isTombstone = false;
    }

    dict->count = 0;
    for (int i = 0; i < dict->capacity; i++) {
        DictEntry* entry = &dict->entries[i];
        if (!entry->isOccupied) continue;

        DictEntry* dest = findDictEntry(entries, capacity, entry->key, entry->hash);
        dest->key = entry->key;
        dest->value = entry->value;
        dest->hash = entry->hash;
        dest->isOccupied = true;
        dest->isTombstone = false;
        dict->count++;
    }

    FREE_ARRAY(DictEntry, dict->entries, dict->capacity);
    dict->entries = entries;
    dict->capacity = capacity;
}

bool dictSet(ObjDict* dict, Value key, Value value) {
    if (dict->count + 1 > dict->capacity * DICT_MAX_LOAD) {
        int capacity = GROW_CAPACITY(dict->capacity);
        adjustDictCapacity(dict, capacity);
    }

    uint32_t hash = hashValue(key);
    DictEntry* entry = findDictEntry(dict->entries, dict->capacity, key, hash);
    bool isNewKey = !entry->isOccupied;
    if (isNewKey && !entry->isTombstone) dict->count++;

    entry->key = key;
    entry->value = value;
    entry->hash = hash;
    entry->isOccupied = true;
    entry->isTombstone = false;
    return isNewKey;
}

bool dictGet(ObjDict* dict, Value key, Value* outValue) {
    if (dict->count == 0) return false;

    uint32_t hash = hashValue(key);
    DictEntry* entry = findDictEntry(dict->entries, dict->capacity, key, hash);
    if (!entry->isOccupied) return false;

    *outValue = entry->value;
    return true;
}

bool dictDelete(ObjDict* dict, Value key) {
    if (dict->count == 0) return false;

    uint32_t hash = hashValue(key);
    DictEntry* entry = findDictEntry(dict->entries, dict->capacity, key, hash);
    if (!entry->isOccupied) return false;

    entry->key = NONE_VAL;
    entry->value = NONE_VAL;
    entry->isOccupied = false;
    entry->isTombstone = true;
    return true;
}

ObjFunction* newFunction(void) {
    ObjFunction* function = ALLOCATE_OBJ(ObjFunction, OBJ_FUNCTION);
    function->arity = 0;
    function->upvalueCount = 0;
    function->name = NULL;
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
    native->function = function;
    native->name = copyString(name, (int)strlen(name));
    native->arity = arity;
    return native;
}

ObjFile* newFile(FILE* handle, const char* path, const char* mode) {
    ObjFile* file = ALLOCATE_OBJ(ObjFile, OBJ_FILE);
    file->handle = handle;
    file->isOpen = (handle != NULL);
    file->path = _strdup(path);
    file->mode = _strdup(mode);
    return file;
}

static void printCollectionValue(Value val) {
    if (IS_STRING(val)) {
        printf("'%s'", AS_CSTRING(val));
    } else {
        printValue(val);
    }
}

void printObject(Value value) {
    switch (OBJ_TYPE(value)) {
        case OBJ_STRING:
            printf("%s", AS_CSTRING(value));
            break;
        case OBJ_LIST: {
            ObjList* list = AS_LIST(value);
            printf("[");
            for (int i = 0; i < list->items.count; i++) {
                printCollectionValue(list->items.values[i]);
                if (i < list->items.count - 1) printf(", ");
            }
            printf("]");
            break;
        }
        case OBJ_DICT: {
            ObjDict* dict = AS_DICT(value);
            printf("{");
            int printed = 0;
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    if (printed > 0) printf(", ");
                    printCollectionValue(dict->entries[i].key);
                    printf(": ");
                    printCollectionValue(dict->entries[i].value);
                    printed++;
                }
            }
            printf("}");
            break;
        }
        case OBJ_FUNCTION: {
            ObjFunction* func = AS_FUNCTION(value);
            if (func->name == NULL) {
                printf("<script>");
            } else {
                printf("<function %s>", func->name->chars);
            }
            break;
        }
        case OBJ_CLOSURE: {
            ObjFunction* func = AS_CLOSURE(value)->function;
            if (func->name == NULL) {
                printf("<script>");
            } else {
                printf("<function %s>", func->name->chars);
            }
            break;
        }
        case OBJ_UPVALUE:
            printf("<upvalue>");
            break;
        case OBJ_NATIVE: {
            ObjNative* native = AS_NATIVE(value);
            printf("<built-in function %s>", native->name ? native->name->chars : "native");
            break;
        }
        case OBJ_FILE: {
            ObjFile* file = AS_FILE(value);
            printf("<file '%s', mode '%s'>", file->path ? file->path : "", file->mode ? file->mode : "");
            break;
        }
    }
}

char* objectToStringAlloc(Value value) {
    switch (OBJ_TYPE(value)) {
        case OBJ_STRING: {
            ObjString* s = AS_STRING(value);
            char* str = (char*)malloc(s->length + 1);
            memcpy(str, s->chars, s->length);
            str[s->length] = '\0';
            return str;
        }
        case OBJ_LIST: {
            ObjList* list = AS_LIST(value);
            size_t cap = 64;
            char* buffer = (char*)malloc(cap);
            buffer[0] = '[';
            buffer[1] = '\0';
            size_t len = 1;

            for (int i = 0; i < list->items.count; i++) {
                char* elemStr = valueToStringAlloc(list->items.values[i]);
                bool isStr = IS_STRING(list->items.values[i]);
                size_t needed = len + strlen(elemStr) + (isStr ? 2 : 0) + (i < list->items.count - 1 ? 2 : 1) + 1;
                if (needed > cap) {
                    cap = needed * 2;
                    buffer = (char*)realloc(buffer, cap);
                }
                if (isStr) {
                    len += sprintf(buffer + len, "'%s'", elemStr);
                } else {
                    len += sprintf(buffer + len, "%s", elemStr);
                }
                if (i < list->items.count - 1) {
                    len += sprintf(buffer + len, ", ");
                }
                free(elemStr);
            }
            sprintf(buffer + len, "]");
            return buffer;
        }
        case OBJ_DICT: {
            ObjDict* dict = AS_DICT(value);
            size_t cap = 64;
            char* buffer = (char*)malloc(cap);
            buffer[0] = '{';
            buffer[1] = '\0';
            size_t len = 1;
            int printed = 0;

            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    char* kStr = valueToStringAlloc(dict->entries[i].key);
                    char* vStr = valueToStringAlloc(dict->entries[i].value);
                    bool kIsStr = IS_STRING(dict->entries[i].key);
                    bool vIsStr = IS_STRING(dict->entries[i].value);

                    size_t needed = len + strlen(kStr) + strlen(vStr) + 16;
                    if (needed > cap) {
                        cap = needed * 2;
                        buffer = (char*)realloc(buffer, cap);
                    }
                    if (printed > 0) len += sprintf(buffer + len, ", ");
                    if (kIsStr) len += sprintf(buffer + len, "'%s': ", kStr);
                    else len += sprintf(buffer + len, "%s: ", kStr);

                    if (vIsStr) len += sprintf(buffer + len, "'%s'", vStr);
                    else len += sprintf(buffer + len, "%s", vStr);

                    printed++;
                    free(kStr);
                    free(vStr);
                }
            }
            sprintf(buffer + len, "}");
            return buffer;
        }
        case OBJ_FUNCTION:
        case OBJ_CLOSURE: {
            ObjFunction* func = OBJ_TYPE(value) == OBJ_FUNCTION ? AS_FUNCTION(value) : AS_CLOSURE(value)->function;
            const char* name = func->name ? func->name->chars : "script";
            char* buffer = (char*)malloc(strlen(name) + 32);
            sprintf(buffer, "<function %s>", name);
            return buffer;
        }
        case OBJ_NATIVE: {
            ObjNative* nat = AS_NATIVE(value);
            const char* name = nat->name ? nat->name->chars : "native";
            char* buffer = (char*)malloc(strlen(name) + 32);
            sprintf(buffer, "<built-in function %s>", name);
            return buffer;
        }
        case OBJ_FILE: {
            ObjFile* f = AS_FILE(value);
            char* buffer = (char*)malloc(strlen(f->path ? f->path : "") + 32);
            sprintf(buffer, "<file '%s'>", f->path ? f->path : "");
            return buffer;
        }
        default: {
            char* buffer = (char*)malloc(16);
            strcpy(buffer, "<object>");
            return buffer;
        }
    }
}

#include "rudy/object.h"
#include "rudy/gpu.h"
#include "rudy/memory.h"
#include "rudy/table.h"
#include "rudy/value.h"
#include "rudy/vm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Obj* allocateObject(size_t size, ObjType type) {
    Obj* object = (Obj*)reallocate(NULL, 0, size);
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

uint32_t hashValue(Value value) {
    if (value.type == VAL_OBJ && value.as.obj != NULL && value.as.obj->type == OBJ_STRING) {
        return ((ObjString*)value.as.obj)->hash;
    }
    if (value.type == VAL_INT) {
        uint64_t v = (uint64_t)value.as.integer;
        return (uint32_t)(v ^ (v >> 32));
    }
    switch (value.type) {
        case VAL_NONE: return 0;
        case VAL_BOOL: return value.as.boolean ? 1 : 0;
        case VAL_FLOAT: {
            union { double d; uint64_t u; } u;
            u.d = value.as.number;
            return (uint32_t)(u.u ^ (u.u >> 32));
        }
        case VAL_OBJ: {
            uintptr_t ptr = (uintptr_t)value.as.obj;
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
    string->cachedGlobalEntry = NULL;
    string->cachedGlobalVersion = 0;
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
    string->ssoBuffer[0] = '\0';
    return string;
}

static ObjString* allocateDynamicStringSSO(const char* chars, int length, uint32_t hash) {
    ObjString* string = ALLOCATE_OBJ(ObjString, OBJ_STRING);
    string->length = length;
    string->hash = hash;
    string->cachedGlobalEntry = NULL;
    string->cachedGlobalVersion = 0;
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
    uint32_t hash = hashString(chars, length);
    if (length <= RUDY_SSO_MAX) {
        return allocateDynamicStringSSO(chars, length, hash);
    }
    char* heapChars = ALLOCATE(char, length + 1);
    memcpy(heapChars, chars, length);
    heapChars[length] = '\0';
    return allocateDynamicString(heapChars, length, hash);
}

ObjString* takeDynamicString(char* chars, int length) {
    uint32_t hash = hashString(chars, length);
    if (length <= RUDY_SSO_MAX) {
        ObjString* res = allocateDynamicStringSSO(chars, length, hash);
        FREE_ARRAY(char, chars, length + 1);
        return res;
    }
    return allocateDynamicString(chars, length, hash);
}

ObjList* newList(void) {
    ObjList* list = ALLOCATE_OBJ(ObjList, OBJ_LIST);
    initValueArray(&list->items);
    return list;
}

void listAppend(ObjList* list, Value value) {
    if (list->items.count < list->items.capacity) {
        list->items.values[list->items.count++] = value;
    } else {
        writeValueArray(&list->items, value);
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

    writeValueArray(&list->items, NONE_VAL);
    for (int i = list->items.count - 1; i > index; i--) {
        list->items.values[i] = list->items.values[i - 1];
    }
    list->items.values[index] = value;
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
    dict->capacity = 0;
    dict->entries = NULL;
    return dict;
}

static inline DictEntry* findDictEntry(DictEntry* entries, int capacity, Value key, uint32_t hash) {
    if (capacity == 0) return NULL;
    uint32_t mask = (uint32_t)(capacity - 1);
    uint32_t index = hash & mask;
    DictEntry* tombstone = NULL;
    bool isStr = (key.type == VAL_OBJ && key.as.obj != NULL && key.as.obj->type == OBJ_STRING);
    ObjString* keyStr = isStr ? (ObjString*)key.as.obj : NULL;
    bool isInt = (key.type == VAL_INT);
    int64_t keyInt = isInt ? key.as.integer : 0;

    for (;;) {
        DictEntry* entry = &entries[index];
        if (!entry->isOccupied) {
            if (!entry->isTombstone) {
                return tombstone != NULL ? tombstone : entry;
            } else if (tombstone == NULL) {
                tombstone = entry;
            }
        } else if (entry->hash == hash) {
            if (isStr) {
                if (entry->key.type == VAL_OBJ && entry->key.as.obj != NULL && entry->key.as.obj->type == OBJ_STRING) {
                    ObjString* s1 = (ObjString*)entry->key.as.obj;
                    if (s1 == keyStr) return entry;
                    if (s1->length == keyStr->length && (s1->length == 0 || (s1->chars[0] == keyStr->chars[0] && memcmp(s1->chars, keyStr->chars, (size_t)s1->length) == 0))) {
                        return entry;
                    }
                }
            } else if (isInt) {
                if (entry->key.type == VAL_INT && entry->key.as.integer == keyInt) return entry;
            } else if (valuesEqual(entry->key, key)) {
                return entry;
            }
        }

        index = (index + 1) & mask;
    }
}

static inline DictEntry* findDictEntryForResize(DictEntry* entries, int capacity, uint32_t hash) {
    uint32_t mask = (uint32_t)(capacity - 1);
    uint32_t index = hash & mask;
    for (;;) {
        DictEntry* entry = &entries[index];
        if (!entry->isOccupied) return entry;
        index = (index + 1) & mask;
    }
}

static void adjustDictCapacity(ObjDict* dict, int capacity) {
    DictEntry* entries = ALLOCATE(DictEntry, capacity);
    memset(entries, 0, sizeof(DictEntry) * (size_t)capacity);

    dict->count = 0;
    for (int i = 0; i < dict->capacity; i++) {
        DictEntry* entry = &dict->entries[i];
        if (!entry->isOccupied) continue;

        DictEntry* dest = findDictEntryForResize(entries, capacity, entry->hash);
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
    if (dict->count + 1 > (dict->capacity * 3) / 4) {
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
    /* C-1: barrier — dict is a container, key+value may be young. */
    if (IS_OBJ(key)) gcWriteBarrier((Obj*)dict, key);
    if (IS_OBJ(value)) gcWriteBarrier((Obj*)dict, value);
    return isNewKey;
}

bool dictGet(ObjDict* dict, Value key, Value* outValue) {
    if (dict->count == 0 || dict->capacity == 0) return false;

    uint32_t hash = hashValue(key);
    DictEntry* entry = findDictEntry(dict->entries, dict->capacity, key, hash);
    if (entry == NULL || !entry->isOccupied) return false;

    *outValue = entry->value;
    return true;
}

bool dictGetByCString(ObjDict* dict, const char* strKey, Value* outValue) {
    if (dict == NULL || dict->count == 0 || dict->capacity == 0 || strKey == NULL) return false;
    int len = (int)strlen(strKey);
    uint32_t hash = hashString(strKey, len);
    uint32_t index = hash & (dict->capacity - 1);
    for (;;) {
        DictEntry* entry = &dict->entries[index];
        if (!entry->isOccupied) {
            if (!entry->isTombstone) return false;
        } else if (entry->hash == hash && IS_STRING(entry->key)) {
            ObjString* s = AS_STRING(entry->key);
            if (s->length == len && memcmp(s->chars, strKey, (size_t)len) == 0) {
                if (outValue) *outValue = entry->value;
                return true;
            }
        }
        index = (index + 1) & (dict->capacity - 1);
    }
}

bool dictSetByCString(ObjDict* dict, const char* strKey, Value value) {
    if (dict == NULL || strKey == NULL) return false;
    if (dict->capacity > 0) {
        int len = (int)strlen(strKey);
        uint32_t hash = hashString(strKey, len);
        uint32_t index = hash & (dict->capacity - 1);
        for (;;) {
            DictEntry* entry = &dict->entries[index];
            if (!entry->isOccupied) {
                if (!entry->isTombstone) break;
            } else if (entry->hash == hash && IS_STRING(entry->key)) {
                ObjString* s = AS_STRING(entry->key);
                if (s->length == len && memcmp(s->chars, strKey, (size_t)len) == 0) {
                    entry->value = value;
                    gcWriteBarrier((Obj*)dict, value);
                    return true;
                }
            }
            index = (index + 1) & (dict->capacity - 1);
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
    if (dict->count == 0) return false;

    uint32_t hash = hashValue(key);
    DictEntry* entry = findDictEntry(dict->entries, dict->capacity, key, hash);
    if (!entry->isOccupied) return false;

    entry->key = NONE_VAL;
    entry->value = NONE_VAL;
    entry->isOccupied = false;
    entry->isTombstone = true;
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
    function->hasVarargs = false;
    function->hasKwargs = false;
    function->paramNameCount = 0;
    function->posOnlyCount = 0;
    for (int i = 0; i < MAX_FUNCTION_PARAMS; i++) {
        function->paramNames[i] = NULL;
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
    file->encoding = _strdup("utf-8");
    return file;
}

ObjClass* newClass(ObjString* name) {
    ObjClass* klass = ALLOCATE_OBJ(ObjClass, OBJ_CLASS);
    klass->name = name;
    klass->superclass = NULL;
    klass->initializer = NULL;
    initTable(&klass->methods);
    return klass;
}

ObjInstance* newInstance(ObjClass* klass) {
    ObjInstance* instance = ALLOCATE_OBJ(ObjInstance, OBJ_INSTANCE);
    instance->klass = klass;
    initTable(&instance->fields);
    instance->fieldCount = 0;
    for (int i = 0; i < 4; i++) {
        instance->fieldKeys[i] = NULL;
        instance->fieldVals[i] = NONE_VAL;
    }
    return instance;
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
    def->name = name;
    def->fieldCount = fieldCount;
    def->fieldNames = ALLOCATE(ObjString*, fieldCount);
    for (int i = 0; i < fieldCount; i++) {
        def->fieldNames[i] = fieldNames[i];
    }
    return def;
}

ObjRecord* newRecord(ObjRecordDef* def) {
    ObjRecord* rec = ALLOCATE_OBJ(ObjRecord, OBJ_RECORD);
    rec->def = def;
    rec->fieldCount = def->fieldCount;
    rec->fields = ALLOCATE(Value, def->fieldCount);
    for (int i = 0; i < def->fieldCount; i++) {
        rec->fields[i] = NONE_VAL;
    }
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
    rb->capacity = capacity > 0 ? capacity : 16;
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;
    rb->buffer = ALLOCATE(Value, rb->capacity);
    for (int i = 0; i < rb->capacity; i++) rb->buffer[i] = NONE_VAL;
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
    fe->isRunning = true;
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

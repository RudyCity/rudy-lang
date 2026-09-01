#include "rudy/object.h"
#include "rudy/gpu.h"
#include "rudy/memory.h"
#include "rudy/table.h"
#include "rudy/value.h"
#include "rudy/vm.h"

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
    for (int i = 0; i < length; i++) {
        hash ^= (uint8_t)key[i];
        hash *= 16777619;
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

ObjString* copyDynamicString(const char* chars, int length) {
    uint32_t hash = hashString(chars, length);
    char* heapChars = ALLOCATE(char, length + 1);
    memcpy(heapChars, chars, length);
    heapChars[length] = '\0';
    return allocateDynamicString(heapChars, length, hash);
}

ObjString* takeDynamicString(char* chars, int length) {
    uint32_t hash = hashString(chars, length);
    return allocateDynamicString(chars, length, hash);
}

ObjList* newList(void) {
    ObjList* list = ALLOCATE_OBJ(ObjList, OBJ_LIST);
    initValueArray(&list->items);
    return list;
}

void listAppend(ObjList* list, Value value) {
    writeValueArray(&list->items, value);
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

    for (;;) {
        DictEntry* entry = &entries[index];
        if (!entry->isOccupied) {
            if (!entry->isTombstone) {
                return tombstone != NULL ? tombstone : entry;
            } else {
                if (tombstone == NULL) tombstone = entry;
            }
        } else if (entry->hash == hash) {
            if (entry->key.type == key.type) {
                if (IS_INT(key)) {
                    if (entry->key.as.integer == key.as.integer) return entry;
                } else if (IS_OBJ(key)) {
                    if (entry->key.as.obj == key.as.obj) return entry;
                    if (entry->key.as.obj->type == OBJ_STRING && key.as.obj->type == OBJ_STRING) {
                        ObjString* s1 = (ObjString*)entry->key.as.obj;
                        ObjString* s2 = (ObjString*)key.as.obj;
                        if (s1->length == s2->length && (s1->length == 0 || (s1->chars[0] == s2->chars[0] && memcmp(s1->chars, s2->chars, (size_t)s1->length) == 0))) return entry;
                    } else if (valuesEqual(entry->key, key)) {
                        return entry;
                    }
                } else if (valuesEqual(entry->key, key)) {
                    return entry;
                }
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
    return dictSet(dict, OBJ_VAL(copyString(strKey, (int)strlen(strKey))), value);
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
    function->upvalueCount = 0;
    function->name = NULL;
    function->isGenerator = false;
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
    instance->lastFieldName = NULL;
    instance->lastFieldValue = NONE_VAL;
    return instance;
}

ObjBoundMethod* newBoundMethod(Value receiver, ObjClosure* method) {
    ObjBoundMethod* bound = ALLOCATE_OBJ(ObjBoundMethod, OBJ_BOUND_METHOD);
    bound->receiver = receiver;
    bound->method = method;
    return bound;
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
    def->fieldNames = fieldNames;
    return def;
}

ObjRecord* newRecord(ObjRecordDef* def) {
    ObjRecord* rec = ALLOCATE_OBJ(ObjRecord, OBJ_RECORD);
    rec->def = def;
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

// Tensor Implementation
ObjTensor* newTensor(int ndim, const int64_t* shape) {
    ObjTensor* tensor = ALLOCATE_OBJ(ObjTensor, OBJ_TENSOR);
    tensor->ndim = ndim;
    tensor->shape = NULL;
    tensor->strides = NULL;
    tensor->data = NULL;
    tensor->totalElements = 0;
    tensor->onGpu = false;
    tensor->gpuPointer = NULL;
    tensor->requiresGrad = false;
    tensor->grad = NULL;
    tensor->op = AUTOGRAD_NONE;
    tensor->prev1 = NULL;
    tensor->prev2 = NULL;
    tensor->prev3 = NULL;
    tensor->scalarParam = 0.0;
    tensor->intParam1 = 0;
    tensor->intParam2 = 0;
    tensor->intParam3 = 0;

    push(OBJ_VAL(tensor));

    tensor->shape = ALLOCATE(int64_t, ndim);
    tensor->strides = ALLOCATE(int64_t, ndim);

    int64_t total = 1;
    for (int i = 0; i < ndim; i++) {
        tensor->shape[i] = shape[i];
        total *= shape[i];
    }
    tensor->totalElements = total;

    // Row-major strides
    int64_t stride = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        tensor->strides[i] = stride;
        stride *= shape[i];
    }

    tensor->data = ALLOCATE(double, total > 0 ? total : 1);
    for (int64_t i = 0; i < total; i++) tensor->data[i] = 0.0;

    pop();
    return tensor;
}

ObjTensor* tensorZeros(int ndim, const int64_t* shape) {
    return newTensor(ndim, shape);
}

ObjTensor* tensorOnes(int ndim, const int64_t* shape) {
    ObjTensor* t = newTensor(ndim, shape);
    for (int64_t i = 0; i < t->totalElements; i++) t->data[i] = 1.0;
    return t;
}

ObjTensor* tensorRandn(int ndim, const int64_t* shape) {
    ObjTensor* t = newTensor(ndim, shape);
    for (int64_t i = 0; i < t->totalElements; i++) {
        // Standard normal approximation using Box-Muller
        double u1 = ((double)rand() + 1.0) / ((double)RAND_MAX + 1.0);
        double u2 = ((double)rand() + 1.0) / ((double)RAND_MAX + 1.0);
        t->data[i] = sqrt(-2.0 * log(u1)) * cos(2.0 * 3.14159265358979323846 * u2);
    }
    return t;
}

ObjTensor* tensorFromList(ObjList* list) {
    if (list->items.count == 0) {
        int64_t shape[] = {0};
        return newTensor(1, shape);
    }

    // Check if 2D list
    if (IS_LIST(list->items.values[0])) {
        int rows = list->items.count;
        ObjList* firstRow = AS_LIST(list->items.values[0]);
        int cols = firstRow->items.count;

        int64_t shape[] = {rows, cols};
        ObjTensor* t = newTensor(2, shape);

        for (int r = 0; r < rows; r++) {
            if (!IS_LIST(list->items.values[r])) continue;
            ObjList* row = AS_LIST(list->items.values[r]);
            for (int c = 0; c < cols && c < row->items.count; c++) {
                t->data[r * cols + c] = AS_NUMBER(row->items.values[c]);
            }
        }
        return t;
    } else {
        int64_t shape[] = {list->items.count};
        ObjTensor* t = newTensor(1, shape);
        for (int i = 0; i < list->items.count; i++) {
            t->data[i] = AS_NUMBER(list->items.values[i]);
        }
        return t;
    }
}

// Matrix multiplication (Accelerated Tile GEMM via GPU Compute Engine)
ObjTensor* tensorMatmul(ObjTensor* a, ObjTensor* b) {
    if (a->ndim != 2 || b->ndim != 2) {
        runtimeError("Matrix multiplication requires 2D tensors (got %dD and %dD).", a->ndim, b->ndim);
        return NULL;
    }

    int64_t M = a->shape[0];
    int64_t K = a->shape[1];
    int64_t K2 = b->shape[0];
    int64_t N = b->shape[1];

    if (K != K2) {
        runtimeError("Tensor shape mismatch for matmul: (%lld, %lld) @ (%lld, %lld).",
                     (long long)M, (long long)K, (long long)K2, (long long)N);
        return NULL;
    }

    int64_t outShape[] = {M, N};
    ObjTensor* out = newTensor(2, outShape);
    push(OBJ_VAL(out));

    // Offload to GPU parallel compute kernel
    gpuMatMul(a->data, b->data, out->data, M, K, N);

    // If inputs were on GPU, keep result on GPU
    if (a->onGpu || b->onGpu) {
        tensorToGpu(out);
    }

    pop();
    return out;
}

ObjTensor* tensorAdd(ObjTensor* a, ObjTensor* b) {
    if (a->totalElements != b->totalElements) {
        runtimeError("Tensor sizes must match for addition.");
        return NULL;
    }
    ObjTensor* out = newTensor(a->ndim, a->shape);
    gpuVectorOp(GPU_OP_ADD, a->data, b->data, out->data, a->totalElements);
    if (a->onGpu || b->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorSubtract(ObjTensor* a, ObjTensor* b) {
    if (a->totalElements != b->totalElements) {
        runtimeError("Tensor sizes must match for subtraction.");
        return NULL;
    }
    ObjTensor* out = newTensor(a->ndim, a->shape);
    gpuVectorOp(GPU_OP_SUB, a->data, b->data, out->data, a->totalElements);
    if (a->onGpu || b->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorMultiply(ObjTensor* a, ObjTensor* b) {
    if (a->totalElements != b->totalElements) {
        runtimeError("Tensor sizes must match for element-wise multiplication.");
        return NULL;
    }
    ObjTensor* out = newTensor(a->ndim, a->shape);
    gpuVectorOp(GPU_OP_MUL, a->data, b->data, out->data, a->totalElements);
    if (a->onGpu || b->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorDivide(ObjTensor* a, ObjTensor* b) {
    if (a->totalElements != b->totalElements) {
        runtimeError("Tensor sizes must match for element-wise division.");
        return NULL;
    }
    ObjTensor* out = newTensor(a->ndim, a->shape);
    for (int64_t i = 0; i < a->totalElements; i++) {
        if (b->data[i] == 0.0) {
            runtimeError("Tensor division by zero.");
            return NULL;
        }
    }
    gpuVectorOp(GPU_OP_DIV, a->data, b->data, out->data, a->totalElements);
    if (a->onGpu || b->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorTranspose(ObjTensor* a) {
    if (a->ndim != 2) {
        runtimeError("Transpose is currently supported for 2D tensors.");
        return NULL;
    }
    int64_t rows = a->shape[0];
    int64_t cols = a->shape[1];
    int64_t newShape[] = {cols, rows};
    ObjTensor* out = newTensor(2, newShape);
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t c = 0; c < cols; c++) {
            out->data[c * rows + r] = a->data[r * cols + c];
        }
    }
    if (a->requiresGrad) {
        out->requiresGrad = true;
        out->op = AUTOGRAD_TRANSPOSE;
        out->prev1 = a;
    }
    if (a->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorToGpu(ObjTensor* t) {
    if (t == NULL) return NULL;
    if (t->onGpu) return t; // Already on GPU

    size_t bytes = (size_t)(t->totalElements * sizeof(double));
    if (bytes == 0) bytes = sizeof(double);

    t->gpuPointer = gpuAlloc(bytes);
    if (t->gpuPointer != NULL) {
        gpuCopyToDevice(t->gpuPointer, t->data, bytes);
        t->onGpu = true;
    }
    return t;
}

ObjTensor* tensorToCpu(ObjTensor* t) {
    if (t == NULL) return NULL;
    if (!t->onGpu) return t; // Already on CPU

    size_t bytes = (size_t)(t->totalElements * sizeof(double));
    if (t->gpuPointer != NULL && bytes > 0) {
        gpuCopyFromDevice(t->data, t->gpuPointer, bytes);
        gpuFree(t->gpuPointer);
        t->gpuPointer = NULL;
    }
    t->onGpu = false;
    return t;
}

ObjTensor* tensorRelu(ObjTensor* t) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    gpuUnaryOp(GPU_OP_RELU, t->data, out->data, t->totalElements);
    if (t->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorSigmoid(ObjTensor* t) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    gpuUnaryOp(GPU_OP_SIGMOID, t->data, out->data, t->totalElements);
    if (t->onGpu) tensorToGpu(out);
    return out;
}

double tensorSum(ObjTensor* a) {
    if (a == NULL || a->totalElements == 0) return 0.0;
    return gpuReduction(GPU_RED_SUM, a->data, a->totalElements);
}

double tensorMean(ObjTensor* a) {
    if (a->totalElements == 0) return 0.0;
    return tensorSum(a) / (double)a->totalElements;
}

double tensorMax(ObjTensor* a) {
    if (a->totalElements == 0) return 0.0;
    double m = a->data[0];
    for (int64_t i = 1; i < a->totalElements; i++) {
        if (a->data[i] > m) m = a->data[i];
    }
    return m;
}

double tensorMin(ObjTensor* a) {
    if (a->totalElements == 0) return 0.0;
    double m = a->data[0];
    for (int64_t i = 1; i < a->totalElements; i++) {
        if (a->data[i] < m) m = a->data[i];
    }
    return m;
}

ObjTensor* tensorRand(int ndim, const int64_t* shape) {
    ObjTensor* t = newTensor(ndim, shape);
    for (int64_t i = 0; i < t->totalElements; i++) {
        t->data[i] = (double)rand() / ((double)RAND_MAX + 1.0);
    }
    return t;
}

ObjTensor* tensorArange(double start, double end, double step) {
    if (step == 0.0) step = 1.0;
    int64_t count = 0;
    if (step > 0 && end > start) {
        count = (int64_t)ceil((end - start) / step);
    } else if (step < 0 && start > end) {
        count = (int64_t)ceil((start - end) / (-step));
    }
    if (count <= 0) count = 0;
    int64_t shape[] = {count};
    ObjTensor* t = newTensor(1, shape);
    double cur = start;
    for (int64_t i = 0; i < count; i++) {
        t->data[i] = cur;
        cur += step;
    }
    return t;
}

ObjTensor* tensorLinspace(double start, double end, int64_t steps) {
    if (steps <= 0) steps = 1;
    int64_t shape[] = {steps};
    ObjTensor* t = newTensor(1, shape);
    if (steps == 1) {
        t->data[0] = start;
        return t;
    }
    double step = (end - start) / (double)(steps - 1);
    for (int64_t i = 0; i < steps; i++) {
        t->data[i] = start + (double)i * step;
    }
    return t;
}

ObjTensor* tensorEye(int64_t n) {
    if (n <= 0) n = 1;
    int64_t shape[] = {n, n};
    ObjTensor* t = newTensor(2, shape);
    for (int64_t i = 0; i < n; i++) {
        t->data[i * n + i] = 1.0;
    }
    return t;
}

ObjTensor* tensorFull(int ndim, const int64_t* shape, double fillVal) {
    ObjTensor* t = newTensor(ndim, shape);
    for (int64_t i = 0; i < t->totalElements; i++) {
        t->data[i] = fillVal;
    }
    return t;
}

ObjTensor* tensorClone(ObjTensor* t) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    memcpy(out->data, t->data, sizeof(double) * (size_t)t->totalElements);
    out->requiresGrad = t->requiresGrad;
    if (t->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorDetach(ObjTensor* t) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    memcpy(out->data, t->data, sizeof(double) * (size_t)t->totalElements);
    out->requiresGrad = false;
    out->op = AUTOGRAD_NONE;
    out->prev1 = NULL;
    out->prev2 = NULL;
    if (t->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorClamp(ObjTensor* t, double minVal, double maxVal) {
    if (t == NULL) return NULL;
    ObjTensor* out = newTensor(t->ndim, t->shape);
    for (int64_t i = 0; i < t->totalElements; i++) {
        double v = t->data[i];
        if (v < minVal) v = minVal;
        if (v > maxVal) v = maxVal;
        out->data[i] = v;
    }
    if (t->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorReshape(ObjTensor* t, int ndim, const int64_t* shape) {
    if (t == NULL) return NULL;
    int64_t total = 1;
    int inferIdx = -1;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] == -1) {
            inferIdx = i;
        } else {
            total *= shape[i];
        }
    }
    int64_t* newShape = (int64_t*)malloc(sizeof(int64_t) * (size_t)(ndim > 0 ? ndim : 1));
    if (newShape == NULL) return NULL;
    for (int i = 0; i < ndim; i++) newShape[i] = shape[i];
    if (inferIdx >= 0) {
        if (total > 0 && t->totalElements % total == 0) {
            newShape[inferIdx] = t->totalElements / total;
        } else {
            newShape[inferIdx] = 1;
        }
    }
    ObjTensor* out = newTensor(ndim, newShape);
    int64_t count = t->totalElements < out->totalElements ? t->totalElements : out->totalElements;
    memcpy(out->data, t->data, sizeof(double) * (size_t)count);
    out->requiresGrad = t->requiresGrad;
    free(newShape);
    if (t->onGpu) tensorToGpu(out);
    return out;
}

ObjTensor* tensorFlatten(ObjTensor* t, int startDim) {
    if (t == NULL) return NULL;
    if (startDim <= 0 || t->ndim <= 1) {
        int64_t shape[] = {t->totalElements};
        return tensorReshape(t, 1, shape);
    }
    int newNdim = startDim + 1;
    int64_t* newShape = (int64_t*)malloc(sizeof(int64_t) * (size_t)newNdim);
    if (newShape == NULL) return NULL;
    int64_t flatTotal = 1;
    for (int i = 0; i < startDim; i++) newShape[i] = t->shape[i];
    for (int i = startDim; i < t->ndim; i++) flatTotal *= t->shape[i];
    newShape[startDim] = flatTotal;
    ObjTensor* out = tensorReshape(t, newNdim, newShape);
    free(newShape);
    return out;
}

ObjTensor* tensorSqueeze(ObjTensor* t, int dim) {
    if (t == NULL) return NULL;
    int newNdim = 0;
    int64_t newShape[8];
    for (int i = 0; i < t->ndim && newNdim < 8; i++) {
        if (dim == -1 || dim == i) {
            if (t->shape[i] == 1) continue;
        }
        newShape[newNdim++] = t->shape[i];
    }
    if (newNdim == 0) {
        newShape[0] = 1;
        newNdim = 1;
    }
    return tensorReshape(t, newNdim, newShape);
}

ObjTensor* tensorUnsqueeze(ObjTensor* t, int dim) {
    if (t == NULL) return NULL;
    if (dim < 0) dim = t->ndim + 1 + dim;
    if (dim < 0) dim = 0;
    if (dim > t->ndim) dim = t->ndim;
    int newNdim = t->ndim + 1;
    int64_t newShape[8];
    int cur = 0;
    for (int i = 0; i < newNdim && i < 8; i++) {
        if (i == dim) {
            newShape[i] = 1;
        } else {
            newShape[i] = t->shape[cur++];
        }
    }
    return tensorReshape(t, newNdim, newShape);
}

double tensorNorm(ObjTensor* a, double p) {
    if (a == NULL || a->totalElements == 0) return 0.0;
    if (p == 1.0) {
        double sum = 0.0;
        for (int64_t i = 0; i < a->totalElements; i++) sum += fabs(a->data[i]);
        return sum;
    }
    double sumSq = 0.0;
    for (int64_t i = 0; i < a->totalElements; i++) sumSq += a->data[i] * a->data[i];
    return sqrt(sumSq);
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
        case OBJ_CLASS: {
            ObjClass* klass = AS_CLASS(value);
            printf("<class '%s'>", klass->name->chars);
            break;
        }
        case OBJ_INSTANCE: {
            ObjInstance* inst = AS_INSTANCE(value);
            printf("<%s object at %p>", inst->klass->name->chars, (void*)inst);
            break;
        }
        case OBJ_BOUND_METHOD: {
            ObjBoundMethod* bm = AS_BOUND_METHOD(value);
            printf("<bound method %s of ", bm->method->function->name->chars);
            printValue(bm->receiver);
            printf(">");
            break;
        }
        case OBJ_MODULE: {
            ObjModule* mod = AS_MODULE(value);
            printf("<module '%s'>", mod->name->chars);
            break;
        }
        case OBJ_TENSOR: {
            ObjTensor* t = AS_TENSOR(value);
            if (t->ndim == 1) {
                printf("tensor([");
                for (int64_t i = 0; i < t->shape[0]; i++) {
                    printf("%.4g", t->data[i]);
                    if (i < t->shape[0] - 1) printf(", ");
                }
                printf("])");
            } else if (t->ndim == 2) {
                printf("tensor([\n");
                for (int64_t r = 0; r < t->shape[0]; r++) {
                    printf("  [");
                    for (int64_t c = 0; c < t->shape[1]; c++) {
                        printf("%.4g", t->data[r * t->shape[1] + c]);
                        if (c < t->shape[1] - 1) printf(", ");
                    }
                    printf("]");
                    if (r < t->shape[0] - 1) printf(",\n");
                }
                printf("\n])");
            } else {
                printf("<tensor %lld elements, shape (", (long long)t->totalElements);
                for (int i = 0; i < t->ndim; i++) {
                    printf("%lld", (long long)t->shape[i]);
                    if (i < t->ndim - 1) printf(", ");
                }
                printf(")>");
            }
            break;
        }
        case OBJ_GENERATOR: {
            ObjGenerator* gen = AS_GENERATOR(value);
            printf("<generator object %s at %p>", gen->closure->function->name ? gen->closure->function->name->chars : "gen", (void*)gen);
            break;
        }
        case OBJ_FFI_LIB: {
            ObjFfiLib* lib = AS_FFI_LIB(value);
            printf("<ffi_lib '%s'>", lib->path);
            break;
        }
        case OBJ_FFI_FUNC: {
            ObjFfiFunc* func = AS_FFI_FUNC(value);
            printf("<ffi_func %s -> %s>", func->name, func->returnType);
            break;
        }
        case OBJ_SQLITE_DB: {
            ObjSqliteDb* db = AS_SQLITE_DB(value);
            printf("<sqlite3_db '%s'>", db->path ? db->path : "");
            break;
        }
        case OBJ_THREAD: {
            ObjThread* t = AS_THREAD(value);
            printf("<Thread %s at %p>", t->isAlive ? "running" : "idle", (void*)t);
            break;
        }
        case OBJ_LOCK: {
            ObjLock* l = AS_LOCK(value);
            printf("<Lock %s at %p>", l->isLocked ? "locked" : "unlocked", (void*)l);
            break;
        }
        case OBJ_ACTOR: {
            ObjActor* a = AS_ACTOR(value);
            printf("<Actor #%d, %s>", a->actorId, a->isRunning ? "running" : "idle");
            break;
        }
        case OBJ_TASK: {
            ObjTask* task = AS_TASK(value);
            printf("<Task %s>", task->isDone ? "finished" : "pending");
            break;
        }
        case OBJ_RECORD_DEF: {
            ObjRecordDef* def = AS_RECORD_DEF(value);
            printf("<record %s>", def->name->chars);
            break;
        }
        case OBJ_RECORD: {
            ObjRecord* rec = AS_RECORD(value);
            printf("%s(", rec->def->name->chars);
            for (int i = 0; i < rec->def->fieldCount; i++) {
                printf("%s=", rec->def->fieldNames[i]->chars);
                printValue(rec->fields[i]);
                if (i < rec->def->fieldCount - 1) printf(", ");
            }
            printf(")");
            break;
        }
        case OBJ_CHANNEL: {
            ObjChannel* chan = AS_CHANNEL(value);
            printf("<Channel capacity=%d items=%d>", chan->capacity, chan->items.count);
            break;
        }
        case OBJ_ACTOR_POOL: {
            ObjActorPool* pool = AS_ACTOR_POOL(value);
            printf("<ActorPool size=%d>", pool->size);
            break;
        }
        case OBJ_ENUM: {
            ObjEnum* e = AS_ENUM(value);
            printf("<enum %s>", e->name->chars);
            break;
        }
        case OBJ_SUPERVISOR: {
            ObjSupervisor* sup = AS_SUPERVISOR(value);
            printf("<Supervisor strategy='%s' count=%d>", sup->strategy->chars, sup->supervisedActors.count);
            break;
        }
        case OBJ_RING_BUFFER: {
            ObjRingBuffer* rb = AS_RING_BUFFER(value);
            printf("<RingBuffer capacity=%d count=%d>", rb->capacity, rb->count);
            break;
        }
        case OBJ_DATAFRAME: {
            ObjDataFrame* df = AS_DATAFRAME(value);
            printf("<DataFrame rows=%d cols=%d>", df->numRows, df->numCols);
            break;
        }
        case OBJ_FLUTTER_ENGINE: {
            ObjFlutterEngine* fe = AS_FLUTTER_ENGINE(value);
            printf("<FlutterEngine dir='%s' running=%s>", fe->projectDir->chars, fe->isRunning ? "True" : "False");
            break;
        }
        case OBJ_WEBSOCKET_SERVER: {
            ObjWebSocketServer* ws = AS_WEBSOCKET_SERVER(value);
            printf("<WebSocketServer host='%s' port=%d running=%s>", ws->host->chars, ws->port, ws->isRunning ? "True" : "False");
            break;
        }
        case OBJ_GUI_WINDOW: {
            ObjGuiWindow* win = AS_GUI_WINDOW(value);
            printf("<GuiWindow title='%s' size=%dx%d open=%s>", win->title->chars, win->width, win->height, win->isOpen ? "True" : "False");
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
        case OBJ_CLASS: {
            ObjClass* k = AS_CLASS(value);
            char* buffer = (char*)malloc(k->name->length + 32);
            sprintf(buffer, "<class '%s'>", k->name->chars);
            return buffer;
        }
        case OBJ_INSTANCE: {
            ObjInstance* inst = AS_INSTANCE(value);
            char* buffer = (char*)malloc(inst->klass->name->length + 64);
            sprintf(buffer, "<%s object at %p>", inst->klass->name->chars, (void*)inst);
            return buffer;
        }
        case OBJ_MODULE: {
            ObjModule* m = AS_MODULE(value);
            char* buffer = (char*)malloc(m->name->length + 32);
            sprintf(buffer, "<module '%s'>", m->name->chars);
            return buffer;
        }
        case OBJ_TENSOR: {
            ObjTensor* t = AS_TENSOR(value);
            char* buffer = (char*)malloc(128);
            sprintf(buffer, "<tensor %lld elements>", (long long)t->totalElements);
            return buffer;
        }
        case OBJ_GENERATOR: {
            ObjGenerator* gen = AS_GENERATOR(value);
            char* buffer = (char*)malloc(128);
            sprintf(buffer, "<generator object at %p>", (void*)gen);
            return buffer;
        }
        case OBJ_FFI_LIB: {
            ObjFfiLib* lib = AS_FFI_LIB(value);
            char* buffer = (char*)malloc(strlen(lib->path) + 32);
            sprintf(buffer, "<ffi_lib '%s'>", lib->path);
            return buffer;
        }
        case OBJ_FFI_FUNC: {
            ObjFfiFunc* func = AS_FFI_FUNC(value);
            char* buffer = (char*)malloc(strlen(func->name) + 32);
            sprintf(buffer, "<ffi_func '%s'>", func->name);
            return buffer;
        }
        case OBJ_SQLITE_DB: {
            ObjSqliteDb* db = AS_SQLITE_DB(value);
            char* buffer = (char*)malloc(strlen(db->path) + 32);
            sprintf(buffer, "<sqlite3_db '%s'>", db->path);
            return buffer;
        }
        case OBJ_THREAD: {
            ObjThread* t = AS_THREAD(value);
            char* buffer = (char*)malloc(64);
            sprintf(buffer, "<Thread %s at %p>", t->isAlive ? "running" : "idle", (void*)t);
            return buffer;
        }
        case OBJ_LOCK: {
            ObjLock* l = AS_LOCK(value);
            char* buffer = (char*)malloc(64);
            sprintf(buffer, "<Lock %s at %p>", l->isLocked ? "locked" : "unlocked", (void*)l);
            return buffer;
        }
        case OBJ_ACTOR: {
            ObjActor* a = AS_ACTOR(value);
            char* buffer = (char*)malloc(64);
            sprintf(buffer, "<Actor #%d, %s>", a->actorId, a->isRunning ? "running" : "idle");
            return buffer;
        }
        case OBJ_TASK: {
            ObjTask* task = AS_TASK(value);
            char* buffer = (char*)malloc(64);
            sprintf(buffer, "<Task %s>", task->isDone ? "finished" : "pending");
            return buffer;
        }
        case OBJ_RECORD_DEF: {
            ObjRecordDef* def = AS_RECORD_DEF(value);
            char* buffer = (char*)malloc(def->name->length + 32);
            sprintf(buffer, "<record %s>", def->name->chars);
            return buffer;
        }
        case OBJ_RECORD: {
            ObjRecord* rec = AS_RECORD(value);
            size_t cap = 128;
            char* buffer = (char*)malloc(cap);
            sprintf(buffer, "%s(", rec->def->name->chars);
            size_t len = strlen(buffer);
            for (int i = 0; i < rec->def->fieldCount; i++) {
                char* fieldStr = objectToStringAlloc(rec->fields[i]);
                size_t needed = len + strlen(rec->def->fieldNames[i]->chars) + strlen(fieldStr) + 8;
                if (needed >= cap) {
                    cap = needed * 2;
                    buffer = (char*)realloc(buffer, cap);
                }
                sprintf(buffer + len, "%s=%s%s", rec->def->fieldNames[i]->chars, fieldStr, (i < rec->def->fieldCount - 1) ? ", " : "");
                len = strlen(buffer);
                free(fieldStr);
            }
            strcat(buffer, ")");
            return buffer;
        }
        case OBJ_CHANNEL: {
            ObjChannel* chan = AS_CHANNEL(value);
            char* buffer = (char*)malloc(64);
            sprintf(buffer, "<Channel capacity=%d items=%d>", chan->capacity, chan->items.count);
            return buffer;
        }
        case OBJ_ACTOR_POOL: {
            ObjActorPool* pool = AS_ACTOR_POOL(value);
            char* buffer = (char*)malloc(64);
            sprintf(buffer, "<ActorPool size=%d>", pool->size);
            return buffer;
        }
        case OBJ_ENUM: {
            ObjEnum* e = AS_ENUM(value);
            char* buffer = (char*)malloc(e->name->length + 32);
            sprintf(buffer, "<enum %s>", e->name->chars);
            return buffer;
        }
        case OBJ_SUPERVISOR: {
            ObjSupervisor* sup = AS_SUPERVISOR(value);
            char* buffer = (char*)malloc(sup->strategy->length + 64);
            sprintf(buffer, "<Supervisor strategy='%s' count=%d>", sup->strategy->chars, sup->supervisedActors.count);
            return buffer;
        }
        case OBJ_RING_BUFFER: {
            ObjRingBuffer* rb = AS_RING_BUFFER(value);
            char* buffer = (char*)malloc(64);
            sprintf(buffer, "<RingBuffer capacity=%d count=%d>", rb->capacity, rb->count);
            return buffer;
        }
        case OBJ_DATAFRAME: {
            ObjDataFrame* df = AS_DATAFRAME(value);
            char* buffer = (char*)malloc(64);
            sprintf(buffer, "<DataFrame rows=%d cols=%d>", df->numRows, df->numCols);
            return buffer;
        }
        case OBJ_FLUTTER_ENGINE: {
            ObjFlutterEngine* fe = AS_FLUTTER_ENGINE(value);
            char* buffer = (char*)malloc(fe->projectDir->length + 64);
            sprintf(buffer, "<FlutterEngine dir='%s' running=%s>", fe->projectDir->chars, fe->isRunning ? "True" : "False");
            return buffer;
        }
        case OBJ_WEBSOCKET_SERVER: {
            ObjWebSocketServer* ws = AS_WEBSOCKET_SERVER(value);
            char* buffer = (char*)malloc(ws->host->length + 64);
            sprintf(buffer, "<WebSocketServer host='%s' port=%d running=%s>", ws->host->chars, ws->port, ws->isRunning ? "True" : "False");
            return buffer;
        }
        case OBJ_GUI_WINDOW: {
            ObjGuiWindow* win = AS_GUI_WINDOW(value);
            char* buffer = (char*)malloc(win->title->length + 64);
            sprintf(buffer, "<GuiWindow title='%s' size=%dx%d open=%s>", win->title->chars, win->width, win->height, win->isOpen ? "True" : "False");
            return buffer;
        }
        case OBJ_BOUND_METHOD: {
            ObjBoundMethod* bm = AS_BOUND_METHOD(value);
            const char* name = bm->method->function->name
                               ? bm->method->function->name->chars
                               : "?";
            char* buffer = (char*)malloc(strlen(name) + 32);
            sprintf(buffer, "<bound method %s>", name);
            return buffer;
        }
        case OBJ_UPVALUE: {
            char* buffer = (char*)malloc(16);
            sprintf(buffer, "<upvalue>");
            return buffer;
        }
        case OBJ_FILE: {
            ObjFile* file = AS_FILE(value);
            const char* path = file->path ? file->path : "";
            const char* mode = file->mode ? file->mode : "";
            char* buffer = (char*)malloc(strlen(path) + strlen(mode) + 32);
            sprintf(buffer, "<file '%s', mode '%s'>", path, mode);
            return buffer;
        }
        default: {
            char* buffer = (char*)malloc(32);
            sprintf(buffer, "<object %d>", OBJ_TYPE(value));
            return buffer;
        }
    }
}

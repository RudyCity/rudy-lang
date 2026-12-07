#include "rudy/core/memory.h"
#include "rudy/core/bigint.h"
#include "rudy/runtime/jit.h"
#include "rudy/frontend/compiler.h"
#include "rudy/runtime/gpu.h"
#include "rudy/ai/ai_device.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/llama_engine.h"
#include "rudy/core/table.h"
#include "rudy/stdlib/sqlite_native.h"
#include "rudy/runtime/vm.h"
#include "rudy/web/http_server.h"
#include "rudy/polyglot/python_bridge.h"

#define GC_HEAP_GROW_FACTOR 2

/* Defined in src/web/react_server_actions.c. Declared at file scope: a
 * block-scope function declaration trips MSVC C4210 under /W4. */
extern Table* reactGetServerActionRegistry(void);

/* ---- KI-25: DEBUG_STRESS_GC boot-window guard ---------------------------
 * The builtin-registration pass (registerBuiltins -> each registerBuiltin*,
 * plus initExceptions) builds its table keys and values as plain C locals:
 *     tableSet(&mod->globals, copyString("name", 4),
 *              OBJ_VAL(copyString("posix", 5)));
 * No GC root covers those objects until the owning table stores them, so a
 * forced collection inside tableSet's adjustCapacity sweeps the in-flight
 * key (heap-use-after-free in findEntry, then SIGSEGV while the VM is still
 * "idle or pre-initialization"). Normal builds never trip this - nextGC's
 * 4MB floor keeps major GCs out of the boot phase - only the stress hook
 * fires there. Suspend the hook for the whole initVM() window instead of
 * auditing ~3.6k registration sites for rooting; initVM re-arms it once
 * every boot-time structure is rooted. */
static int stressGcSuppressDepth = 0;

void rudySuppressStressGc(void) {
    stressGcSuppressDepth++;
}

void rudyResumeStressGc(void) {
    if (stressGcSuppressDepth > 0) {
        stressGcSuppressDepth--;
    }
}

void* reallocate(void* pointer, size_t oldSize, size_t newSize) {
    vm.bytesAllocated += newSize - oldSize;
    if (newSize > oldSize) {
        /* P1-7: only object-scale allocations feed the minor-GC cadence.
           Large buffers (string-concat results, tensor storage, grown
           containers) are reclaimed together with their owning object;
           counting their bytes here made every big string concat trigger
           a full minor GC (~900x per string_build run). They still drive
           the major-GC cadence via bytesAllocated. */
        size_t p17Delta = (size_t)(newSize - oldSize);
        if (p17Delta <= 8192) {
            vm.nurseryAllocated += p17Delta;
        }
    }

    if (newSize > oldSize) {
#ifdef DEBUG_STRESS_GC
        if (stressGcSuppressDepth == 0) {
            collectGarbage();
        }
#endif
        if (vm.nurseryAllocated > vm.nextMinorGC && vm.nextMinorGC > 0) {
            collectNursery();
        }
        if (vm.bytesAllocated > vm.nextGC) {
            collectGarbage();
        }
    }

    if (newSize == 0) {
        if (pointer != NULL && vm.nurseryArena != NULL &&
            (uint8_t*)pointer >= vm.nurseryArena &&
            (uint8_t*)pointer < vm.nurseryArena + vm.nurseryCap) {
            return NULL;
        }
        free(pointer);
        return NULL;
    }

    void* result = realloc(pointer, newSize);
    if (result == NULL) {
        fprintf(stderr, "Out of memory in Rudy runtime!\n");
        exit(1);
    }
    return result;

}

/* ---- VM external-resource registry -------------------------------------
 * Model-loader state (RmdlMmapFile mapping handles, RmdlTransformerContext
 * KV caches and work buffers) lives outside the GC object system: the
 * model dict keeps only the raw pointers as ints, so the GC never marks
 * them and nothing reclaims them when the dict dies with the VM lifetime
 * (the deterministic rmdl leak driver measured 79.5MB/112 allocs leaked
 * per full-corpus pass). The VM owns this registry instead: creators
 * register the handle plus its closer, explicit owners unregister when
 * they close early, and freeVM()/initVM() drain whatever is still
 * tracked. Nodes use plain malloc/free so the registry itself never
 * feeds the GC allocator (no reentrancy, no collection skew). */
struct VmResource {
    struct VmResource* next;
    void* resource;
    VmResourceCloser closer;
};

static VmResource* s_vmResources = NULL;

void* trackVmResource(void* resource, VmResourceCloser closer) {
    if (resource == NULL) return NULL;
    VmResource* node = (VmResource*)malloc(sizeof(VmResource));
    if (node == NULL) {
        fprintf(stderr, "Out of memory in Rudy runtime!\n");
        exit(1);
    }
    node->resource = resource;
    node->closer = closer;
    node->next = s_vmResources;
    s_vmResources = node;
    return resource;
}

bool untrackVmResource(void* resource) {
    VmResource** link = &s_vmResources;
    while (*link != NULL) {
        if ((*link)->resource == resource) {
            VmResource* dead = *link;
            *link = dead->next;
            free(dead);
            return true;
        }
        link = &(*link)->next;
    }
    return false;
}

void closeVmResources(void) {
    VmResource* node = s_vmResources;
    /* Detach before closing: a closer may explicitly close another tracked
     * resource through its owner (torch.close_model chains ctx -> mmap),
     * and those unlinks must not walk a half-drained list. */
    s_vmResources = NULL;
    while (node != NULL) {
        VmResource* next = node->next;
        node->closer(node->resource);
        free(node);
        node = next;
    }
}

#define FREELIST_CAP 512
typedef struct {
    Obj* items[FREELIST_CAP];
    int count;
} ObjFreelist;

static ObjFreelist s_freelistList = { {0}, 0 };
static ObjFreelist s_freelistDict = { {0}, 0 };
static ObjFreelist s_freelistUpvalue = { {0}, 0 };

Obj* popObjFromFreelist(ObjType type) {
    if (type == OBJ_LIST && s_freelistList.count > 0) {
        return s_freelistList.items[--s_freelistList.count];
    }
    if (type == OBJ_DICT && s_freelistDict.count > 0) {
        return s_freelistDict.items[--s_freelistDict.count];
    }
    if (type == OBJ_UPVALUE && s_freelistUpvalue.count > 0) {
        return s_freelistUpvalue.items[--s_freelistUpvalue.count];
    }
    return NULL;
}

bool pushObjToFreelist(Obj* object) {
    if (object->type == OBJ_LIST && s_freelistList.count < FREELIST_CAP) {
        s_freelistList.items[s_freelistList.count++] = object;
        return true;
    }
    if (object->type == OBJ_DICT && s_freelistDict.count < FREELIST_CAP) {
        s_freelistDict.items[s_freelistDict.count++] = object;
        return true;
    }
    if (object->type == OBJ_UPVALUE && s_freelistUpvalue.count < FREELIST_CAP) {
        s_freelistUpvalue.items[s_freelistUpvalue.count++] = object;
        return true;
    }
    return false;
}

void clearObjFreelist(void) {
    for (int i = 0; i < s_freelistList.count; i++) {
        FREE(ObjList, s_freelistList.items[i]);
    }
    s_freelistList.count = 0;

    for (int i = 0; i < s_freelistDict.count; i++) {
        FREE(ObjDict, s_freelistDict.items[i]);
    }
    s_freelistDict.count = 0;

    for (int i = 0; i < s_freelistUpvalue.count; i++) {
        FREE(ObjUpvalue, s_freelistUpvalue.items[i]);
    }
    s_freelistUpvalue.count = 0;
}

void markObject(Obj* object) {
    if (object == NULL) return;
    if (object->isMarked) return;

#ifdef DEBUG_LOG_GC
    printf("%p mark ", (void*)object);
    printValue(OBJ_VAL(object));
    printf("\n");
#endif

    object->isMarked = true;

    if (vm.grayCapacity < vm.grayCount + 1) {
        vm.grayCapacity = GROW_CAPACITY(vm.grayCapacity);
        vm.grayStack = (Obj**)realloc(vm.grayStack, sizeof(Obj*) * vm.grayCapacity);
        if (vm.grayStack == NULL) {
            fprintf(stderr, "Out of memory while marking objects!\n");
            exit(1);
        }
    }

    vm.grayStack[vm.grayCount++] = object;
}

void markValue(Value value) {
    if (IS_OBJ(value)) markObject(AS_OBJ(value));
}

static void markArray(ValueArray* array) {
    for (int i = 0; i < array->count; i++) {
        markValue(array->values[i]);
    }
}

static void blackenObject(Obj* object) {
#ifdef DEBUG_LOG_GC
    printf("%p blacken ", (void*)object);
    printValue(OBJ_VAL(object));
    printf("\n");
#endif

    switch (object->type) {
        case OBJ_BYTES:
        case OBJ_BYTEARRAY:
        case OBJ_COMPLEX:
        case OBJ_BIGINT:
            /* Leaf objects: their payload is raw bytes/scalars, never GC
             * objects. Falling through to the string case here used to read
             * ObjString::isCons out of a different layout, which sometimes
             * looked "true" and dereferenced garbage as cons children. */
            break;
        case OBJ_MEMORYVIEW:
            /* The view owns a reference to its underlying bytes/bytearray. */
            markValue(((ObjMemoryView*)object)->source);
            break;
        case OBJ_STRING: {
            /* KI-3 (P1-7 full): cons cells own two child strings. */
            ObjString* cons = (ObjString*)object;
            if (cons->isCons) {
                markObject((Obj*)cons->consLeft);
                markObject((Obj*)cons->consRight);
            }
            break;
        }
        case OBJ_UPVALUE:
            markValue(((ObjUpvalue*)object)->closed);
            break;
        case OBJ_FUNCTION: {
            ObjFunction* function = (ObjFunction*)object;
            markObject((Obj*)function->name);
            markArray(&function->chunk.constants);
            for (int i = 0; i < function->defaultCount; i++) {
                markValue(function->defaults[i]);
            }
            for (int i = 0; i < function->paramNameCount; i++) {
                markObject((Obj*)function->paramNames[i]);
            }
            break;
        }
        case OBJ_CLOSURE: {
            ObjClosure* closure = (ObjClosure*)object;
            markObject((Obj*)closure->function);
            for (int i = 0; i < closure->upvalueCount; i++) {
                markObject((Obj*)closure->upvalues[i]);
            }
            if (closure->module != NULL) markObject((Obj*)closure->module);
            break;
        }
        case OBJ_NATIVE: {
            ObjNative* native = (ObjNative*)object;
            markObject((Obj*)native->name);
            break;
        }
        case OBJ_LIST: {
            ObjList* list = (ObjList*)object;
            markArray(&list->items);
            break;
        }
        case OBJ_TUPLE: {
            ObjTuple* tuple = (ObjTuple*)object;
            markArray(&tuple->items);
            break;
        }
        case OBJ_SET: {
            ObjSet* set = (ObjSet*)object;
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied) {
                    markValue(set->entries[i].key);
                }
            }
            break;
        }
        case OBJ_DICT: {
            ObjDict* dict = (ObjDict*)object;
            markValue(dict->defaultFactory);
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    markValue(dict->entries[i].key);
                    markValue(dict->entries[i].value);
                }
            }
            break;
        }
        case OBJ_FILE:
            break;
        case OBJ_CLASS: {
            ObjClass* klass = (ObjClass*)object;
            markObject((Obj*)klass->name);
            markTable(&klass->methods);
            markObject((Obj*)klass->superclass);
            for (int i = 0; i < klass->baseCount; i++) {
                markObject((Obj*)klass->bases[i]);
            }
            for (int i = 0; i < klass->mroCount; i++) {
                markObject((Obj*)klass->mro[i]);
            }
            if (klass->initializer != NULL) markObject((Obj*)klass->initializer);
            break;
        }
        case OBJ_INSTANCE: {
            ObjInstance* instance = (ObjInstance*)object;
            markObject((Obj*)instance->klass);
            markTable(&instance->fields);
            for (int i = 0; i < instance->fieldCount; i++) {
                if (instance->fieldKeys[i] != NULL) markObject((Obj*)instance->fieldKeys[i]);
                markValue(instance->fieldVals[i]);
            }
            break;
        }
        case OBJ_BOUND_METHOD: {
            ObjBoundMethod* bound = (ObjBoundMethod*)object;
            markValue(bound->receiver);
            markObject((Obj*)bound->method);
            break;
        }
        case OBJ_PROPERTY: {
            ObjProperty* prop = (ObjProperty*)object;
            markValue(prop->getter);
            markValue(prop->setter);
            markValue(prop->deleter);
            break;
        }
        case OBJ_REGEX_MATCH: {
            ObjRegexMatch* match = (ObjRegexMatch*)object;
            if (match->string != NULL) markObject((Obj*)match->string);
            for (int i = 0; i < match->groupCount; i++) {
                if (match->groups && match->groups[i] != NULL) {
                    markObject((Obj*)match->groups[i]);
                }
            }
            break;
        }
        case OBJ_ARG_PARSER: {
            ObjArgParser* parser = (ObjArgParser*)object;
            if (parser->prog != NULL) markObject((Obj*)parser->prog);
            if (parser->description != NULL) markObject((Obj*)parser->description);
            if (parser->epilog != NULL) markObject((Obj*)parser->epilog);
            for (int i = 0; i < parser->argCount; i++) {
                markValue(parser->args[i].defaultVal);
                if (parser->args[i].choices != NULL) {
                    markObject((Obj*)parser->args[i].choices);
                }
            }
            break;
        }
        case OBJ_MODULE: {
            ObjModule* module = (ObjModule*)object;
            markObject((Obj*)module->name);
            markTable(&module->globals);
            break;
        }
        case OBJ_TENSOR: {
            ObjTensor* tensor = (ObjTensor*)object;
            if (tensor->grad != NULL) markObject((Obj*)tensor->grad);
            if (tensor->prev1 != NULL) markObject((Obj*)tensor->prev1);
            if (tensor->prev2 != NULL) markObject((Obj*)tensor->prev2);
            if (tensor->prev3 != NULL) markObject((Obj*)tensor->prev3);
            break;
        }
        case OBJ_GGUF_MODEL: {
            ObjGGUFModel* model = (ObjGGUFModel*)object;
            if (model->vocabulary != NULL) markObject((Obj*)model->vocabulary);
            if (model->nativeHardwareModel != NULL) markObject((Obj*)model->nativeHardwareModel);
            if (model->nativeHardwareContext != NULL) markObject((Obj*)model->nativeHardwareContext);
            break;
        }
        case OBJ_LLAMA_MODEL: {
            ObjLlamaModel* lm = (ObjLlamaModel*)object;
            if (lm->path != NULL) markObject((Obj*)lm->path);
            if (lm->vocabulary != NULL) markObject((Obj*)lm->vocabulary);
            break;
        }
        case OBJ_LLAMA_CONTEXT: {
            ObjLlamaContext* lc = (ObjLlamaContext*)object;
            if (lc->model != NULL) markObject((Obj*)lc->model);
            break;
        }
        case OBJ_LAZY_MODULE: {
            ObjLazyModule* lazy = (ObjLazyModule*)object;
            markObject((Obj*)lazy->name);
            markObject((Obj*)lazy->loaded);
            break;
        }
        case OBJ_TYPE_ALIAS: {
            ObjTypeAlias* alias = (ObjTypeAlias*)object;
            markObject((Obj*)alias->name);
            markValue(alias->resolver);
            markValue(alias->cached);
            break;
        }
        case OBJ_SENTINEL: {
            markObject((Obj*)(((ObjSentinel*)object)->name));
            break;
        }
        case OBJ_ITERATOR: {
            ObjIterator* it = (ObjIterator*)object;
            markArray(&it->sources);
            break;
        }
        case OBJ_GENERATOR: {
            ObjGenerator* gen = (ObjGenerator*)object;
            markObject((Obj*)gen->closure);
            for (int i = 0; i < gen->slotCount; i++) {
                markValue(gen->frameSlots[i]);
            }
            break;
        }
        case OBJ_FFI_LIB:
            break;
        case OBJ_FFI_FUNC: {
            ObjFfiFunc* func = (ObjFfiFunc*)object;
            markObject((Obj*)func->argTypes);
            break;
        }
        case OBJ_SQLITE_DB: {
            ObjSqliteDb* db = (ObjSqliteDb*)object;
            markTable(&db->tables);
            break;
        }
        case OBJ_THREAD: {
            ObjThread* t = (ObjThread*)object;
            markValue(t->target);
            markValue(t->args);
            break;
        }
        case OBJ_LOCK:
            break;
        case OBJ_ACTOR: {
            ObjActor* a = (ObjActor*)object;
            markValue(a->target);
            markValue(a->args);
            markArray(&a->inbox);
            break;
        }
        case OBJ_TASK: {
            ObjTask* task = (ObjTask*)object;
            markValue(task->target);
            markValue(task->args);
            markValue(task->result);
            break;
        }
        case OBJ_RECORD_DEF: {
            ObjRecordDef* def = (ObjRecordDef*)object;
            if (def->name != NULL) markObject((Obj*)def->name);
            /* KI-27 (T26): the def can be reached by the remembered set
             * mid-construction (fieldCount may be set while the fieldNames
             * array is still NULL or partially filled); a stress collection
             * then walks NULL/garbage slots (SEGV). */
            if (def->fieldNames != NULL) {
                for (int i = 0; i < def->fieldCount; i++) {
                    if (def->fieldNames[i] != NULL) markObject((Obj*)def->fieldNames[i]);
                }
            }
            break;
        }
        case OBJ_RECORD: {
            ObjRecord* rec = (ObjRecord*)object;
            if (rec->def != NULL) markObject((Obj*)rec->def);
            if (rec->fields != NULL) {
                for (int i = 0; i < rec->fieldCount; i++) {
                    markValue(rec->fields[i]);
                }
            }
            break;
        }
        case OBJ_CHANNEL: {
            ObjChannel* chan = (ObjChannel*)object;
            markArray(&chan->items);
            break;
        }
        case OBJ_ACTOR_POOL: {
            ObjActorPool* pool = (ObjActorPool*)object;
            markValue(pool->workerFn);
            break;
        }
        case OBJ_ENUM: {
            ObjEnum* e = (ObjEnum*)object;
            markObject((Obj*)e->name);
            markTable(&e->values);
            break;
        }
        case OBJ_SUPERVISOR: {
            ObjSupervisor* sup = (ObjSupervisor*)object;
            markObject((Obj*)sup->strategy);
            markArray(&sup->supervisedActors);
            markArray(&sup->restartCounts);
            break;
        }
        case OBJ_RING_BUFFER: {
            ObjRingBuffer* rb = (ObjRingBuffer*)object;
            /* KI-27 (T25): capacity is set before the buffer allocation;
             * GC inside that allocation must not mark a NULL buffer. */
            if (rb->buffer != NULL) {
                for (int i = 0; i < rb->capacity; i++) {
                    markValue(rb->buffer[i]);
                }
            }
            break;
        }
        case OBJ_DATAFRAME: {
            ObjDataFrame* df = (ObjDataFrame*)object;
            for (int i = 0; i < df->numCols; i++) {
                markObject((Obj*)df->colNames[i]);
                markArray(&df->columns[i]);
            }
            break;
        }
        case OBJ_FLUTTER_ENGINE: {
            ObjFlutterEngine* fe = (ObjFlutterEngine*)object;
            markObject((Obj*)fe->projectDir);
            markTable(&fe->channels);
            break;
        }
        case OBJ_WEBSOCKET_SERVER: {
            ObjWebSocketServer* ws = (ObjWebSocketServer*)object;
            markObject((Obj*)ws->host);
            markArray(&ws->inMessages);
            break;
        }
        case OBJ_GUI_WINDOW: {
            ObjGuiWindow* win = (ObjGuiWindow*)object;
            markObject((Obj*)win->title);
            markArray(&win->drawCommands);
            break;
        }
    }
}

/* C-1: Write barrier. If `container` is in the old generation and
 * `stored` is a young heap object, record the container so the next
 * minor GC can rescan it. Without this, a young value reachable only
 * from an old container would be collected prematurely. */
void gcWriteBarrierSlow(Obj* container, Value stored) {
    if (container == NULL) return;
    if (container->generation == 0) return; /* young container — no barrier needed */
    if (!IS_OBJ(stored)) return;
    Obj* young = AS_OBJ(stored);
    if (young->generation == 1) return; /* not a young->old reference */
    /* De-duplicate: only add if not already present. */
    for (int i = 0; i < vm.rememberedSetCount; i++) {
        if (vm.rememberedSet[i] == container) return;
    }
    if (vm.rememberedSetCount >= 1024) {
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
    vm.rememberedSet[vm.rememberedSetCount++] = container;
}

/* KI-27 (T26): temporary GC-protection stack. Native/bridge code holds
 * freshly-built objects in plain C locals; any allocation below can run a
 * (stress-)collection and sweep them mid-construction. gcProtectTemp pins a
 * Value for the duration of the window; markRoots traces the whole stack;
 * callers release with gcPopTemps(n) once the dangerous allocations are
 * done. Unlike the VM value stack there is no fixed depth limit. */
static Value* gcTempStack = NULL;
static int gcTempCount = 0;
static int gcTempCapacity = 0;

void gcProtectTemp(Value v) {
    if (gcTempCount == gcTempCapacity) {
        int ncap = gcTempCapacity < 32 ? 32 : gcTempCapacity * 2;
        Value* ns = (Value*)realloc(gcTempStack, sizeof(Value) * (size_t)ncap);
        if (ns == NULL) return; /* best effort: protect nothing rather than die */
        gcTempStack = ns;
        gcTempCapacity = ncap;
    }
    gcTempStack[gcTempCount++] = v;
}

void gcPopTemps(int n) {
    gcTempCount -= n;
    if (gcTempCount < 0) gcTempCount = 0;
}

static void markRoots(void) {
    for (Value* slot = vm.stack; slot < vm.stackTop; slot++) {
        markValue(*slot);
    }

    for (int i = 0; i < vm.frameCount; i++) {
        markObject((Obj*)vm.frames[i].closure);
    }

    for (ObjUpvalue* upvalue = vm.openUpvalues; upvalue != NULL; upvalue = upvalue->next) {
        markObject((Obj*)upvalue);
    }

    markTable(&vm.globals);
    markTable(&vm.modules);
    if (vm.initString != NULL) markObject((Obj*)vm.initString);
    if (vm.hashStringDunder != NULL) markObject((Obj*)vm.hashStringDunder);
    if (vm.eqStringDunder != NULL) markObject((Obj*)vm.eqStringDunder);
    for (int i = 0; i < vm.activeExceptionCount; i++) {
        markValue(vm.activeExceptionStack[i]);
    }
    markValue(vm.lastTraceback);
    markValue(vm.kwCallDict); /* KI-27 (T31): OP_CALL_KW root */
    for (int i = 0; i < gcTempCount; i++) {
        markValue(gcTempStack[i]); /* KI-27 (T26): temp-protected values */
    }
    for (int i = 0; i < 256; i++) {
        if (vm.asciiChars[i] != NULL) {
            markObject((Obj*)vm.asciiChars[i]);
        }
    }
    for (int i = 0; i < SMALL_INT_CACHE_MAX; i++) {
        if (vm.smallIntStrs[i] != NULL) {
            markObject((Obj*)vm.smallIntStrs[i]);
        }
    }
    // P1-3: method caches hold strong refs (klass/name/method) - mark them so
    // cached entries cannot dangle after a collection. Also covers the legacy
    // lastGetProp memo + picTable, which were never rooted before this patch.
    for (int i = 0; i < MIC_METHOD_CAPACITY; i++) {
        MicMethodEntry* e = &vm.micMethods[i];
        if (e->klass != NULL) {
            markObject((Obj*)e->klass);
            markObject((Obj*)e->name);
            markValue(e->method);
        }
    }
    if (vm.lastGetPropClass != NULL) {
        markObject((Obj*)vm.lastGetPropClass);
        markObject((Obj*)vm.lastGetPropName);
        markValue(vm.lastGetPropValue);
    }
    for (int i = 0; i < PIC_CAPACITY; i++) {
        if (vm.picTable[i].klass != NULL) {
            markObject((Obj*)vm.picTable[i].klass);
            markObject((Obj*)vm.picTable[i].name);
            markValue(vm.picTable[i].value);
        }
    }
    markCompilerRoots();
    Value httpRouter = getHttpServerRouter();
    if (!IS_NONE(httpRouter)) {
        markValue(httpRouter);
    }
    /* KI-27 (T33): C-static registries hold GC objects (keys/values); keep them
     * rooted like the http router above. */
    {
        markTable(reactGetServerActionRegistry());
    }
    pyMarkRoots();

    /* C-1: Re-mark containers in the remembered set so their young
     * references are traced. Trace from each by marking it; blackenObject
     * will then walk its children. */
    for (int i = 0; i < vm.rememberedSetCount; i++) {
        Obj* o = vm.rememberedSet[i];
        if (o != NULL && o->generation == 1 && !o->isMarked) {
            markObject(o);
        }
    }
}

static void traceReferences(void) {
    while (vm.grayCount > 0) {
        Obj* object = vm.grayStack[--vm.grayCount];
        blackenObject(object);
    }
}

static void freeObject(Obj* object) {
#ifdef DEBUG_LOG_GC
    printf("%p free type %d\n", (void*)object, object->type);
#endif

    switch (object->type) {
        case OBJ_BYTES: {
            ObjBytes* bytes = (ObjBytes*)object;
            if (bytes->bytes != NULL) {
                FREE_ARRAY(uint8_t, bytes->bytes, bytes->length);
            }
            FREE(ObjBytes, object);
            break;
        }
        case OBJ_BYTEARRAY: {
            ObjByteArray* ba = (ObjByteArray*)object;
            if (ba->bytes != NULL) {
                FREE_ARRAY(uint8_t, ba->bytes, ba->capacity);
            }
            FREE(ObjByteArray, object);
            break;
        }
        case OBJ_MEMORYVIEW: {
            FREE(ObjMemoryView, object);
            break;
        }
        case OBJ_COMPLEX: {
            FREE(ObjComplex, object);
            break;
        }
        case OBJ_BIGINT: {
            ObjBigInt* bi = (ObjBigInt*)object;
            if (bi->digits != bi->inlineBuffer && bi->digits != NULL) {
                FREE_ARRAY(mp_digit, bi->digits, bi->capacity);
            }
            FREE(ObjBigInt, object);
            break;
        }
        case OBJ_STRING: {
            ObjString* string = (ObjString*)object;
            if (string->chars != string->ssoBuffer && string->chars != NULL) {
                FREE_ARRAY(char, string->chars, string->length + 1);
            }
            FREE(ObjString, object);
            break;
        }
        case OBJ_UPVALUE:
            if (pushObjToFreelist(object)) break;
            FREE(ObjUpvalue, object);
            break;
        case OBJ_FUNCTION: {
            ObjFunction* function = (ObjFunction*)object;
            jitInvalidateFunction(function); /* P3-1: drop traces for this function */
            freeChunk(&function->chunk);
            FREE(ObjFunction, object);
            break;
        }
        case OBJ_CLOSURE: {
            ObjClosure* closure = (ObjClosure*)object;
            FREE_ARRAY(ObjUpvalue*, closure->upvalues, closure->upvalueCount);
            FREE(ObjClosure, object);
            break;
        }
        case OBJ_NATIVE:
            FREE(ObjNative, object);
            break;
        case OBJ_LIST: {
            ObjList* list = (ObjList*)object;
            freeValueArray(&list->items);
            if (pushObjToFreelist(object)) break;
            FREE(ObjList, object);
            break;
        }
        case OBJ_TUPLE: {
            ObjTuple* tuple = (ObjTuple*)object;
            freeValueArray(&tuple->items);
            if (pushObjToFreelist(object)) break;
            FREE(ObjTuple, object);
            break;
        }
        case OBJ_SET: {
            ObjSet* set = (ObjSet*)object;
            FREE_ARRAY(SetEntry, set->entries, set->capacity);
            if (pushObjToFreelist(object)) break;
            FREE(ObjSet, object);
            break;
        }
        case OBJ_DICT: {
            ObjDict* dict = (ObjDict*)object;
            FREE_ARRAY(DictEntry, dict->entries, dict->capacity);
            if (dict->indices) FREE_ARRAY(int32_t, dict->indices, dict->capacity); /* KI-11 (P2-8) */
            if (pushObjToFreelist(object)) break;
            FREE(ObjDict, object);
            break;
        }
        case OBJ_FILE: {
            ObjFile* file = (ObjFile*)object;
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->isOpen = false;
            }
            if (file->deleteOnClose && file->path != NULL) {
                remove(file->path); /* KI-5: NamedTemporaryFile delete=True */
                file->deleteOnClose = false;
            }
            if (file->path) free(file->path);
            if (file->mode) free(file->mode);
            if (file->encoding) free(file->encoding);
            FREE(ObjFile, object);
            break;
        }
        case OBJ_CLASS: {
            ObjClass* klass = (ObjClass*)object;
            freeTable(&klass->methods);
            if (klass->bases != NULL) {
                FREE_ARRAY(ObjClass*, klass->bases, klass->baseCount);
            }
            if (klass->mro != NULL) {
                FREE_ARRAY(ObjClass*, klass->mro, klass->mroCount);
            }
            FREE(ObjClass, object);
            break;
        }
        case OBJ_INSTANCE: {
            ObjInstance* instance = (ObjInstance*)object;
            freeTable(&instance->fields);
            /* P1-4: release the exact-fit field storage. */
            FREE_ARRAY(ObjString*, instance->fieldKeys, instance->fieldCap);
            FREE_ARRAY(Value, instance->fieldVals, instance->fieldCap);
            FREE(ObjInstance, object);
            break;
        }
        case OBJ_BOUND_METHOD:
            FREE(ObjBoundMethod, object);
            break;
        case OBJ_PROPERTY:
            FREE(ObjProperty, object);
            break;
        case OBJ_REGEX_MATCH: {
            ObjRegexMatch* match = (ObjRegexMatch*)object;
            if (match->groups != NULL) FREE_ARRAY(ObjString*, match->groups, match->groupCount);
            if (match->starts != NULL) FREE_ARRAY(int, match->starts, match->groupCount);
            if (match->ends != NULL) FREE_ARRAY(int, match->ends, match->groupCount);
            FREE(ObjRegexMatch, object);
            break;
        }
        case OBJ_ARG_PARSER: {
            ObjArgParser* parser = (ObjArgParser*)object;
            if (parser->args != NULL) FREE_ARRAY(ArgDef, parser->args, parser->argCapacity);
            FREE(ObjArgParser, object);
            break;
        }
        case OBJ_MODULE: {
            ObjModule* module = (ObjModule*)object;
            freeTable(&module->globals);
            FREE(ObjModule, object);
            break;
        }
        case OBJ_TENSOR: {
            ObjTensor* tensor = (ObjTensor*)object;
            if (tensor->gpuDevice != NULL) {
                // RMDL Q4_0/Q8_0 CUDA device copy — host buffer stays alive for CPU fallback
                rmdlCudaFreeWeights(tensor->gpuDevice);
                tensor->gpuDevice = NULL;
            }
            if (tensor->onGpu && tensor->gpuPointer != NULL) {
                size_t bytes = (size_t)(tensor->totalElements * sizeof(double));
                aiDeviceTrackCudaFree(bytes);
                if (tensor->intParam3 == 1) {
                    cudaAutogradFree(tensor->gpuPointer);
                } else if (tensor->intParam2) {
                    /* Tag 2 is shared: rmdlTensorUploadToGpu keeps the raw
                     * quantized host buffer (plain malloc, intParam2-tagged)
                     * in gpuPointer for CPU fallback, while tensorToGpu's
                     * host fallback stores a gpuAlloc'd FP64 buffer there.
                     * Dispatch on the intParam2 discriminator the rest of
                     * this file uses; the old rmdlCudaFreeWeights() call fed
                     * a raw buffer to a weights-struct deallocator and
                     * silently leaked both flavors when CUDA was absent. */
                    free(tensor->gpuPointer);
                } else {
                    gpuFree(tensor->gpuPointer);
                }
                tensor->gpuPointer = NULL;
                tensor->onGpu = false;
            } else if (tensor->intParam2 && tensor->gpuPointer != NULL) {
                free(tensor->gpuPointer);
                tensor->gpuPointer = NULL;
            }
            FREE_ARRAY(int64_t, tensor->shape, tensor->ndim);
            FREE_ARRAY(int64_t, tensor->strides, tensor->ndim);
            if (tensor->data != NULL) {
                FREE_ARRAY(double, tensor->data, tensor->totalElements > 0 ? tensor->totalElements : 1);
            }
            FREE(ObjTensor, object);
            break;
        }
        case OBJ_LAZY_MODULE:
            FREE(ObjLazyModule, object);
            break;
        case OBJ_TYPE_ALIAS:
            FREE(ObjTypeAlias, object);
            break;
        case OBJ_SENTINEL:
            FREE(ObjSentinel, object);
            break;
        case OBJ_ITERATOR: {
            ObjIterator* it = (ObjIterator*)object;
            freeValueArray(&it->sources);
            FREE(ObjIterator, object);
            break;
        }
        case OBJ_GENERATOR: {
            ObjGenerator* gen = (ObjGenerator*)object;
            if (gen->frameSlots) {
                FREE_ARRAY(Value, gen->frameSlots, gen->slotCount);
            }
            FREE(ObjGenerator, object);
            break;
        }
        case OBJ_FFI_LIB: {
            ObjFfiLib* lib = (ObjFfiLib*)object;
            if (lib->path) free(lib->path);
            FREE(ObjFfiLib, object);
            break;
        }
        case OBJ_FFI_FUNC: {
            ObjFfiFunc* func = (ObjFfiFunc*)object;
            if (func->name) free(func->name);
            if (func->returnType) free(func->returnType);
            FREE(ObjFfiFunc, object);
            break;
        }
        case OBJ_SQLITE_DB: {
            ObjSqliteDb* db = (ObjSqliteDb*)object;
            if (db->nativeDb) sqliteNativeClose(db->nativeDb);
            if (db->path) free(db->path);
            freeTable(&db->tables);
            FREE(ObjSqliteDb, object);
            break;
        }
        case OBJ_THREAD: {
            FREE(ObjThread, object);
            break;
        }
        case OBJ_LOCK: {
            FREE(ObjLock, object);
            break;
        }
        case OBJ_ACTOR: {
            ObjActor* a = (ObjActor*)object;
            freeValueArray(&a->inbox);
            FREE(ObjActor, object);
            break;
        }
        case OBJ_TASK: {
            FREE(ObjTask, object);
            break;
        }
        case OBJ_RECORD_DEF: {
            ObjRecordDef* def = (ObjRecordDef*)object;
            FREE_ARRAY(ObjString*, def->fieldNames, def->fieldCount);
            FREE(ObjRecordDef, object);
            break;
        }
        case OBJ_RECORD: {
            ObjRecord* rec = (ObjRecord*)object;
            FREE_ARRAY(Value, rec->fields, rec->fieldCount);
            FREE(ObjRecord, object);
            break;
        }
        case OBJ_CHANNEL: {
            ObjChannel* chan = (ObjChannel*)object;
            freeValueArray(&chan->items);
            FREE(ObjChannel, object);
            break;
        }
        case OBJ_ACTOR_POOL: {
            FREE(ObjActorPool, object);
            break;
        }
        case OBJ_ENUM: {
            ObjEnum* e = (ObjEnum*)object;
            freeTable(&e->values);
            FREE(ObjEnum, object);
            break;
        }
        case OBJ_SUPERVISOR: {
            ObjSupervisor* sup = (ObjSupervisor*)object;
            freeValueArray(&sup->supervisedActors);
            freeValueArray(&sup->restartCounts);
            FREE(ObjSupervisor, object);
            break;
        }
        case OBJ_RING_BUFFER: {
            ObjRingBuffer* rb = (ObjRingBuffer*)object;
            FREE_ARRAY(Value, rb->buffer, rb->capacity);
            FREE(ObjRingBuffer, object);
            break;
        }
        case OBJ_DATAFRAME: {
            ObjDataFrame* df = (ObjDataFrame*)object;
            for (int i = 0; i < df->numCols; i++) {
                freeValueArray(&df->columns[i]);
            }
            FREE_ARRAY(ObjString*, df->colNames, df->numCols);
            FREE_ARRAY(ValueArray, df->columns, df->numCols);
            FREE(ObjDataFrame, object);
            break;
        }
        case OBJ_FLUTTER_ENGINE: {
            ObjFlutterEngine* fe = (ObjFlutterEngine*)object;
            freeTable(&fe->channels);
            FREE(ObjFlutterEngine, object);
            break;
        }
        case OBJ_WEBSOCKET_SERVER: {
            ObjWebSocketServer* ws = (ObjWebSocketServer*)object;
            freeValueArray(&ws->inMessages);
            FREE(ObjWebSocketServer, object);
            break;
        }
        case OBJ_GUI_WINDOW: {
            ObjGuiWindow* win = (ObjGuiWindow*)object;
            freeValueArray(&win->drawCommands);
            FREE(ObjGuiWindow, object);
            break;
        }
        case OBJ_GGUF_MODEL: {
            freeGGUFModel((ObjGGUFModel*)object);
            break;
        }
        case OBJ_LLAMA_MODEL: {
            freeLlamaModel((ObjLlamaModel*)object);
            break;
        }
        case OBJ_LLAMA_CONTEXT: {
            freeLlamaContext((ObjLlamaContext*)object);
            break;
        }
    }
}

static void sweepNursery(void) {
    Obj* previous = NULL;
    Obj* object = vm.objects;

    while (object != NULL) {
        if (object->generation == 0) {
            if (object->isMarked) {
                object->isMarked = false;
                object->generation = 1; // Promote survivor to Gen 1 Old Gen!
                previous = object;
                object = object->next;
            } else {
                Obj* unreached = object;
                object = object->next;
                if (previous != NULL) {
                    previous->next = object;
                } else {
                    vm.objects = object;
                }
                if (unreached->type == OBJ_STRING) {
                    ObjString* str = (ObjString*)unreached;
                    if (str->isInterned) {
                        tableDelete(&vm.strings, str);
                    }
                }
                freeObject(unreached);
            }
        } else {
            // Gen 1 (Old Gen) object: clear mark bit if marked
            if (object->isMarked) {
                object->isMarked = false;
            }
            previous = object;
            object = object->next;
        }
    }
}

void collectNursery(void) {
#ifdef DEBUG_LOG_GC
    printf("-- minor gc (nursery) begin\n");
    size_t before = vm.bytesAllocated;
#endif

    markRoots();
    traceReferences();
    /* Note: Do NOT call tableRemoveWhite on vm.strings during minor GC,
     * because Old Generation objects are not fully traversed and their
     * interned string keys would be prematurely dropped. Full string table
     * pruning is performed during major GC (collectGarbage). */
    validateObjects("before sweepNursery");
    sweepNursery();
    validateObjects("after sweepNursery");

    /* C-1: Compact the remembered set. */
    int write = 0;
    for (int read = 0; read < vm.rememberedSetCount; read++) {
        Obj* o = vm.rememberedSet[read];
        if (o != NULL && o->generation == 1) {
            vm.rememberedSet[write++] = o;
        }
    }
    vm.rememberedSetCount = write;

    vm.minorGCCollections++;
    vm.gcCollections++;
    vm.nurseryAllocated = 0;
    vm.nurseryUsed = 0;
    size_t adaptiveMinor = vm.bytesAllocated / 4;
    if (adaptiveMinor < 1024 * 1024) adaptiveMinor = 1024 * 1024;
    if (adaptiveMinor > 32 * 1024 * 1024) adaptiveMinor = 32 * 1024 * 1024;
    vm.nextMinorGC = adaptiveMinor;

#ifdef DEBUG_LOG_GC
    printf("-- minor gc end, collected %zu bytes\n", before - vm.bytesAllocated);
#endif
}

static void sweep(void) {
    Obj* previous = NULL;
    Obj* object = vm.objects;

    while (object != NULL) {
        if (object->isMarked) {
            object->isMarked = false;
            object->generation = 1; // Promote to Old Gen
            previous = object;
            object = object->next;
        } else {
            Obj* unreached = object;
            object = object->next;
            if (previous != NULL) {
                previous->next = object;
            } else {
                vm.objects = object;
            }
            freeObject(unreached);
        }
    }
}

void collectGarbage(void) {
#ifdef DEBUG_LOG_GC
    printf("-- major gc begin\n");
    size_t before = vm.bytesAllocated;
#endif

    markRoots();
    traceReferences();
    tableRemoveWhite(&vm.strings);
    validateObjects("before sweep (major)");
    sweep();
    validateObjects("after sweep (major)");
    vm.rememberedSetCount = 0; // All live objects are promoted to Gen 1; clear stale pointers

    vm.majorGCCollections++;
    vm.gcCollections++;
    vm.nurseryAllocated = 0;
    
    size_t adaptiveMinor = vm.bytesAllocated / 4;
    if (adaptiveMinor < 1024 * 1024) adaptiveMinor = 1024 * 1024;
    if (adaptiveMinor > 32 * 1024 * 1024) adaptiveMinor = 32 * 1024 * 1024;
    vm.nextMinorGC = adaptiveMinor;

    vm.nextGC = vm.bytesAllocated * GC_HEAP_GROW_FACTOR;
    if (vm.nextGC < 4 * 1024 * 1024) {
        vm.nextGC = 4 * 1024 * 1024;
    }

#ifdef DEBUG_LOG_GC
    printf("-- major gc end\n");
    printf("   collected %zu bytes (from %zu to %zu) next at %zu\n",
           before - vm.bytesAllocated, before, vm.bytesAllocated, vm.nextGC);
#endif
}

void freeObjects(void) {
    validateObjects("at start of freeObjects");
    Obj* object = vm.objects;
    while (object != NULL) {
        Obj* next = object->next;
        int prevType = (int)object->type;
        void* prevPtr = (void*)object;
        freeObject(object);
        if (next != NULL && ((int)next->type < 0 || (int)next->type > (int)OBJ_MEMORYVIEW)) {
            printf("CORRUPTED immediately after freeing obj %p (type %d)! next=%p (type %d)\n",
                   prevPtr, prevType, (void*)next, (int)next->type);
            fflush(stdout);
            exit(1);
        }
        object = next;
    }
    free(vm.grayStack);
    free(gcTempStack);
    gcTempStack = NULL;
    gcTempCount = 0;
    gcTempCapacity = 0;
    clearObjFreelist();
    /* Post-condition: the object list is gone. Leaving the (now dangling)
     * head pointer set made any second freeVM() - including the new
     * initVM() re-init reclaim - walk freed memory. */
    vm.objects = NULL;
}

#ifdef DEBUG_VALIDATE_HEAP
void validateObjects(const char* label) {
    Obj* o = vm.objects;
    int count = 0;
    while (o) {
        if ((int)o->type < 0 || (int)o->type > (int)OBJ_MEMORYVIEW) {
            printf("HEAP CORRUPTED at [%s]! obj=%p idx=%d type=%d next=%p\n",
                   label, (void*)o, count, (int)o->type, (void*)o->next);
            fflush(stdout);
            exit(1);
        }
        o = o->next;
        count++;
    }
}
#endif

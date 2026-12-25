#include "rudy/core/object.h"
#include "rudy/core/bigint.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/gguf.h"
#include "rudy/runtime/gpu.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/runtime/vm_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void printCollectionValue(Value val) {
    if (IS_STRING(val)) {
        printf("'%s'", AS_CSTRING(val));
    } else {
        printValue(val);
    }
}

/* KI-4 (P2-11): single tensor renderer shared by print and str().
   Byte-identical to the historical printObject tensor output so benchmark
   tokens and regression expectations are unchanged. */
static char* tensorToStringAlloc(ObjTensor* t) {
    size_t cap = 256, len = 0;
    char* buf = (char*)malloc(cap);
    if (buf == NULL) return NULL;
#define T29_APP(...) do { \
        char t29tmp[160]; \
        int t29n = snprintf(t29tmp, sizeof(t29tmp), __VA_ARGS__); \
        if (t29n > 0) { \
            if (len + (size_t)t29n + 1 > cap) { \
                size_t t29cap2 = cap; \
                while (len + (size_t)t29n + 1 > t29cap2) t29cap2 *= 2; \
                char* t29nb = (char*)realloc(buf, t29cap2); \
                if (t29nb == NULL) { free(buf); return NULL; } \
                buf = t29nb; cap = t29cap2; \
            } \
            memcpy(buf + len, t29tmp, (size_t)t29n); \
            len += (size_t)t29n; \
        } \
    } while (0)
    const double* tData = t->data ? t->data : tensorGetDataOrDequant(t);
    if (!tData) {
        T29_APP("<quantized_tensor %lld elements, flags=0x%x>",
                (long long)t->totalElements, (unsigned int)t->intParam1);
    } else if (t->ndim == 1) {
        T29_APP("tensor([");
        for (int64_t i = 0; i < t->shape[0]; i++) {
            T29_APP("%.4g", tData[i]);
            if (i < t->shape[0] - 1) T29_APP(", ");
        }
        T29_APP("])");
    } else if (t->ndim == 2) {
        T29_APP("tensor([\n");
        for (int64_t r = 0; r < t->shape[0]; r++) {
            T29_APP("  [");
            for (int64_t c = 0; c < t->shape[1]; c++) {
                T29_APP("%.4g", tData[r * t->shape[1] + c]);
                if (c < t->shape[1] - 1) T29_APP(", ");
            }
            T29_APP("]");
            if (r < t->shape[0] - 1) T29_APP(",\n");
        }
        T29_APP("\n])");
    } else {
        T29_APP("<tensor %lld elements, shape (", (long long)t->totalElements);
        for (int i = 0; i < t->ndim; i++) {
            T29_APP("%lld", (long long)t->shape[i]);
            if (i < t->ndim - 1) T29_APP(", ");
        }
        T29_APP(")>");
    }
    buf[len] = '\0';
#undef T29_APP
    return buf;
}

void printObject(Value value) {
    switch (OBJ_TYPE(value)) {
        case OBJ_BYTES: {
            ObjBytes* b = AS_BYTES(value);
            printf("b'");
            for (int i = 0; i < b->length; i++) {
                uint8_t c = b->bytes[i];
                if (c >= 32 && c <= 126 && c != '\'' && c != '\\') {
                    printf("%c", c);
                } else {
                    printf("\\x%02x", c);
                }
            }
            printf("'");
            break;
        }
        case OBJ_BYTEARRAY: {
            ObjByteArray* b = AS_BYTEARRAY(value);
            printf("bytearray(b'");
            for (int i = 0; i < b->count; i++) {
                uint8_t c = b->bytes[i];
                if (c >= 32 && c <= 126 && c != '\'' && c != '\\') {
                    printf("%c", c);
                } else {
                    printf("\\x%02x", c);
                }
            }
            printf("')");
            break;
        }
        case OBJ_COMPLEX: {
            ObjComplex* c = AS_COMPLEX(value);
            if (c->real == 0.0) {
                printf("%gj", c->imag);
            } else {
                printf("(%g+%gj)", c->real, c->imag);
            }
            break;
        }
        case OBJ_BIGINT: {
            char* s = bigIntToString(AS_BIGINT(value), 10);
            if (s) {
                printf("%s", s);
                free(s);
            }
            break;
        }
        case OBJ_STRING:
            printf("%s", AS_CSTRING(value));
            break;
        case OBJ_LIST: {
            ObjList* list = AS_LIST(value);
            printf("[");
            for (int i = 0; i < list->items.count; i++) {
                printCollectionValue(list->items.values[i]);
                if (vm.exceptionRaised || vm.frameCount == 0) return;
                if (i < list->items.count - 1) printf(", ");
            }
            printf("]");
            break;
        }
        case OBJ_TUPLE: {
            ObjTuple* tuple = AS_TUPLE(value);
            printf("(");
            for (int i = 0; i < tuple->items.count; i++) {
                printCollectionValue(tuple->items.values[i]);
                if (vm.exceptionRaised || vm.frameCount == 0) return;
                if (i < tuple->items.count - 1) printf(", ");
                else if (tuple->items.count == 1) printf(",");
            }
            printf(")");
            break;
        }
        case OBJ_SET: {
            ObjSet* set = AS_SET(value);
            printf("{");
            int printed = 0;
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                    printCollectionValue(set->entries[i].key);
                    if (vm.exceptionRaised || vm.frameCount == 0) return;
                    printed++;
                    if (printed < set->count) printf(", ");
                }
            }
            printf("}");
            break;
        }
        case OBJ_DICT: {
            ObjDict* dict = AS_DICT(value);
            if (dict->isPyHandle) {
                Value reprVal;
                if (dictGetByCString(dict, "__repr__", &reprVal) && IS_STRING(reprVal)) {
                    printf("%s", AS_CSTRING(reprVal));
                    break;
                }
            }
            Value typeVal;
            if (dictGetByCString(dict, "_type", &typeVal) && IS_STRING(typeVal) && strcmp(AS_CSTRING(typeVal), "deque") == 0) {
                char* s = objectToStringAlloc(value);
                if (s) {
                    printf("%s", s);
                    free(s);
                    break;
                }
            }
            if (dict->isFrozen) printf("frozendict(");
            printf("{");
            int printed = 0;
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    if (printed > 0) printf(", ");
                    printCollectionValue(dict->entries[i].key);
                    if (vm.exceptionRaised || vm.frameCount == 0) return;
                    printf(": ");
                    printCollectionValue(dict->entries[i].value);
                    if (vm.exceptionRaised || vm.frameCount == 0) return;
                    printed++;
                }
            }
            printf("}");
            if (dict->isFrozen) printf(")");
            break;
        }
        case OBJ_FUNCTION: {
            ObjFunction* func = AS_FUNCTION(value);
            if (func->name == NULL) {
                printf("<script>");
            } else {
                printf("<function %s>", objStringChars(func->name));
            }
            break;
        }
        case OBJ_CLOSURE: {
            ObjFunction* func = AS_CLOSURE(value)->function;
            if (func->name == NULL) {
                printf("<script>");
            } else {
                printf("<function %s>", objStringChars(func->name));
            }
            break;
        }
        case OBJ_UPVALUE:
            printf("<upvalue>");
            break;
        case OBJ_NATIVE: {
            ObjNative* native = AS_NATIVE(value);
            printf("<built-in function %s>", native->name ? objStringChars(native->name) : "native");
            break;
        }
        case OBJ_FILE: {
            ObjFile* file = AS_FILE(value);
            printf("<file '%s', mode '%s'>", file->path ? file->path : "", file->mode ? file->mode : "");
            break;
        }
        case OBJ_CLASS: {
            ObjClass* klass = AS_CLASS(value);
            printf("<class '%s'>", objStringChars(klass->name));
            break;
        }
        case OBJ_INSTANCE: {
            ObjInstance* inst = AS_INSTANCE(value);
            if (inst->klass && inst->klass->name && strcmp(objStringChars(inst->klass->name), "Namespace") == 0) {
                printf("Namespace(");
                for (int i = 0; i < inst->fieldCount; i++) {
                    printf("%s=", objStringChars(inst->fieldKeys[i]));
                    printValue(inst->fieldVals[i]);
                    if (vm.exceptionRaised || vm.frameCount == 0) return;
                    if (i < inst->fieldCount - 1) printf(", ");
                }
                printf(")");
            } else {
                Value strRes = NONE_VAL;
                if (vmInvokeDunder0(value, "__str__", &strRes)) {
                    if (vm.exceptionRaised || vm.frameCount == 0) return;
                    if (IS_STRING(strRes)) {
                        printf("%s", AS_CSTRING(strRes));
                        break;
                    }
                    runtimeError("TypeError: __str__ returned non-string");
                    return;
                }
                if (vm.exceptionRaised || vm.frameCount == 0) return;
                if (vmInvokeDunder0(value, "__repr__", &strRes)) {
                    if (vm.exceptionRaised || vm.frameCount == 0) return;
                    if (IS_STRING(strRes)) {
                        printf("%s", AS_CSTRING(strRes));
                        break;
                    }
                    runtimeError("TypeError: __repr__ returned non-string");
                    return;
                }
                if (vm.exceptionRaised || vm.frameCount == 0) return;
                printf("<%s object at %p>", objStringChars(inst->klass->name), (void*)inst);
            }
            break;
        }
        case OBJ_BOUND_METHOD: {
            ObjBoundMethod* bm = AS_BOUND_METHOD(value);
            printf("<bound method %s of ", objStringChars(bm->method->function->name));
            printValue(bm->receiver);
            printf(">");
            break;
        }
        case OBJ_PROPERTY:
            printf("<property object>");
            break;
        case OBJ_REGEX_MATCH: {
            ObjRegexMatch* m = AS_REGEX_MATCH(value);
            int start = (m->groupCount > 0 && m->starts != NULL) ? m->starts[0] : 0;
            int end = (m->groupCount > 0 && m->ends != NULL) ? m->ends[0] : 0;
            const char* matchStr = (m->groupCount > 0 && m->groups && m->groups[0]) ? objStringChars(m->groups[0]) : "";
            printf("<re.Match object; span=(%d, %d), match='%s'>", start, end, matchStr);
            break;
        }
        case OBJ_ARG_PARSER: {
            ObjArgParser* p = AS_ARG_PARSER(value);
            printf("<ArgumentParser prog='%s'>", p->prog ? objStringChars(p->prog) : "");
            break;
        }
        case OBJ_MODULE: {
            ObjModule* mod = AS_MODULE(value);
            printf("<module '%s'>", objStringChars(mod->name));
            break;
        }
        case OBJ_TENSOR: {
            /* KI-4 (P2-11): print and str() share one renderer; the exact
               historical printObject format is preserved byte-for-byte. */
            char* ts = tensorToStringAlloc(AS_TENSOR(value));
            if (ts != NULL) {
                fputs(ts, stdout);
                free(ts);
            }
            break;
        }
        case OBJ_LAZY_MODULE:
            printf("<module '%s'>", objStringChars(AS_LAZY_MODULE(value)->name));
            break;
        case OBJ_TYPE_ALIAS:
            fputs(objStringChars(AS_TYPE_ALIAS(value)->name), stdout);
            break;
        case OBJ_SENTINEL:
            fputs(objStringChars(AS_SENTINEL(value)->name), stdout);
            break;
        case OBJ_ITERATOR: {
            ObjIterator* it = AS_ITERATOR(value);
            const char* name = it->kind == RUDY_ITER_ENUMERATE ? "enumerate" :
                               it->kind == RUDY_ITER_ZIP ? "zip" :
                               it->kind == RUDY_ITER_MAP ? "map" :
                               it->kind == RUDY_ITER_FILTER ? "filter" : "iterator";
            printf("<%s object at %p>", name, (void*)it);
            break;
        }
        case OBJ_GENERATOR: {
            ObjGenerator* gen = AS_GENERATOR(value);
            printf("<generator object %s at %p>", gen->closure->function->name ? objStringChars(gen->closure->function->name) : "gen", (void*)gen);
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
            printf("<record %s>", objStringChars(def->name));
            break;
        }
        case OBJ_RECORD: {
            ObjRecord* rec = AS_RECORD(value);
            printf("%s(", objStringChars(rec->def->name));
            for (int i = 0; i < rec->def->fieldCount; i++) {
                printf("%s=", objStringChars(rec->def->fieldNames[i]));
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
            printf("<enum %s>", objStringChars(e->name));
            break;
        }
        case OBJ_SUPERVISOR: {
            ObjSupervisor* sup = AS_SUPERVISOR(value);
            printf("<Supervisor strategy='%s' count=%d>", objStringChars(sup->strategy), sup->supervisedActors.count);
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
            printf("<FlutterEngine dir='%s' running=%s>", objStringChars(fe->projectDir), fe->isRunning ? "True" : "False");
            break;
        }
        case OBJ_WEBSOCKET_SERVER: {
            ObjWebSocketServer* ws = AS_WEBSOCKET_SERVER(value);
            printf("<WebSocketServer host='%s' port=%d running=%s>", objStringChars(ws->host), ws->port, ws->isRunning ? "True" : "False");
            break;
        }
        case OBJ_GUI_WINDOW: {
            ObjGuiWindow* win = AS_GUI_WINDOW(value);
            printf("<GuiWindow title='%s' size=%dx%d open=%s>", objStringChars(win->title), win->width, win->height, win->isOpen ? "True" : "False");
            break;
        }
        case OBJ_GGUF_MODEL: {
            ObjGGUFModel* gm = AS_GGUF_MODEL(value);
            printf("<GGUFModel path='%s' vocab=%llu tensors=%llu ctx=%llu>",
                   gm->path ? gm->path : "", (unsigned long long)gm->vocabSize,
                   (unsigned long long)gm->tensorCount, (unsigned long long)gm->contextLength);
            break;
        }
        case OBJ_LLAMA_MODEL: {
            ObjLlamaModel* lm = AS_LLAMA_MODEL(value);
            printf("<LlamaModel path='%s' vocab_size=%lld ctx=%lld layers=%lld>",
                   lm->path ? objStringChars(lm->path) : "", (long long)lm->vocabSize, (long long)lm->contextLength, (long long)lm->layerCount);
            break;
        }
        case OBJ_LLAMA_CONTEXT: {
            ObjLlamaContext* lc = AS_LLAMA_CONTEXT(value);
            printf("<LlamaContext ctx_size=%d batch=%d threads=%d>", lc->nCtx, lc->nBatch, lc->nThreads);
            break;
        }
    }
}

#define MAX_PRINT_DEPTH 64

char* objectToStringAlloc(Value value) {
    static int printDepth = 0;
    if (printDepth > MAX_PRINT_DEPTH) {
        char* str = (char*)malloc(16);
        if (str) strcpy(str, "[...]");
        return str;
    }
    switch (OBJ_TYPE(value)) {
        case OBJ_BYTES: {
            ObjBytes* b = AS_BYTES(value);
            int capacity = b->length * 4 + 4;
            char* str = (char*)malloc(capacity);
            int len = snprintf(str, capacity, "b'");
            for (int i = 0; i < b->length; i++) {
                uint8_t c = b->bytes[i];
                if (c >= 32 && c <= 126 && c != '\'' && c != '\\') {
                    len += snprintf(str + len, capacity - len, "%c", c);
                } else {
                    len += snprintf(str + len, capacity - len, "\\x%02x", c);
                }
            }
            snprintf(str + len, capacity - len, "'");
            return str;
        }
        case OBJ_BYTEARRAY: {
            ObjByteArray* b = AS_BYTEARRAY(value);
            int capacity = b->count * 4 + 14;
            char* str = (char*)malloc(capacity);
            int len = snprintf(str, capacity, "bytearray(b'");
            for (int i = 0; i < b->count; i++) {
                uint8_t c = b->bytes[i];
                if (c >= 32 && c <= 126 && c != '\'' && c != '\\') {
                    len += snprintf(str + len, capacity - len, "%c", c);
                } else {
                    len += snprintf(str + len, capacity - len, "\\x%02x", c);
                }
            }
            snprintf(str + len, capacity - len, "')");
            return str;
        }
        case OBJ_COMPLEX: {
            ObjComplex* c = AS_COMPLEX(value);
            char* str = (char*)malloc(64);
            if (c->real == 0.0) {
                snprintf(str, 64, "%gj", c->imag);
            } else {
                snprintf(str, 64, "(%g+%gj)", c->real, c->imag);
            }
            return str;
        }
        case OBJ_BIGINT: {
            return bigIntToString(AS_BIGINT(value), 10);
        }
        case OBJ_STRING: {
            ObjString* s = AS_STRING(value);
            char* str = (char*)malloc(s->length + 1);
            memcpy(str, objStringChars(s), s->length);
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

            printDepth++;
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
            printDepth--;
            sprintf(buffer + len, "]");
            return buffer;
        }
        case OBJ_TUPLE: {
            ObjTuple* tuple = AS_TUPLE(value);
            size_t cap = 64;
            char* buffer = (char*)malloc(cap);
            buffer[0] = '(';
            buffer[1] = '\0';
            size_t len = 1;

            printDepth++;
            for (int i = 0; i < tuple->items.count; i++) {
                char* elemStr = valueToStringAlloc(tuple->items.values[i]);
                bool isStr = IS_STRING(tuple->items.values[i]);
                size_t needed = len + strlen(elemStr) + (isStr ? 2 : 0) + 3;
                if (needed > cap) {
                    cap = needed * 2;
                    buffer = (char*)realloc(buffer, cap);
                }
                if (isStr) {
                    len += sprintf(buffer + len, "'%s'", elemStr);
                } else {
                    len += sprintf(buffer + len, "%s", elemStr);
                }
                if (i < tuple->items.count - 1) {
                    len += sprintf(buffer + len, ", ");
                } else if (tuple->items.count == 1) {
                    len += sprintf(buffer + len, ",");
                }
                free(elemStr);
            }
            printDepth--;
            sprintf(buffer + len, ")");
            return buffer;
        }
        case OBJ_SET: {
            ObjSet* set = AS_SET(value);
            size_t cap = 64;
            char* buffer = (char*)malloc(cap);
            buffer[0] = '{';
            buffer[1] = '\0';
            size_t len = 1;

            printDepth++;
            int printed = 0;
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                    char* elemStr = valueToStringAlloc(set->entries[i].key);
                    bool isStr = IS_STRING(set->entries[i].key);
                    size_t needed = len + strlen(elemStr) + (isStr ? 2 : 0) + 3;
                    if (needed > cap) {
                        cap = needed * 2;
                        buffer = (char*)realloc(buffer, cap);
                    }
                    if (isStr) {
                        len += sprintf(buffer + len, "'%s'", elemStr);
                    } else {
                        len += sprintf(buffer + len, "%s", elemStr);
                    }
                    printed++;
                    if (printed < set->count) {
                        len += sprintf(buffer + len, ", ");
                    }
                    free(elemStr);
                }
            }
            printDepth--;
            sprintf(buffer + len, "}");
            return buffer;
        }
        case OBJ_DICT: {
            ObjDict* dict = AS_DICT(value);
            if (dict->isPyHandle) {
                Value reprVal;
                if (dictGetByCString(dict, "__repr__", &reprVal) && IS_STRING(reprVal)) {
                    return _strdup(AS_CSTRING(reprVal));
                }
            }
            Value typeVal;
            if (dictGetByCString(dict, "_type", &typeVal) && IS_STRING(typeVal) && strcmp(AS_CSTRING(typeVal), "deque") == 0) {
                Value rbVal;
                if (dictGetByCString(dict, "_rb", &rbVal) && IS_RING_BUFFER(rbVal)) {
                    ObjRingBuffer* rb = AS_RING_BUFFER(rbVal);
                    size_t cap = 64;
                    char* buf = (char*)malloc(cap);
                    strcpy(buf, "deque([");
                    size_t len = 7;
                    for (int i = 0; i < rb->count; i++) {
                        char* el = valueToStringAlloc(rb->buffer[(rb->head + i) % rb->capacity]);
                        size_t elLen = el ? strlen(el) : 4;
                        bool isStr = IS_STRING(rb->buffer[(rb->head + i) % rb->capacity]);
                        size_t need = len + elLen + (isStr ? 2 : 0) + 4;
                        if (need > cap) {
                            cap = need * 2 + 32;
                            buf = (char*)realloc(buf, cap);
                        }
                        if (i > 0) len += sprintf(buf + len, ", ");
                        if (isStr) len += sprintf(buf + len, "'%s'", el ? el : "null");
                        else len += sprintf(buf + len, "%s", el ? el : "null");
                        if (el) free(el);
                    }
                    Value maxlenVal;
                    if (dictGetByCString(dict, "maxlen", &maxlenVal) && IS_INT(maxlenVal)) {
                        size_t need = len + 32;
                        if (need > cap) { cap = need + 32; buf = (char*)realloc(buf, cap); }
                        len += sprintf(buf + len, "], maxlen=%lld)", (long long)AS_INT(maxlenVal));
                    } else {
                        size_t need = len + 4;
                        if (need > cap) { cap = need + 16; buf = (char*)realloc(buf, cap); }
                        len += sprintf(buf + len, "])");
                    }
                    return buf;
                }
            }
            size_t cap = 64;
            char* buffer = (char*)malloc(cap);
            buffer[0] = '{';
            buffer[1] = '\0';
            size_t len = 1;
            int printed = 0;

            printDepth++;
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
            printDepth--;
            sprintf(buffer + len, "}");
            if (dict->isFrozen) {
                size_t used = strlen(buffer);
                char* wrapper = (char*)malloc(used + 13);
                if (!wrapper) { free(buffer); return NULL; }
                sprintf(wrapper, "frozendict(%s)", buffer);
                free(buffer);
                return wrapper;
            }
            return buffer;
        }
        case OBJ_FUNCTION:
        case OBJ_CLOSURE: {
            ObjFunction* func = OBJ_TYPE(value) == OBJ_FUNCTION ? AS_FUNCTION(value) : AS_CLOSURE(value)->function;
            const char* name = func->name ? objStringChars(func->name) : "script";
            char* buffer = (char*)malloc(strlen(name) + 32);
            sprintf(buffer, "<function %s>", name);
            return buffer;
        }
        case OBJ_NATIVE: {
            ObjNative* nat = AS_NATIVE(value);
            const char* name = nat->name ? objStringChars(nat->name) : "native";
            char* buffer = (char*)malloc(strlen(name) + 32);
            sprintf(buffer, "<built-in function %s>", name);
            return buffer;
        }
        case OBJ_CLASS: {
            ObjClass* k = AS_CLASS(value);
            char* buffer = (char*)malloc(k->name->length + 32);
            sprintf(buffer, "<class '%s'>", objStringChars(k->name));
            return buffer;
        }
        case OBJ_INSTANCE: {
            ObjInstance* inst = AS_INSTANCE(value);
            if (inst->klass && inst->klass->name && strcmp(objStringChars(inst->klass->name), "Namespace") == 0) {
                size_t cap = 128;
                char* buffer = (char*)malloc(cap);
                strcpy(buffer, "Namespace(");
                size_t len = 10;
                for (int i = 0; i < inst->fieldCount; i++) {
                    char* valStr = valueToStringAlloc(inst->fieldVals[i]);
                    size_t needed = len + inst->fieldKeys[i]->length + 1 + strlen(valStr) + 3;
                    if (needed > cap) {
                        cap = needed * 2;
                        buffer = (char*)realloc(buffer, cap);
                    }
                    len += sprintf(buffer + len, "%s=%s%s", objStringChars(inst->fieldKeys[i]), valStr, (i < inst->fieldCount - 1) ? ", " : "");
                    free(valStr);
                }
                strcat(buffer, ")");
                return buffer;
            }
            Value msgVal;
            if (tableGet(&inst->fields, copyString("message", 7), &msgVal) && IS_STRING(msgVal)) {
                return _strdup(AS_CSTRING(msgVal));
            }
            int framesBefore = vm.frameCount;
            Value strRes;
            if (vmInvokeDunder0(value, "__str__", &strRes)) {
                if (vm.exceptionRaised) return _strdup("");
                if (!IS_STRING(strRes)) {
                    runtimeError("TypeError: __str__ returned non-string");
                    return _strdup("");
                }
                return _strdup(AS_CSTRING(strRes));
            }
            if (vm.exceptionRaised || vm.frameCount < framesBefore) return _strdup("");
            if (vmInvokeDunder0(value, "__repr__", &strRes)) {
                if (vm.exceptionRaised) return _strdup("");
                if (!IS_STRING(strRes)) {
                    runtimeError("TypeError: __repr__ returned non-string");
                    return _strdup("");
                }
                return _strdup(AS_CSTRING(strRes));
            }
            if (vm.exceptionRaised || vm.frameCount < framesBefore) return _strdup("");
            char* buffer = (char*)malloc(inst->klass->name->length + 64);
            sprintf(buffer, "<%s object at %p>", objStringChars(inst->klass->name), (void*)inst);
            return buffer;
        }
        case OBJ_REGEX_MATCH: {
            ObjRegexMatch* m = AS_REGEX_MATCH(value);
            int start = (m->groupCount > 0 && m->starts != NULL) ? m->starts[0] : 0;
            int end = (m->groupCount > 0 && m->ends != NULL) ? m->ends[0] : 0;
            const char* matchStr = (m->groupCount > 0 && m->groups && m->groups[0]) ? objStringChars(m->groups[0]) : "";
            char* buffer = (char*)malloc(strlen(matchStr) + 128);
            sprintf(buffer, "<re.Match object; span=(%d, %d), match='%s'>", start, end, matchStr);
            return buffer;
        }
        case OBJ_ARG_PARSER: {
            ObjArgParser* p = AS_ARG_PARSER(value);
            size_t progLen = p->prog ? p->prog->length : 0;
            char* buffer = (char*)malloc(progLen + 32);
            sprintf(buffer, "<ArgumentParser prog='%s'>", p->prog ? objStringChars(p->prog) : "");
            return buffer;
        }
        case OBJ_MODULE: {
            ObjModule* m = AS_MODULE(value);
            char* buffer = (char*)malloc(m->name->length + 32);
            sprintf(buffer, "<module '%s'>", objStringChars(m->name));
            return buffer;
        }
        case OBJ_TENSOR: {
            /* KI-4 (P2-11): str() must agree with print() - same renderer. */
            return tensorToStringAlloc(AS_TENSOR(value));
        }
        case OBJ_LAZY_MODULE: {
            ObjString* name = AS_LAZY_MODULE(value)->name;
            char* buffer = (char*)malloc((size_t)name->length + 16);
            if (buffer) snprintf(buffer, (size_t)name->length + 16, "<module '%s'>", objStringChars(name));
            return buffer;
        }
        case OBJ_TYPE_ALIAS: {
            ObjString* name = AS_TYPE_ALIAS(value)->name;
            char* result = (char*)malloc((size_t)name->length + 1);
            if (result) memcpy(result, objStringChars(name), (size_t)name->length + 1);
            return result;
        }
        case OBJ_SENTINEL: {
            ObjString* name = AS_SENTINEL(value)->name;
            char* buffer = (char*)malloc((size_t)name->length + 1);
            if (buffer) memcpy(buffer, objStringChars(name), (size_t)name->length + 1);
            return buffer;
        }
        case OBJ_ITERATOR: {
            ObjIterator* it = AS_ITERATOR(value);
            const char* name = it->kind == RUDY_ITER_ENUMERATE ? "enumerate" :
                               it->kind == RUDY_ITER_ZIP ? "zip" :
                               it->kind == RUDY_ITER_MAP ? "map" :
                               it->kind == RUDY_ITER_FILTER ? "filter" : "iterator";
            char* buffer = (char*)malloc(128);
            if (buffer) snprintf(buffer, 128, "<%s object at %p>", name, (void*)it);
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
            sprintf(buffer, "<record %s>", objStringChars(def->name));
            return buffer;
        }
        case OBJ_RECORD: {
            ObjRecord* rec = AS_RECORD(value);
            size_t cap = rec->def->name->length + 32;
            char* buffer = (char*)malloc(cap);
            sprintf(buffer, "%s(", objStringChars(rec->def->name));
            size_t len = strlen(buffer);
            for (int i = 0; i < rec->def->fieldCount; i++) {
                char* fieldStr = valueToStringAlloc(rec->fields[i]);
                size_t needed = len + strlen(objStringChars(rec->def->fieldNames[i])) + strlen(fieldStr) + 8;
                if (needed >= cap) {
                    cap = needed * 2;
                    buffer = (char*)realloc(buffer, cap);
                }
                sprintf(buffer + len, "%s=%s%s", objStringChars(rec->def->fieldNames[i]), fieldStr, (i < rec->def->fieldCount - 1) ? ", " : "");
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
            sprintf(buffer, "<enum %s>", objStringChars(e->name));
            return buffer;
        }
        case OBJ_SUPERVISOR: {
            ObjSupervisor* sup = AS_SUPERVISOR(value);
            char* buffer = (char*)malloc(sup->strategy->length + 64);
            sprintf(buffer, "<Supervisor strategy='%s' count=%d>", objStringChars(sup->strategy), sup->supervisedActors.count);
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
            sprintf(buffer, "<FlutterEngine dir='%s' running=%s>", objStringChars(fe->projectDir), fe->isRunning ? "True" : "False");
            return buffer;
        }
        case OBJ_WEBSOCKET_SERVER: {
            ObjWebSocketServer* ws = AS_WEBSOCKET_SERVER(value);
            char* buffer = (char*)malloc(ws->host->length + 64);
            sprintf(buffer, "<WebSocketServer host='%s' port=%d running=%s>", objStringChars(ws->host), ws->port, ws->isRunning ? "True" : "False");
            return buffer;
        }
        case OBJ_GUI_WINDOW: {
            ObjGuiWindow* win = AS_GUI_WINDOW(value);
            char* buffer = (char*)malloc(win->title->length + 64);
            sprintf(buffer, "<GuiWindow title='%s' size=%dx%d open=%s>", objStringChars(win->title), win->width, win->height, win->isOpen ? "True" : "False");
            return buffer;
        }
        case OBJ_LLAMA_MODEL: {
            ObjLlamaModel* lm = AS_LLAMA_MODEL(value);
            const char* p = lm->path ? objStringChars(lm->path) : "";
            char* buffer = (char*)malloc(strlen(p) + 128);
            sprintf(buffer, "<LlamaModel path='%s' vocab_size=%lld ctx=%lld layers=%lld>",
                    p, (long long)lm->vocabSize, (long long)lm->contextLength, (long long)lm->layerCount);
            return buffer;
        }
        case OBJ_LLAMA_CONTEXT: {
            ObjLlamaContext* lc = AS_LLAMA_CONTEXT(value);
            char* buffer = (char*)malloc(128);
            sprintf(buffer, "<LlamaContext ctx_size=%d batch=%d threads=%d>", lc->nCtx, lc->nBatch, lc->nThreads);
            return buffer;
        }
        case OBJ_BOUND_METHOD: {
            ObjBoundMethod* bm = AS_BOUND_METHOD(value);
            const char* name = bm->method->function->name
                               ? objStringChars(bm->method->function->name)
                               : "?";
            char* buffer = (char*)malloc(strlen(name) + 32);
            sprintf(buffer, "<bound method %s>", name);
            return buffer;
        }
        case OBJ_PROPERTY: {
            char* buffer = (char*)malloc(32);
            sprintf(buffer, "<property object>");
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

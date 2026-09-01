#include "rudy/vm.h"
#include "rudy/builtin.h"
#include "rudy/compiler.h"
#include "rudy/memory.h"
#include "rudy/opcode.h"
#include "rudy/jit.h"
#include "rudy/js_engine.h"
#include "rudy/flutter_engine.h"
#include "rudy/autograd.h"
#include "rudy/nn.h"
#include <stdarg.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
// Helper: access the heap-allocated CRITICAL_SECTION via the void* field
#  define VM_GIL ((CRITICAL_SECTION*)vm.vmGIL)
#endif

VM vm;

static void resetStack(void) {
    vm.stackTop = vm.stack;
    vm.frameCount = 0;
    vm.openUpvalues = NULL;
    vm.tryHandlerCount = 0;
}

void raiseException(Value exceptionVal) {
    // M5: convert exception to string once for type-prefix matching
    char* errStr = valueToStringAlloc(exceptionVal);

    // Walk the try-handler stack from innermost to outermost
    while (vm.tryHandlerCount > 0) {
        TryHandler* handler = &vm.tryHandlers[vm.tryHandlerCount - 1];

        // If handler has a type filter, check if exception starts with "TypeName:"
        bool matches = true;
        if (handler->exType != NULL) {
            const char* typeName = handler->exType->chars;
            size_t typeLen = (size_t)handler->exType->length;
            // Match: exception string starts with "TypeName" or "TypeName:"
            matches = (strncmp(errStr, typeName, typeLen) == 0 &&
                       (errStr[typeLen] == ':' || errStr[typeLen] == '\0' || errStr[typeLen] == ' '));
        }

        vm.tryHandlerCount--;

        if (matches) {
            vm.frameCount = handler->frameIndex;
            vm.stackTop = handler->stackTop;
            CallFrame* frame = &vm.frames[vm.frameCount - 1];
            frame->ip = handler->catchIp;
            push(exceptionVal);
            free(errStr);
            return;
        }
        // Type didn't match — pop handler and try the next one
    }

    // No matching handler found — unhandled exception
    fprintf(stderr, "Unhandled Exception: %s\n", errStr);
    free(errStr);

    for (int i = vm.frameCount - 1; i >= 0; i--) {
        CallFrame* frame = &vm.frames[i];
        ObjFunction* function = frame->closure->function;
        size_t instruction = frame->ip - function->chunk.code - 1;
        int line = function->chunk.lines[instruction];
        fprintf(stderr, "  [line %d] in ", line);
        if (function->name == NULL) {
            fprintf(stderr, "script\n");
        } else {
            fprintf(stderr, "%s()\n", function->name->chars);
        }
    }
    resetStack();
}

void runtimeError(const char* format, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, format);
    vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);

    Value exVal = OBJ_VAL(copyString(buffer, (int)strlen(buffer)));
    raiseException(exVal);
}

void defineNative(const char* name, NativeFn function, int arity) {
    push(OBJ_VAL(copyString(name, (int)strlen(name))));
    push(OBJ_VAL(newNative(function, name, arity)));
    tableSet(&vm.globals, AS_STRING(vm.stack[0]), vm.stack[1]);
    vm.globalsVersion++;
    pop();
    pop();
}

void initVM(void) {
    resetStack();
    vm.objects = NULL;
    vm.bytesAllocated = 0;
    vm.nextGC = 1024 * 1024;
    vm.grayCount = 0;
    vm.grayCapacity = 0;
    vm.grayStack = NULL;
    vm.isRepl = false;
    vm.isProfiling = false;
    vm.peakAllocated = 0;
    vm.gcCollections = 0;
    vm.minorGCCollections = 0;
    vm.majorGCCollections = 0;
    vm.nurseryAllocated = 0;
    vm.nextMinorGC = 256 * 1024;
    /* BUG #2 (v7.2.1 follow-up): Reset the GC remembered set on every
     * initVM() so test runs and REPL reloads do not carry over stale
     * container pointers from a previous VM lifetime. */
    vm.rememberedSetCount = 0;
    memset(vm.rememberedSet, 0, sizeof(vm.rememberedSet));
    /* BUG #1 (v7.2.1 follow-up): Initialize the JIT exec-page tracker so
     * freeJit() releases only the pages allocated under this VM. */
    initJit();
    memset(vm.opcodeCounts, 0, sizeof(vm.opcodeCounts));

#ifdef _WIN32
    vm.vmGIL = malloc(sizeof(CRITICAL_SECTION)); // B3: heap-alloc GIL
    InitializeCriticalSection(VM_GIL);
    EnterCriticalSection(VM_GIL);  // main thread holds GIL initially
#endif

    initTable(&vm.globals);
    initTable(&vm.strings);
    initTable(&vm.modules);
    vm.globalsVersion = 1;

    vm.initString = NULL;
    vm.initString = copyString("__init__", 8);

    vm.lastGlobalName = NULL;
    vm.lastGlobalEntry = NULL;

    vm.lastGetPropClass = NULL;
    vm.lastGetPropName = NULL;
    vm.lastGetPropValue = NONE_VAL;
    memset(vm.picTable, 0, sizeof(vm.picTable));
    vm.picHead = 0;

    vm.nurseryCap = 1024 * 1024;
    vm.nurseryArena = (uint8_t*)malloc(vm.nurseryCap);
    vm.nurseryUsed = 0;

    initJsEngine();
    initFlutterBridge();

    registerBuiltins();
}

void freeVM(void) {
    freeJsEngine();
    freeFlutterBridge();
    freeTable(&vm.globals);
    freeTable(&vm.strings);
    freeTable(&vm.modules);
    vm.initString = NULL;
    freeObjects();
    if (vm.nurseryArena != NULL) {
        free(vm.nurseryArena);
        vm.nurseryArena = NULL;
    }
    /* BUG #1 (v7.2.1 follow-up): Release every executable page we ever
     * allocated. Must run AFTER freeObjects() so no live object holds a
     * pointer into JIT-emitted code. */
    freeJit();
#ifdef _WIN32
    LeaveCriticalSection(VM_GIL);
    DeleteCriticalSection(VM_GIL); // B3: cleanup GIL
    free(vm.vmGIL);
    vm.vmGIL = NULL;
#endif
}

void push(Value value) {
    *vm.stackTop = value;
    vm.stackTop++;
}

Value pop(void) {
    vm.stackTop--;
    return *vm.stackTop;
}

Value peek(int distance) {
    return vm.stackTop[-1 - distance];
}

bool vmCall(ObjClosure* closure, int argCount) {
    if (argCount != closure->function->arity) {
        runtimeError("Expected %d arguments but got %d.",
                     closure->function->arity, argCount);
        return false;
    }

    if (closure->function->isGenerator) {
        ObjGenerator* gen = newGenerator(closure);
        gen->slotCount = argCount + 1;
        gen->frameSlots = ALLOCATE(Value, gen->slotCount);
        for (int i = 0; i < gen->slotCount; i++) {
            gen->frameSlots[i] = vm.stackTop[-gen->slotCount + i];
        }
        vm.stackTop -= (argCount + 1);
        push(OBJ_VAL(gen));
        return true;
    }

    if (vm.frameCount == FRAMES_MAX) {
        runtimeError("Stack overflow (maximum recursion depth reached).");
        return false;
    }

    CallFrame* frame = &vm.frames[vm.frameCount++];
    frame->closure = closure;
    frame->ip = closure->function->chunk.code;
    frame->slots = vm.stackTop - argCount - 1;
    return true;
}

static bool callValue(Value callee, int argCount) {
    if (IS_OBJ(callee)) {
        switch (OBJ_TYPE(callee)) {
            case OBJ_BOUND_METHOD: {
                ObjBoundMethod* bound = AS_BOUND_METHOD(callee);
                vm.stackTop[-argCount - 1] = bound->receiver;
                return vmCall(bound->method, argCount);
            }
            case OBJ_CLASS: {
                ObjClass* klass = AS_CLASS(callee);
                vm.stackTop[-argCount - 1] = OBJ_VAL(newInstance(klass));

                if (klass->initializer != NULL) {
                    return vmCall(klass->initializer, argCount);
                }

                Value initializer;
                if (tableGet(&klass->methods, vm.initString, &initializer)) {
                    klass->initializer = AS_CLOSURE(initializer);
                    return vmCall(AS_CLOSURE(initializer), argCount);
                } else if (argCount != 0) {
                    runtimeError("Expected 0 arguments but got %d.", argCount);
                    return false;
                }
                return true;
            }
            case OBJ_CLOSURE:
                return vmCall(AS_CLOSURE(callee), argCount);
            case OBJ_RECORD_DEF: {
                ObjRecordDef* def = AS_RECORD_DEF(callee);
                if (argCount != def->fieldCount) {
                    runtimeError("Expected %d arguments for record '%s', got %d.",
                                 def->fieldCount, def->name->chars, argCount);
                    return false;
                }
                ObjRecord* rec = newRecord(def);
                for (int i = 0; i < def->fieldCount; i++) {
                    rec->fields[i] = vm.stackTop[-argCount + i];
                }
                vm.stackTop -= argCount + 1;
                push(OBJ_VAL(rec));
                return true;
            }
            case OBJ_NATIVE: {
                ObjNative* native = AS_NATIVE(callee);
                if (native->arity != -1 && argCount != native->arity) {
                    runtimeError("Expected %d arguments but got %d.", native->arity, argCount);
                    return false;
                }
                Value result = native->function(argCount, vm.stackTop - argCount);
                vm.stackTop -= argCount + 1;
                push(result);
                return true;
            }
            case OBJ_DICT: {
                ObjDict* d = AS_DICT(callee);
                Value typeVal;
                if (dictGetByCString(d, "type", &typeVal) && IS_STRING(typeVal)) {
                    Value result = nnForwardDict(d, argCount, vm.stackTop - argCount);
                    vm.stackTop -= argCount + 1;
                    push(result);
                    return true;
                }
                Value forwardVal;
                if (dictGetByCString(d, "forward", &forwardVal)) {
                    return callValue(forwardVal, argCount);
                }
                break;
            }
            case OBJ_INSTANCE: {
                ObjInstance* inst = AS_INSTANCE(callee);
                Value callMethod;
                if (tableGet(&inst->klass->methods, copyString("__call__", 8), &callMethod)) {
                    vm.stackTop[-argCount - 1] = callee;
                    return vmCall(AS_CLOSURE(callMethod), argCount);
                }
                if (tableGet(&inst->klass->methods, copyString("forward", 7), &callMethod)) {
                    vm.stackTop[-argCount - 1] = callee;
                    return vmCall(AS_CLOSURE(callMethod), argCount);
                }
                break;
            }
            default:
                break;
        }
    }

    runtimeError("Can only call functions and classes.");
    return false;
}

static bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount) {
    if (vm.lastGetPropClass == klass && vm.lastGetPropName == name && !IS_NONE(vm.lastGetPropValue)) {
        return vmCall(AS_CLOSURE(vm.lastGetPropValue), argCount);
    }

    Value method;
    ObjClass* currentClass = klass;
    while (currentClass != NULL) {
        if (tableGet(&currentClass->methods, name, &method)) {
            vm.lastGetPropClass = klass;
            vm.lastGetPropName = name;
            vm.lastGetPropValue = method;
            return vmCall(AS_CLOSURE(method), argCount);
        }
        currentClass = currentClass->superclass;
    }

    runtimeError("Undefined method '%s' on class '%s'.", name->chars, klass->name->chars);
    return false;
}

static bool invoke(ObjString* name, int argCount) {
    Value receiver = peek(argCount);

    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);

        Value value;
        if (tableGet(&instance->fields, name, &value)) {
            vm.stackTop[-argCount - 1] = value;
            return callValue(value, argCount);
        }

        return invokeFromClass(instance->klass, name, argCount);
    } else if (IS_MODULE(receiver)) {
        ObjModule* module = AS_MODULE(receiver);
        Value value;
        if (tableGet(&module->globals, name, &value)) {
            vm.stackTop[-argCount - 1] = value;
            return callValue(value, argCount);
        }
        runtimeError("Module '%s' has no function '%s'.", module->name->chars, name->chars);
        return false;
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        return invokeFromClass(klass, name, argCount);
    }

    Value result;
    if (callObjectMethod(receiver, name, argCount, vm.stackTop - argCount, &result)) {
        vm.stackTop -= argCount + 1;
        push(result);
        return true;
    }

    runtimeError("Object has no method '%s'.", name->chars);
    return false;
}

static bool bindMethod(ObjClass* klass, ObjString* name) {
    Value method;
    ObjClass* currentClass = klass;
    while (currentClass != NULL) {
        if (tableGet(&currentClass->methods, name, &method)) {
            ObjBoundMethod* bound = newBoundMethod(peek(0), AS_CLOSURE(method));
            pop();
            push(OBJ_VAL(bound));
            return true;
        }
        currentClass = currentClass->superclass;
    }

    runtimeError("Undefined property or method '%s'.", name->chars);
    return false;
}

static ObjUpvalue* captureUpvalue(Value* local) {
    ObjUpvalue* prevUpvalue = NULL;
    ObjUpvalue* upvalue = vm.openUpvalues;
    while (upvalue != NULL && upvalue->location > local) {
        prevUpvalue = upvalue;
        upvalue = upvalue->next;
    }

    if (upvalue != NULL && upvalue->location == local) {
        return upvalue;
    }

    ObjUpvalue* createdUpvalue = newUpvalue(local);
    createdUpvalue->next = upvalue;

    if (prevUpvalue == NULL) {
        vm.openUpvalues = createdUpvalue;
    } else {
        prevUpvalue->next = createdUpvalue;
    }

    return createdUpvalue;
}

static void closeUpvalues(Value* last) {
    while (vm.openUpvalues != NULL && vm.openUpvalues->location >= last) {
        ObjUpvalue* upvalue = vm.openUpvalues;
        upvalue->closed = *upvalue->location;
        upvalue->location = &upvalue->closed;
        vm.openUpvalues = upvalue->next;
    }
}

static void defineMethod(ObjString* name) {
    Value method = peek(0);
    ObjClass* klass = AS_CLASS(peek(1));
    tableSet(&klass->methods, name, method);
    if (name == vm.initString && IS_CLOSURE(method)) {
        klass->initializer = AS_CLOSURE(method);
    }
    pop();
}

InterpretResult run(void) {
    int targetFrameCount = vm.frameCount - 1;
    CallFrame* frame = &vm.frames[vm.frameCount - 1];

#define READ_BYTE() (*frame->ip++)
#define READ_SHORT() \
    (frame->ip += 2, (uint16_t)((frame->ip[-2] << 8) | frame->ip[-1]))
#define READ_CONSTANT() \
    (frame->closure->function->chunk.constants.values[READ_BYTE()])
#define READ_STRING() AS_STRING(READ_CONSTANT())

#define RUNTIME_ERROR(...) do { \
    runtimeError(__VA_ARGS__); \
    if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; \
    frame = &vm.frames[vm.frameCount - 1]; \
    goto loop_start; \
} while (0)

    for (;;) {
    loop_start: ;
        uint8_t instruction = READ_BYTE();
        if (vm.isProfiling) {
            vm.opcodeCounts[instruction]++;
        }
        switch (instruction) {
            case OP_CONSTANT: {
                *vm.stackTop++ = READ_CONSTANT();
                break;
            }
            case OP_NONE:  *vm.stackTop++ = NONE_VAL; break;
            case OP_TRUE:  *vm.stackTop++ = BOOL_VAL(true); break;
            case OP_FALSE: *vm.stackTop++ = BOOL_VAL(false); break;
            case OP_POP:   --vm.stackTop; break;
            case OP_DUP: {
                *vm.stackTop = *(vm.stackTop - 1);
                vm.stackTop++;
                break;
            }
            case OP_SWAP: {
                Value a = vm.stackTop[-1];
                vm.stackTop[-1] = vm.stackTop[-2];
                vm.stackTop[-2] = a;
                break;
            }

            case OP_GET_LOCAL: {
                uint8_t slot = READ_BYTE();
                *vm.stackTop++ = frame->slots[slot];
                break;
            }
            case OP_GET_LOCAL_0:
                *vm.stackTop++ = frame->slots[0];
                break;
            case OP_GET_LOCAL_1:
                *vm.stackTop++ = frame->slots[1];
                break;
            case OP_GET_LOCAL_2:
                *vm.stackTop++ = frame->slots[2];
                break;
            case OP_GET_LOCAL_3:
                *vm.stackTop++ = frame->slots[3];
                break;
            case OP_GET_LOCAL_4:
                *vm.stackTop++ = frame->slots[4];
                break;
            case OP_GET_LOCAL_5:
                *vm.stackTop++ = frame->slots[5];
                break;
            case OP_GET_LOCAL_6:
                *vm.stackTop++ = frame->slots[6];
                break;
            case OP_GET_LOCAL_7:
                *vm.stackTop++ = frame->slots[7];
                break;
            case OP_SET_LOCAL: {
                uint8_t slot = READ_BYTE();
                frame->slots[slot] = *(vm.stackTop - 1);
                break;
            }
            case OP_SET_LOCAL_0:
                frame->slots[0] = *(vm.stackTop - 1);
                break;
            case OP_SET_LOCAL_1:
                frame->slots[1] = *(vm.stackTop - 1);
                break;
            case OP_SET_LOCAL_2:
                frame->slots[2] = *(vm.stackTop - 1);
                break;
            case OP_SET_LOCAL_3:
                frame->slots[3] = *(vm.stackTop - 1);
                break;
            case OP_SET_LOCAL_4:
                frame->slots[4] = *(vm.stackTop - 1);
                break;
            case OP_SET_LOCAL_5:
                frame->slots[5] = *(vm.stackTop - 1);
                break;
            case OP_SET_LOCAL_6:
                frame->slots[6] = *(vm.stackTop - 1);
                break;
            case OP_SET_LOCAL_7:
                frame->slots[7] = *(vm.stackTop - 1);
                break;
            case OP_INCR_LOCAL: {
                uint8_t slot = READ_BYTE();
                if (IS_INT(frame->slots[slot])) {
                    frame->slots[slot].as.integer++;
                } else if (IS_NUMBER(frame->slots[slot])) {
                    frame->slots[slot].as.number += 1.0;
                }
                break;
            }
            case OP_DECR_LOCAL: {
                uint8_t slot = READ_BYTE();
                if (IS_INT(frame->slots[slot])) {
                    frame->slots[slot].as.integer--;
                } else if (IS_NUMBER(frame->slots[slot])) {
                    frame->slots[slot].as.number -= 1.0;
                }
                break;
            }
            case OP_GET_GLOBAL_SLOT: {
                uint8_t slot = READ_BYTE();
                push(vm.globalSlots[slot]);
                break;
            }
            case OP_SET_GLOBAL_SLOT: {
                uint8_t slot = READ_BYTE();
                vm.globalSlots[slot] = peek(0);
                break;
            }
            case OP_GET_GLOBAL: {
                ObjString* name = READ_STRING();
                if (name->cachedGlobalVersion == vm.globalsVersion && name->cachedGlobalEntry != NULL) {
                    Entry* entry = (Entry*)name->cachedGlobalEntry;
                    if (entry->key == name) {
                        *vm.stackTop++ = entry->value;
                        break;
                    }
                }
                Entry* entry = tableFindEntry(&vm.globals, name);
                if (entry == NULL || entry->key == NULL) {
                    runtimeError("Undefined variable '%s'.", name->chars);
                    return INTERPRET_RUNTIME_ERROR;
                }
                name->cachedGlobalEntry = entry;
                name->cachedGlobalVersion = vm.globalsVersion;
                *vm.stackTop++ = entry->value;
                break;
            }
            case OP_DEFINE_GLOBAL: {
                ObjString* name = READ_STRING();
                tableSet(&vm.globals, name, peek(0));
                vm.globalsVersion++;
                name->cachedGlobalEntry = tableFindEntry(&vm.globals, name);
                name->cachedGlobalVersion = vm.globalsVersion;
                pop();
                break;
            }
            case OP_SET_GLOBAL: {
                ObjString* name = READ_STRING();
                if (name->cachedGlobalVersion == vm.globalsVersion && name->cachedGlobalEntry != NULL) {
                    Entry* entry = (Entry*)name->cachedGlobalEntry;
                    if (entry->key == name) {
                        entry->value = *(vm.stackTop - 1);
                        break;
                    }
                }
                tableSet(&vm.globals, name, *(vm.stackTop - 1));
                vm.globalsVersion++;
                name->cachedGlobalEntry = tableFindEntry(&vm.globals, name);
                name->cachedGlobalVersion = vm.globalsVersion;
                break;
            }
            case OP_GET_UPVALUE: {
                uint8_t slot = READ_BYTE();
                push(*frame->closure->upvalues[slot]->location);
                break;
            }
            case OP_SET_UPVALUE: {
                uint8_t slot = READ_BYTE();
                *frame->closure->upvalues[slot]->location = peek(0);
                /* C-1: barrier — upvalue is a slot in a closure, may be young. */
                gcWriteBarrier((Obj*)frame->closure, peek(0));
                break;
            }

            case OP_EQUAL: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (a.type == b.type) {
                    if (a.type == VAL_INT) {
                        vm.stackTop--;
                        vm.stackTop[-1] = BOOL_VAL(a.as.integer == b.as.integer);
                        break;
                    }
                    if (a.type == VAL_BOOL) {
                        vm.stackTop--;
                        vm.stackTop[-1] = BOOL_VAL(a.as.boolean == b.as.boolean);
                        break;
                    }
                    if (a.type == VAL_NONE) {
                        vm.stackTop--;
                        vm.stackTop[-1] = BOOL_VAL(true);
                        break;
                    }
                }
                vm.stackTop--;
                vm.stackTop[-1] = BOOL_VAL(valuesEqual(a, b));
                break;
            }
            case OP_NOT_EQUAL: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (a.type == b.type) {
                    if (a.type == VAL_INT) {
                        vm.stackTop--;
                        vm.stackTop[-1] = BOOL_VAL(a.as.integer != b.as.integer);
                        break;
                    }
                    if (a.type == VAL_BOOL) {
                        vm.stackTop--;
                        vm.stackTop[-1] = BOOL_VAL(a.as.boolean != b.as.boolean);
                        break;
                    }
                    if (a.type == VAL_NONE) {
                        vm.stackTop--;
                        vm.stackTop[-1] = BOOL_VAL(false);
                        break;
                    }
                }
                vm.stackTop--;
                vm.stackTop[-1] = BOOL_VAL(!valuesEqual(a, b));
                break;
            }
            case OP_GREATER: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (a.type == VAL_INT && b.type == VAL_INT) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(a.as.integer > b.as.integer);
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(AS_NUMBER(a) > AS_NUMBER(b));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) > 0);
                } else {
                    RUNTIME_ERROR("'>' not supported.");
                }
                break;
            }
            case OP_GREATER_EQUAL: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (a.type == VAL_INT && b.type == VAL_INT) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(a.as.integer >= b.as.integer);
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(AS_NUMBER(a) >= AS_NUMBER(b));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) >= 0);
                } else {
                    RUNTIME_ERROR("'>=' not supported.");
                }
                break;
            }
            case OP_LESS: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (a.type == VAL_INT && b.type == VAL_INT) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(a.as.integer < b.as.integer);
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(AS_NUMBER(a) < AS_NUMBER(b));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) < 0);
                } else {
                    RUNTIME_ERROR("'<' not supported.");
                }
                break;
            }
            case OP_LESS_EQUAL: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (a.type == VAL_INT && b.type == VAL_INT) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(a.as.integer <= b.as.integer);
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(AS_NUMBER(a) <= AS_NUMBER(b));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) <= 0);
                } else {
                    RUNTIME_ERROR("'<=' not supported.");
                }
                break;
            }

            case OP_ADD: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];

                if (a.type == VAL_INT && b.type == VAL_INT) {
                    vm.stackTop--;
                    vm.stackTop[-1] = INT_VAL(a.as.integer + b.as.integer);
                    break;
                } else if (IS_INT(a) && IS_INT(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = INT_VAL(a.as.integer + b.as.integer);
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(a) + AS_NUMBER(b));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    ObjString* strA = AS_STRING(a);
                    ObjString* strB = AS_STRING(b);
                    int length = strA->length + strB->length;
                    char* chars = ALLOCATE(char, length + 1);
                    memcpy(chars, strA->chars, strA->length);
                    memcpy(chars + strA->length, strB->chars, strB->length);
                    chars[length] = '\0';
                    ObjString* result = takeDynamicString(chars, length);
                    vm.stackTop--;
                    vm.stackTop[-1] = OBJ_VAL(result);
                } else if (IS_STRING(a) && IS_INT(b)) {
                    ObjString* strA = AS_STRING(a);
                    char buf[32];
                    int bLen = fastIntToStr(AS_INT(b), buf);
                    int length = strA->length + bLen;
                    char* chars = ALLOCATE(char, length + 1);
                    memcpy(chars, strA->chars, strA->length);
                    memcpy(chars + strA->length, buf, bLen);
                    chars[length] = '\0';
                    ObjString* result = takeDynamicString(chars, length);
                    vm.stackTop--;
                    vm.stackTop[-1] = OBJ_VAL(result);
                } else if (IS_STRING(a)) {
                    char* strB = valueToStringAlloc(b);
                    int bLen = (int)strlen(strB);
                    ObjString* strA = AS_STRING(a);
                    int length = strA->length + bLen;
                    char* chars = ALLOCATE(char, length + 1);
                    memcpy(chars, strA->chars, strA->length);
                    memcpy(chars + strA->length, strB, bLen);
                    chars[length] = '\0';
                    free(strB);
                    ObjString* result = takeDynamicString(chars, length);
                    vm.stackTop--;
                    vm.stackTop[-1] = OBJ_VAL(result);
                } else if (IS_STRING(b)) {
                    char* strA = valueToStringAlloc(a);
                    int aLen = (int)strlen(strA);
                    ObjString* strB = AS_STRING(b);
                    int length = aLen + strB->length;
                    char* chars = ALLOCATE(char, length + 1);
                    memcpy(chars, strA, aLen);
                    memcpy(chars + aLen, strB->chars, strB->length);
                    chars[length] = '\0';
                    free(strA);
                    ObjString* result = takeDynamicString(chars, length);
                    vm.stackTop--;
                    vm.stackTop[-1] = OBJ_VAL(result);
                } else if (IS_LIST(a) && IS_LIST(b)) {
                    ObjList* listA = AS_LIST(a);
                    ObjList* listB = AS_LIST(b);
                    ObjList* res = newList();
                    push(OBJ_VAL(res));
                    for (int i = 0; i < listA->items.count; i++) listAppend(res, listA->items.values[i]);
                    for (int i = 0; i < listB->items.count; i++) listAppend(res, listB->items.values[i]);
                    pop();
                    vm.stackTop -= 2;
                    *vm.stackTop++ = OBJ_VAL(res);
                } else if (IS_TENSOR(a) && IS_TENSOR(b)) {
                    ObjTensor* res = autogradAdd(AS_TENSOR(a), AS_TENSOR(b));
                    if (res == NULL) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
                    ObjTensor* res = autogradScalarAdd(AS_TENSOR(a), AS_NUMBER(b), false);
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else if (IS_NUMBER(a) && IS_TENSOR(b)) {
                    ObjTensor* res = autogradScalarAdd(AS_TENSOR(b), AS_NUMBER(a), true);
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else {
                    RUNTIME_ERROR("Unsupported operand type(s) for +.");
                }
                break;
            }
            case OP_SUBTRACT: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (a.type == VAL_INT && b.type == VAL_INT) {
                    vm.stackTop--;
                    vm.stackTop[-1] = INT_VAL(a.as.integer - b.as.integer);
                    break;
                } else if (IS_INT(a) && IS_INT(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = INT_VAL(a.as.integer - b.as.integer);
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(a) - AS_NUMBER(b));
                } else if (IS_TENSOR(a) && IS_TENSOR(b)) {
                    ObjTensor* res = autogradSub(AS_TENSOR(a), AS_TENSOR(b));
                    if (res == NULL) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
                    ObjTensor* res = autogradScalarSub(AS_TENSOR(a), AS_NUMBER(b), false);
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else if (IS_NUMBER(a) && IS_TENSOR(b)) {
                    ObjTensor* res = autogradScalarSub(AS_TENSOR(b), AS_NUMBER(a), true);
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else {
                    RUNTIME_ERROR("Unsupported operand type(s) for -.");
                }
                break;
            }
            case OP_MULTIPLY: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = INT_VAL(a.as.integer * b.as.integer);
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    vm.stackTop--;
                    vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(a) * AS_NUMBER(b));
                } else if (IS_STRING(a) && IS_INT(b)) {
                    ObjString* s = AS_STRING(a);
                    int64_t count = AS_INT(b);
                    if (count <= 0) {
                        vm.stackTop[-2] = OBJ_VAL(copyString("", 0));
                        vm.stackTop--;
                    } else {
                        size_t totalLen = s->length * count;
                        char* buf = ALLOCATE(char, totalLen + 1);
                        for (int64_t i = 0; i < count; i++) memcpy(buf + (i * s->length), s->chars, s->length);
                        buf[totalLen] = '\0';
                        vm.stackTop[-2] = OBJ_VAL(takeString(buf, (int)totalLen));
                        vm.stackTop--;
                    }
                } else if (IS_TENSOR(a) && IS_TENSOR(b)) {
                    ObjTensor* res = autogradMul(AS_TENSOR(a), AS_TENSOR(b));
                    if (res == NULL) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
                    ObjTensor* res = autogradScalarMul(AS_TENSOR(a), AS_NUMBER(b));
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else if (IS_NUMBER(a) && IS_TENSOR(b)) {
                    ObjTensor* res = autogradScalarMul(AS_TENSOR(b), AS_NUMBER(a));
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else {
                    RUNTIME_ERROR("Unsupported operand type(s) for *.");
                }
                break;
            }
            case OP_DIVIDE: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    double numB = AS_NUMBER(b);
                    if (numB == 0.0) {
                        RUNTIME_ERROR("ZeroDivisionError: division by zero.");
                    }
                    vm.stackTop--;
                    vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(a) / numB);
                } else if (IS_TENSOR(a) && IS_TENSOR(b)) {
                    ObjTensor* res = autogradDiv(AS_TENSOR(a), AS_TENSOR(b));
                    if (res == NULL) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
                    ObjTensor* res = autogradScalarDiv(AS_TENSOR(a), AS_NUMBER(b), false);
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else if (IS_NUMBER(a) && IS_TENSOR(b)) {
                    ObjTensor* res = autogradScalarDiv(AS_TENSOR(b), AS_NUMBER(a), true);
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else {
                    RUNTIME_ERROR("Unsupported operand type(s) for /.");
                }
                break;
            }
            case OP_MODULO: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b)) {
                    int64_t intB = a.as.integer;
                    int64_t divB = b.as.integer;
                    if (divB == 0) {
                        RUNTIME_ERROR("ZeroDivisionError: modulo by zero.");
                    }
                    vm.stackTop--;
                    vm.stackTop[-1] = INT_VAL(intB % divB);
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    double numB = AS_NUMBER(b);
                    if (numB == 0.0) {
                        RUNTIME_ERROR("ZeroDivisionError: modulo by zero.");
                    }
                    vm.stackTop--;
                    vm.stackTop[-1] = FLOAT_VAL(fmod(AS_NUMBER(a), numB));
                } else {
                    RUNTIME_ERROR("Unsupported operand type(s) for %.");
                }
                break;
            }
            case OP_POWER: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b) && AS_INT(b) >= 0) {
                    int64_t base = AS_INT(a);
                    int64_t exp = AS_INT(b);
                    int64_t res = 1;
                    while (exp > 0) {
                        if (exp % 2 == 1) res *= base;
                        base *= base;
                        exp /= 2;
                    }
                    vm.stackTop[-2] = INT_VAL(res);
                    vm.stackTop--;
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    vm.stackTop[-2] = FLOAT_VAL(pow(AS_NUMBER(a), AS_NUMBER(b)));
                    vm.stackTop--;
                } else if (IS_TENSOR(a) && IS_NUMBER(b)) {
                    ObjTensor* res = autogradPow(AS_TENSOR(a), AS_NUMBER(b));
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else {
                    runtimeError("Unsupported operand type(s) for **.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_MATMUL: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if (IS_TENSOR(a) && IS_TENSOR(b)) {
                    ObjTensor* res = autogradMatMul(AS_TENSOR(a), AS_TENSOR(b));
                    if (res == NULL) return INTERPRET_RUNTIME_ERROR;
                    vm.stackTop[-2] = OBJ_VAL(res);
                    vm.stackTop--;
                } else {
                    runtimeError("Matrix multiplication '@' requires tensor operands.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_NOT:
                push(BOOL_VAL(!isTruthy(pop())));
                break;

            case OP_NEGATE: {
                Value val = peek(0);
                if (IS_INT(val)) {
                    pop();
                    push(INT_VAL(-AS_INT(val)));
                } else if (IS_FLOAT(val)) {
                    pop();
                    push(FLOAT_VAL(-AS_FLOAT(val)));
                } else if (IS_TENSOR(val)) {
                    pop();
                    push(OBJ_VAL(autogradNeg(AS_TENSOR(val))));
                } else {
                    runtimeError("Operand must be a number or tensor.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_JUMP: {
                uint16_t offset = READ_SHORT();
                frame->ip += offset;
                break;
            }
            case OP_JUMP_IF_FALSE: {
                uint16_t offset = READ_SHORT();
                Value top = vm.stackTop[-1];
                if (top.type == VAL_BOOL ? !top.as.boolean : !isTruthy(top)) {
                    frame->ip += offset;
                }
                break;
            }
            case OP_JUMP_IF_TRUE: {
                uint16_t offset = READ_SHORT();
                Value top = vm.stackTop[-1];
                if (top.type == VAL_BOOL ? top.as.boolean : isTruthy(top)) {
                    frame->ip += offset;
                }
                break;
            }
            case OP_LOOP: {
                uint16_t offset = READ_SHORT();
                frame->ip -= offset;
                break;
            }
            case OP_FOR_RANGE_NEXT: {
                uint8_t varSlot = READ_BYTE();
                uint8_t stopSlot = READ_BYTE();
                uint16_t offset = READ_SHORT();
                if (frame->slots[varSlot].as.integer >= frame->slots[stopSlot].as.integer) {
                    frame->ip += offset;
                }
                break;
            }
            case OP_INCR_LOOP: {
                uint8_t varSlot = READ_BYTE();
                uint16_t offset = READ_SHORT();
                frame->slots[varSlot].as.integer++;
                frame->ip -= offset;
                break;
            }

            case OP_CALL: {
                int argCount = READ_BYTE();
                Value callee = vm.stackTop[-argCount - 1];
                if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_CLOSURE) {
                    ObjClosure* cl = AS_CLOSURE(callee);
                    if (argCount == cl->function->arity && !cl->function->isGenerator && vm.frameCount < FRAMES_MAX) {
                        frame = &vm.frames[vm.frameCount++];
                        frame->closure = cl;
                        frame->ip = cl->function->chunk.code;
                        frame->slots = vm.stackTop - argCount - 1;
                        break;
                    }
                }
                if (!callValue(callee, argCount)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CALL_0: {
                Value callee = vm.stackTop[-1];
                if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_CLOSURE) {
                    ObjClosure* cl = AS_CLOSURE(callee);
                    if (cl->function->arity == 0 && !cl->function->isGenerator && vm.frameCount < FRAMES_MAX) {
                        frame = &vm.frames[vm.frameCount++];
                        frame->closure = cl;
                        frame->ip = cl->function->chunk.code;
                        frame->slots = vm.stackTop - 1;
                        break;
                    }
                }
                if (!callValue(callee, 0)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CALL_1: {
                Value callee = vm.stackTop[-2];
                if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_CLOSURE) {
                    ObjClosure* cl = AS_CLOSURE(callee);
                    if (cl->function->arity == 1 && !cl->function->isGenerator && vm.frameCount < FRAMES_MAX) {
                        frame = &vm.frames[vm.frameCount++];
                        frame->closure = cl;
                        frame->ip = cl->function->chunk.code;
                        frame->slots = vm.stackTop - 2;
                        break;
                    }
                }
                if (!callValue(callee, 1)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CALL_2: {
                Value callee = vm.stackTop[-3];
                if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_CLOSURE) {
                    ObjClosure* cl = AS_CLOSURE(callee);
                    if (cl->function->arity == 2 && !cl->function->isGenerator && vm.frameCount < FRAMES_MAX) {
                        frame = &vm.frames[vm.frameCount++];
                        frame->closure = cl;
                        frame->ip = cl->function->chunk.code;
                        frame->slots = vm.stackTop - 3;
                        break;
                    }
                }
                if (!callValue(callee, 2)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CLOSURE: {
                ObjFunction* function = AS_FUNCTION(READ_CONSTANT());
                ObjClosure* closure = newClosure(function);
                push(OBJ_VAL(closure));

                for (int i = 0; i < closure->upvalueCount; i++) {
                    uint8_t isLocal = READ_BYTE();
                    uint8_t index = READ_BYTE();
                    if (isLocal) {
                        closure->upvalues[i] = captureUpvalue(frame->slots + index);
                    } else {
                        closure->upvalues[i] = frame->closure->upvalues[index];
                    }
                }
                break;
            }
            case OP_CLOSE_UPVALUE:
                closeUpvalues(vm.stackTop - 1);
                pop();
                break;
            case OP_RETURN: {
                Value result = *(--vm.stackTop);
                if (vm.openUpvalues != NULL) {
                    closeUpvalues(frame->slots);
                }
                if (frame->closure->function->isGenerator) {
                    if (IS_GENERATOR(frame->slots[0])) {
                        AS_GENERATOR(frame->slots[0])->isCompleted = true;
                    }
                    vm.frameCount--;
                    vm.stackTop = frame->slots;
                    *vm.stackTop++ = result;
                    return INTERPRET_OK;
                }

                vm.frameCount--;
                if (vm.frameCount <= targetFrameCount) {
                    vm.stackTop = frame->slots;
                    *vm.stackTop++ = result;
                    return INTERPRET_OK;
                }

                vm.stackTop = frame->slots;
                *vm.stackTop++ = result;
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_YIELD: {
                Value yieldVal = pop();
                Value genReceiver = frame->slots[0];
                if (IS_GENERATOR(genReceiver)) {
                    ObjGenerator* gen = AS_GENERATOR(genReceiver);
                    gen->ipOffset = (int)(frame->ip - frame->closure->function->chunk.code);
                    int currentSlots = (int)(vm.stackTop - frame->slots);
                    if (currentSlots > gen->slotCount) {
                        gen->frameSlots = GROW_ARRAY(Value, gen->frameSlots, gen->slotCount, currentSlots);
                        gen->slotCount = currentSlots;
                    }
                    for (int i = 0; i < currentSlots; i++) {
                        gen->frameSlots[i] = frame->slots[i];
                    }
                }

                closeUpvalues(frame->slots);
                vm.frameCount--;
                vm.stackTop = frame->slots;
                push(yieldVal);
                return INTERPRET_OK;
            }
            case OP_AWAIT: {
                Value target = peek(0);
                if (IS_CLOSURE(target)) {
                    ObjClosure* cl = AS_CLOSURE(target);
                    if (cl->function->arity == 0) {
                        if (!vmCall(cl, 0)) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                    }
                } else if (IS_TASK(target)) {
                    pop();
                    ObjTask* t = AS_TASK(target);
                    push(t->result);
                }
                break;
            }
            case OP_SUB_INT_1:
                if (vm.stackTop[-1].type == VAL_INT) {
                    vm.stackTop[-1].as.integer--;
                } else {
                    vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(vm.stackTop[-1]) - 1.0);
                }
                break;
            case OP_SUB_INT_2:
                if (vm.stackTop[-1].type == VAL_INT) {
                    vm.stackTop[-1].as.integer -= 2;
                } else {
                    vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(vm.stackTop[-1]) - 2.0);
                }
                break;
            case OP_ADD_INT_1:
                if (vm.stackTop[-1].type == VAL_INT) {
                    vm.stackTop[-1].as.integer++;
                } else {
                    vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(vm.stackTop[-1]) + 1.0);
                }
                break;
            case OP_LESS_INT_2:
                if (vm.stackTop[-1].type == VAL_INT) {
                    vm.stackTop[-1] = BOOL_VAL(vm.stackTop[-1].as.integer < 2);
                } else {
                    vm.stackTop[-1] = BOOL_VAL(AS_NUMBER(vm.stackTop[-1]) < 2.0);
                }
                break;

            case OP_CLASS:
                push(OBJ_VAL(newClass(READ_STRING())));
                break;
            case OP_INHERIT: {
                Value superclass = peek(1);
                if (!IS_CLASS(superclass)) {
                    runtimeError("Superclass must be a class.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                ObjClass* subclass = AS_CLASS(peek(0));
                subclass->superclass = AS_CLASS(superclass);
                tableAddAll(&AS_CLASS(superclass)->methods, &subclass->methods);
                pop(); // Subclass
                break;
            }
            case OP_METHOD:
                defineMethod(READ_STRING());
                break;

            case OP_GET_PROPERTY: {
                Value receiver = peek(0);
                ObjString* name = READ_STRING();

                if (IS_INSTANCE(receiver)) {
                    ObjInstance* instance = AS_INSTANCE(receiver);

                    // Fast Path 0: Direct Instance Field Inline Cache
                    if (instance->lastFieldName == name) {
                        pop();
                        push(instance->lastFieldValue);
                        break;
                    }

                    // Fast Path: Check instance fields first
                    if (instance->fields.count > 0) {
                        Value value;
                        if (tableGet(&instance->fields, name, &value)) {
                            instance->lastFieldName = name;
                            instance->lastFieldValue = value;
                            pop();
                            push(value);
                            break;
                        }
                    }

                    // Fast Path 1: Monomorphic Inline Cache (MIC) hit
                    if (vm.lastGetPropClass == instance->klass && vm.lastGetPropName == name) {
                        Value cachedMethod;
                        if (tableGet(&instance->klass->methods, name, &cachedMethod)) {
                            pop();
                            ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(cachedMethod));
                            push(OBJ_VAL(bound));
                            break;
                        }
                    }

                    // Fast Path 2: Polymorphic Inline Cache (PIC) 4-shape check
                    bool picHit = false;
                    for (int pi = 0; pi < PIC_CAPACITY; pi++) {
                        if (vm.picTable[pi].klass == instance->klass && vm.picTable[pi].name == name) {
                            pop();
                            ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(vm.picTable[pi].value));
                            push(OBJ_VAL(bound));
                            picHit = true;
                            break;
                        }
                    }
                    if (picHit) break;

                    Value value;
                    if (tableGet(&instance->klass->methods, name, &value)) {
                        vm.lastGetPropClass = instance->klass;
                        vm.lastGetPropName = name;
                        vm.lastGetPropValue = value;
                        vm.picTable[vm.picHead].klass = instance->klass;
                        vm.picTable[vm.picHead].name = name;
                        vm.picTable[vm.picHead].value = value;
                        vm.picHead = (vm.picHead + 1) % PIC_CAPACITY;

                        pop();
                        ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(value));
                        push(OBJ_VAL(bound));
                        break;
                    }

                    runtimeError("Undefined property '%s'.", name->chars);
                    return INTERPRET_RUNTIME_ERROR;
                } else if (IS_RECORD(receiver)) {
                    ObjRecord* rec = AS_RECORD(receiver);
                    bool found = false;
                    for (int i = 0; i < rec->def->fieldCount; i++) {
                        if (rec->def->fieldNames[i] == name) {
                            pop();
                            push(rec->fields[i]);
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                    runtimeError("Record '%s' has no field '%s'.", rec->def->name->chars, name->chars);
                    return INTERPRET_RUNTIME_ERROR;
                } else if (IS_ENUM(receiver)) {
                    ObjEnum* e = AS_ENUM(receiver);
                    Value val;
                    if (tableGet(&e->values, name, &val)) {
                        pop();
                        push(val);
                        break;
                    }
                    runtimeError("Enum '%s' has no member '%s'.", e->name->chars, name->chars);
                    return INTERPRET_RUNTIME_ERROR;
                } else if (IS_MODULE(receiver)) {
                    ObjModule* mod = AS_MODULE(receiver);
                    Value value;
                    if (tableGet(&mod->globals, name, &value)) {
                        pop();
                        push(value);
                        break;
                    }
                    runtimeError("Module '%s' has no attribute '%s'.", mod->name->chars, name->chars);
                    return INTERPRET_RUNTIME_ERROR;
                }

                Value result;
                if (!callObjectMethod(receiver, name, 0, NULL, &result)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                pop();
                push(result);
                break;
            }
            case OP_SET_PROPERTY: {
                if (IS_INSTANCE(peek(1))) {
                    ObjInstance* instance = AS_INSTANCE(peek(1));
                    ObjString* name = READ_STRING();
                    Value value = peek(0);
                    tableSet(&instance->fields, name, value);
                    instance->lastFieldName = name;
                    instance->lastFieldValue = value;
                    if (IS_OBJ(value)) gcWriteBarrier((Obj*)instance, value);
                    pop();
                    pop();
                    push(value);
                    break;
                } else if (IS_RECORD(peek(1))) {
                    ObjRecord* rec = AS_RECORD(peek(1));
                    ObjString* name = READ_STRING();
                    bool found = false;
                    for (int i = 0; i < rec->def->fieldCount; i++) {
                        if (rec->def->fieldNames[i] == name) {
                            rec->fields[i] = peek(0);
                            gcWriteBarrier((Obj*)rec, peek(0));
                            Value value = pop();
                            pop();
                            push(value);
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                    runtimeError("Record '%s' has no field '%s'.", rec->def->name->chars, name->chars);
                    return INTERPRET_RUNTIME_ERROR;
                } else if (IS_MODULE(peek(1))) {
                    ObjModule* mod = AS_MODULE(peek(1));
                    tableSet(&mod->globals, READ_STRING(), peek(0));
                    gcWriteBarrier((Obj*)mod, peek(0));
                    Value value = pop();
                    pop();
                    push(value);
                    break;
                }

                runtimeError("Only instances, records, and modules have fields.");
                return INTERPRET_RUNTIME_ERROR;
            }
            case OP_GET_SUPER: {
                ObjString* name = READ_STRING();
                ObjClass* superclass = AS_CLASS(pop());
                if (!bindMethod(superclass, name)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_INVOKE: {
                ObjString* method = READ_STRING();
                int argCount = READ_BYTE();
                if (!invoke(method, argCount)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_SUPER_INVOKE: {
                ObjString* method = READ_STRING();
                int argCount = READ_BYTE();
                ObjClass* superclass = AS_CLASS(pop());
                if (!invokeFromClass(superclass, method, argCount)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }

            case OP_TRY: {
                uint16_t offset = READ_SHORT();
                uint8_t typeIdx = READ_BYTE(); // M5: type constant index (0xFF = catch-all)
                if (vm.tryHandlerCount == TRY_HANDLERS_MAX) {
                    runtimeError("Too many nested try blocks.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                TryHandler* handler = &vm.tryHandlers[vm.tryHandlerCount++];
                handler->frameIndex = vm.frameCount;
                handler->catchIp = frame->ip + offset;
                handler->stackTop = vm.stackTop;
                // M5: resolve type name from constant pool, or NULL for catch-all
                if (typeIdx != 0xFF) {
                    Value typeVal = frame->closure->function->chunk.constants.values[typeIdx];
                    handler->exType = IS_STRING(typeVal) ? AS_STRING(typeVal) : NULL;
                } else {
                    handler->exType = NULL;
                }
                break;
            }
            case OP_POP_TRY: {
                if (vm.tryHandlerCount > 0) vm.tryHandlerCount--;
                break;
            }
            case OP_RAISE: {
                Value exVal = pop();
                raiseException(exVal);
                if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }

            case OP_BUILD_LIST: {
                int count = READ_BYTE();
                ObjList* list = newList();
                push(OBJ_VAL(list));

                for (int i = count; i > 0; i--) {
                    listAppend(list, peek(i));
                }

                Value listVal = pop();
                vm.stackTop -= count;
                push(listVal);
                break;
            }
            case OP_BUILD_DICT: {
                int count = READ_BYTE();
                ObjDict* dict = newDict();
                push(OBJ_VAL(dict));

                for (int i = count; i > 0; i--) {
                    Value k = peek(i * 2);
                    Value v = peek(i * 2 - 1);
                    dictSet(dict, k, v);
                }

                Value dictVal = pop();
                vm.stackTop -= count * 2;
                push(dictVal);
                break;
            }

            case OP_GET_INDEX: {
                Value indexVal = vm.stackTop[-1];
                Value receiver = vm.stackTop[-2];

                if (receiver.type == VAL_OBJ && indexVal.type == VAL_INT) {
                    Obj* obj = receiver.as.obj;
                    if (obj != NULL && obj->type == OBJ_LIST) {
                        ObjList* list = (ObjList*)obj;
                        int64_t idx = indexVal.as.integer;
                        if ((uint64_t)idx < (uint64_t)list->items.count) {
                            vm.stackTop[-2] = list->items.values[idx];
                            vm.stackTop--;
                            break;
                        }
                    }
                } else if (IS_DICT(receiver)) {
                    ObjDict* dict = AS_DICT(receiver);
                    Value outVal;
                    if (dictGet(dict, indexVal, &outVal)) {
                        vm.stackTop[-2] = outVal;
                        vm.stackTop--;
                        break;
                    }
                }

                pop(); pop();
                push(receiver);

                if (IS_LIST(receiver)) {
                    if (!IS_NUMBER(indexVal)) {
                        runtimeError("List indices must be integers.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    ObjList* list = AS_LIST(receiver);
                    int64_t idx = (int64_t)AS_NUMBER(indexVal);
                    if (idx < 0) idx += list->items.count;

                    if (idx < 0 || idx >= list->items.count) {
                        runtimeError("IndexError: list index out of range (index: %lld, size: %d).",
                                     (long long)idx, list->items.count);
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    *(vm.stackTop - 1) = list->items.values[idx];
                } else if (IS_STRING(receiver)) {
                    if (!IS_NUMBER(indexVal)) {
                        runtimeError("String indices must be integers.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    ObjString* str = AS_STRING(receiver);
                    int64_t idx = (int64_t)AS_NUMBER(indexVal);
                    if (idx < 0) idx += str->length;

                    if (idx < 0 || idx >= str->length) {
                        runtimeError("IndexError: string index out of range.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    *(vm.stackTop - 1) = OBJ_VAL(copyString(&str->chars[idx], 1));
                } else if (IS_DICT(receiver)) {
                    ObjDict* dict = AS_DICT(receiver);
                    Value outVal;
                    // M3 fix: dict[INT] returns the Nth key — enables `for k in mydict:`
                    // Non-integer indices still perform normal key lookup.
                    if (IS_NUMBER(indexVal)) {
                        int64_t nth = (int64_t)AS_NUMBER(indexVal);
                        int64_t pos = 0;
                        bool found = false;
                        for (int di = 0; di < dict->capacity; di++) {
                            if (!IS_NONE(dict->entries[di].key)) {
                                if (pos == nth) {
                                    *(vm.stackTop - 1) = dict->entries[di].key;
                                    found = true;
                                    break;
                                }
                                pos++;
                            }
                        }
                        if (!found) {
                            runtimeError("IndexError: dict index %lld out of range.", (long long)nth);
                            return INTERPRET_RUNTIME_ERROR;
                        }
                    } else if (!dictGet(dict, indexVal, &outVal)) {
                        char* kStr = valueToStringAlloc(indexVal);
                        runtimeError("KeyError: '%s'.", kStr);
                        free(kStr);
                        return INTERPRET_RUNTIME_ERROR;
                    } else {
                        *(vm.stackTop - 1) = outVal;
                    }
                } else if (IS_TENSOR(receiver)) {
                    ObjTensor* t = AS_TENSOR(receiver);
                    if (!IS_NUMBER(indexVal)) {
                        runtimeError("Tensor indices must be integers.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    int64_t idx = (int64_t)AS_NUMBER(indexVal);
                    if (t->ndim == 2) {
                        int64_t rows = t->shape[0];
                        int64_t cols = t->shape[1];
                        if (idx < 0) idx += rows;
                        if (idx < 0 || idx >= rows) {
                            runtimeError("IndexError: tensor row index %lld out of range [0, %lld).",
                                         (long long)idx, (long long)rows);
                            return INTERPRET_RUNTIME_ERROR;
                        }
                        int64_t rowShape[] = {cols};
                        ObjTensor* rowT = newTensor(1, rowShape);
                        memcpy(rowT->data, t->data + (idx * cols), sizeof(double) * (size_t)cols);
                        rowT->requiresGrad = t->requiresGrad;
                        *(vm.stackTop - 1) = OBJ_VAL(rowT);
                    } else {
                        if (idx < 0) idx += t->totalElements;
                        if (idx < 0 || idx >= t->totalElements) {
                            runtimeError("IndexError: tensor index out of bounds.");
                            return INTERPRET_RUNTIME_ERROR;
                        }
                        *(vm.stackTop - 1) = FLOAT_VAL(t->data[idx]);
                    }
                } else {
                    runtimeError("Object is not subscriptable.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_SET_INDEX: {
                Value value = vm.stackTop[-1];
                Value indexVal = vm.stackTop[-2];
                Value receiver = vm.stackTop[-3];

                if (receiver.type == VAL_OBJ && indexVal.type == VAL_INT) {
                    Obj* obj = receiver.as.obj;
                    if (obj != NULL && obj->type == OBJ_LIST) {
                        ObjList* list = (ObjList*)obj;
                        int64_t idx = indexVal.as.integer;
                        if ((uint64_t)idx < (uint64_t)list->items.count) {
                            list->items.values[idx] = value;
                            if (value.type == VAL_OBJ) gcWriteBarrier((Obj*)list, value);
                            vm.stackTop -= 2;
                            vm.stackTop[-1] = value;
                            break;
                        }
                    }
                } else if (IS_DICT(receiver)) {
                    ObjDict* dict = AS_DICT(receiver);
                    dictSet(dict, indexVal, value);
                    vm.stackTop -= 2;
                    vm.stackTop[-1] = value;
                    break;
                }

                pop(); pop(); pop();
                push(value);
                push(receiver);

                if (IS_LIST(receiver)) {
                    if (!IS_NUMBER(indexVal)) {
                        runtimeError("List indices must be integers.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    ObjList* list = AS_LIST(receiver);
                    int64_t idx = (int64_t)AS_NUMBER(indexVal);
                    if (idx < 0) idx += list->items.count;

                    if (idx < 0 || idx >= list->items.count) {
                        runtimeError("IndexError: list assignment index out of range.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    list->items.values[idx] = value;
                    gcWriteBarrier((Obj*)list, value);
                } else if (IS_DICT(receiver)) {
                    ObjDict* dict = AS_DICT(receiver);
                    dictSet(dict, indexVal, value);
                } else if (IS_TENSOR(receiver)) {
                    ObjTensor* t = AS_TENSOR(receiver);
                    if (!IS_NUMBER(indexVal)) {
                        runtimeError("Tensor indices must be integers.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    if (!IS_NUMBER(value)) {
                        runtimeError("Only numbers can be assigned to tensor elements.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    int64_t idx = (int64_t)AS_NUMBER(indexVal);
                    if (idx < 0) idx += t->totalElements;
                    if (idx < 0 || idx >= t->totalElements) {
                        runtimeError("IndexError: tensor index %lld out of range [0, %lld).",
                                     (long long)idx, (long long)t->totalElements);
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    t->data[idx] = AS_NUMBER(value);
                } else {
                    runtimeError("Object does not support item assignment.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                /* v7.2.4 (C-2): drop the receiver. The value, just
                 * below it, is now the stack top. */
                (void)pop();
                break;
            }

            case OP_SLICE: {
                Value stopVal = pop();
                Value startVal = pop();
                Value receiver = pop();

                if (IS_LIST(receiver)) {
                    ObjList* list = AS_LIST(receiver);
                    int count = list->items.count;
                    int start = IS_NONE(startVal) ? 0 : (int)AS_INT(startVal);
                    int stop = IS_NONE(stopVal) ? count : (int)AS_INT(stopVal);

                    if (start < 0) start += count;
                    if (stop < 0) stop += count;
                    if (start < 0) start = 0;
                    if (stop > count) stop = count;
                    if (start > stop) start = stop;

                    ObjList* result = newList();
                    push(OBJ_VAL(result));
                    for (int i = start; i < stop; i++) {
                        listAppend(result, list->items.values[i]);
                    }
                } else if (IS_STRING(receiver)) {
                    ObjString* str = AS_STRING(receiver);
                    int length = str->length;
                    int start = IS_NONE(startVal) ? 0 : (int)AS_INT(startVal);
                    int stop = IS_NONE(stopVal) ? length : (int)AS_INT(stopVal);

                    if (start < 0) start += length;
                    if (stop < 0) stop += length;
                    if (start < 0) start = 0;
                    if (stop > length) stop = length;
                    if (start > stop) start = stop;

                    push(OBJ_VAL(copyString(str->chars + start, stop - start)));
                } else {
                    runtimeError("Object is not sliceable.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_UNPACK: {
                uint8_t count = READ_BYTE();
                Value val = pop();
                if (!IS_LIST(val)) {
                    RUNTIME_ERROR("TypeError: cannot unpack non-iterable object.");
                }
                ObjList* list = AS_LIST(val);
                if (list->items.count < count) {
                    RUNTIME_ERROR("ValueError: not enough values to unpack (expected %d, got %d).", (int)count, list->items.count);
                }
                for (int i = (int)count - 1; i >= 0; i--) {
                    push(list->items.values[i]);
                }
                break;
            }

            case OP_CALL_METHOD: {
                ObjString* name = READ_STRING();
                int argCount = READ_BYTE();
                Value receiver = vm.stackTop[-argCount - 1];

                // Fast-path: list.append(x)
                if (IS_LIST(receiver) && argCount == 1 && name->length == 6 && memcmp(name->chars, "append", 6) == 0) {
                    listAppend(AS_LIST(receiver), vm.stackTop[-1]);
                    vm.stackTop -= 2;
                    *vm.stackTop++ = NONE_VAL;
                    break;
                }
                // Fast-path: list.len() / string.len()
                if (argCount == 0 && name->length == 3 && memcmp(name->chars, "len", 3) == 0) {
                    if (IS_LIST(receiver)) {
                        vm.stackTop[-1] = INT_VAL(AS_LIST(receiver)->items.count);
                        break;
                    } else if (IS_STRING(receiver)) {
                        vm.stackTop[-1] = INT_VAL(AS_STRING(receiver)->length);
                        break;
                    }
                }

                Value result;
                if (!callObjectMethod(receiver, name, argCount, vm.stackTop - argCount, &result)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                vm.stackTop -= argCount + 1;
                push(result);
                break;
            }

            // B6 fix: OP_GET_ATTR was declared in opcode.h but had no VM handler.
            // Emit a clear runtime error rather than silently falling through.
            case OP_GET_ATTR: {
                ObjString* attrName = READ_STRING();
                Value receiver = peek(0);
                // Delegate to callObjectMethod with 0 args (getter semantics)
                Value result;
                if (callObjectMethod(receiver, attrName, 0, vm.stackTop, &result)) {
                    pop(); // receiver
                    push(result);
                } else if (IS_INSTANCE(receiver)) {
                    ObjInstance* inst = AS_INSTANCE(receiver);
                    if (!tableGet(&inst->fields, attrName, &result)) {
                        RUNTIME_ERROR("AttributeError: '%s' object has no attribute '%s'.",
                                      inst->klass->name->chars, attrName->chars);
                    }
                    pop();
                    push(result);
                } else {
                    RUNTIME_ERROR("AttributeError: object has no attribute '%s'.", attrName->chars);
                }
                break;
            }

            case OP_IN: {
                Value container = pop();
                Value item = pop();

                if (IS_LIST(container)) {
                    ObjList* list = AS_LIST(container);
                    bool found = false;
                    for (int i = 0; i < list->items.count; i++) {
                        if (valuesEqual(list->items.values[i], item)) {
                            found = true;
                            break;
                        }
                    }
                    push(BOOL_VAL(found));
                } else if (IS_STRING(container) && IS_STRING(item)) {
                    ObjString* c = AS_STRING(container);
                    ObjString* it = AS_STRING(item);
                    push(BOOL_VAL(strstr(c->chars, it->chars) != NULL));
                } else if (IS_DICT(container)) {
                    ObjDict* dict = AS_DICT(container);
                    Value dummy;
                    push(BOOL_VAL(dictGet(dict, item, &dummy)));
                } else {
                    runtimeError("'in' operator not supported for this type.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_PRINT: {
                Value val = pop();
                // M6: support __str__ dunder protocol on class instances
                if (IS_INSTANCE(val)) {
                    ObjInstance* inst = AS_INSTANCE(val);
                    ObjString* strName = copyString("__str__", 7);
                    Value strMethod;
                    ObjClass* klass = inst->klass;
                    bool printed = false;
                    while (klass != NULL) {
                        if (tableGet(&klass->methods, strName, &strMethod)) {
                            Value result;
                            if (callObjectMethod(val, strName, 0, NULL, &result)) {
                                printValue(result);
                                printed = true;
                            }
                            break;
                        }
                        klass = klass->superclass;
                    }
                    if (!printed) printValue(val);
                } else {
                    printValue(val);
                }
                printf("\n");
                break;
            }

            case OP_IMPORT: {
                ObjString* modName = READ_STRING();

                // 1. Check if standard module in vm.modules
                Value modVal;
                if (tableGet(&vm.modules, modName, &modVal)) {
                    tableSet(&vm.globals, modName, modVal);
                    break;
                }

                // 2. Load file
                char filename[256];
                snprintf(filename, sizeof(filename), "%s.rdy", modName->chars);

                FILE* f = fopen(filename, "rb");
                if (f == NULL) {
                    snprintf(filename, sizeof(filename), "%s.py", modName->chars);
                    f = fopen(filename, "rb");
                }

                if (f == NULL) {
                    runtimeError("ModuleNotFoundError: No module named '%s'.", modName->chars);
                    return INTERPRET_RUNTIME_ERROR;
                }

                fseek(f, 0L, SEEK_END);
                size_t fileSize = ftell(f);
                rewind(f);

                char* source = ALLOCATE(char, fileSize + 1);
                size_t bytesRead = fread(source, sizeof(char), fileSize, f);
                source[bytesRead] = '\0';
                fclose(f);

                ObjFunction* modFunc = compile(source);
                FREE_ARRAY(char, source, fileSize + 1);

                if (modFunc == NULL) {
                    return INTERPRET_COMPILE_ERROR;
                }

                push(OBJ_VAL(modFunc));
                ObjClosure* modClosure = newClosure(modFunc);
                pop();
                push(OBJ_VAL(modClosure));
                vmCall(modClosure, 0);
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }

            case OP_IMPORT_FROM: {
                uint8_t modConst = READ_BYTE();
                uint8_t symConst = READ_BYTE();
                uint8_t aliasConst = READ_BYTE();

                ObjString* modName = AS_STRING(frame->closure->function->chunk.constants.values[modConst]);
                ObjString* symName = AS_STRING(frame->closure->function->chunk.constants.values[symConst]);
                ObjString* aliasName = AS_STRING(frame->closure->function->chunk.constants.values[aliasConst]);

                Value modVal;
                if (!tableGet(&vm.modules, modName, &modVal)) {
                    char filename[256];
                    snprintf(filename, sizeof(filename), "%s.rdy", modName->chars);
                    FILE* f = fopen(filename, "rb");
                    if (f == NULL) {
                        snprintf(filename, sizeof(filename), "%s.py", modName->chars);
                        f = fopen(filename, "rb");
                    }

                    if (f == NULL) {
                        RUNTIME_ERROR("ModuleNotFoundError: No module named '%s'.", modName->chars);
                    }

                    fseek(f, 0L, SEEK_END);
                    size_t fileSize = ftell(f);
                    rewind(f);

                    char* source = ALLOCATE(char, fileSize + 1);
                    size_t readCount = fread(source, sizeof(char), fileSize, f);
                    source[readCount] = '\0';
                    fclose(f);

                    ObjFunction* modFunc = compile(source);
                    FREE_ARRAY(char, source, fileSize + 1);
                    if (modFunc == NULL) return INTERPRET_COMPILE_ERROR;

                    push(OBJ_VAL(modFunc));
                    ObjClosure* modClosure = newClosure(modFunc);
                    pop();

                    ObjModule* newMod = newModule(modName);
                    push(OBJ_VAL(newMod));
                    tableSet(&vm.modules, modName, OBJ_VAL(newMod));

                    push(OBJ_VAL(modClosure));
                    vmCall(modClosure, 0);
                    frame = &vm.frames[vm.frameCount - 1];
                    modVal = OBJ_VAL(newMod);
                }

                ObjModule* module = AS_MODULE(modVal);
                Value symVal;
                if (!tableGet(&module->globals, symName, &symVal)) {
                    if (!tableGet(&vm.globals, symName, &symVal)) {
                        RUNTIME_ERROR("Module '%s' does not export symbol '%s'.", modName->chars, symName->chars);
                    }
                }

                tableSet(&vm.globals, aliasName, symVal);
                break;
            }

            case OP_RECORD_DEF: {
                ObjString* name = READ_STRING();
                uint8_t fieldCount = READ_BYTE();
                ObjString** fieldNames = NULL;
                if (fieldCount > 0) {
                    fieldNames = ALLOCATE(ObjString*, fieldCount);
                    for (int i = 0; i < fieldCount; i++) {
                        fieldNames[i] = READ_STRING();
                    }
                }
                ObjRecordDef* def = newRecordDef(name, fieldCount, fieldNames);
                push(OBJ_VAL(def));
                break;
            }

            case OP_SAFE_GET_PROPERTY: {
                Value receiver = peek(0);
                ObjString* name = READ_STRING();
                if (IS_NONE(receiver)) {
                    break;
                }
                if (IS_INSTANCE(receiver)) {
                    ObjInstance* instance = AS_INSTANCE(receiver);
                    Value value;
                    if (tableGet(&instance->fields, name, &value)) {
                        pop();
                        push(value);
                        break;
                    }
                    if (!bindMethod(instance->klass, name)) {
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    break;
                } else if (IS_RECORD(receiver)) {
                    ObjRecord* rec = AS_RECORD(receiver);
                    bool found = false;
                    for (int i = 0; i < rec->def->fieldCount; i++) {
                        if (rec->def->fieldNames[i] == name) {
                            pop();
                            push(rec->fields[i]);
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                    pop();
                    push(NONE_VAL);
                    break;
                } else if (IS_ENUM(receiver)) {
                    ObjEnum* e = AS_ENUM(receiver);
                    Value val;
                    if (tableGet(&e->values, name, &val)) {
                        pop();
                        push(val);
                        break;
                    }
                    pop();
                    push(NONE_VAL);
                    break;
                } else if (IS_MODULE(receiver)) {
                    ObjModule* mod = AS_MODULE(receiver);
                    Value value;
                    if (tableGet(&mod->globals, name, &value)) {
                        pop();
                        push(value);
                        break;
                    }
                    pop();
                    push(NONE_VAL);
                    break;
                }
                Value result;
                if (callObjectMethod(receiver, name, 0, NULL, &result)) {
                    pop();
                    push(result);
                    break;
                }
                pop();
                push(NONE_VAL);
                break;
            }

            case OP_ENUM_DEF: {
                ObjString* name = READ_STRING();
                uint8_t count = READ_BYTE();
                ObjEnum* e = newEnum(name);
                for (int i = 0; i < count; i++) {
                    ObjString* member = READ_STRING();
                    tableSet(&e->values, member, INT_VAL(i));
                }
                push(OBJ_VAL(e));
                break;
            }
        }
    }

#undef READ_BYTE
#undef READ_SHORT
#undef READ_CONSTANT
#undef READ_STRING
}

InterpretResult interpret(const char* source) {
    ObjFunction* function = compile(source);
    if (function == NULL) return INTERPRET_COMPILE_ERROR;

    push(OBJ_VAL(function));
    ObjClosure* closure = newClosure(function);
    pop();
    push(OBJ_VAL(closure));
    vmCall(closure, 0);

    return run();
}

void printProfileSummary(void) {
    printf("\n=============================== RUDY PROFILER SUMMARY ===============================\n");
    printf("%-20s %-15s\n", "Opcode", "Executions");
    printf("--------------------------------------------------------------------------------------\n");

    uint64_t totalOpcodes = 0;
    for (int i = 0; i < 256; i++) {
        totalOpcodes += vm.opcodeCounts[i];
    }

    // M1 fix: array indices must match OpCode enum values exactly.
    // Enum order from opcode.h:
    static const char* opcodeNames[] = {
        /* 0 */ "OP_CONSTANT", "OP_NONE", "OP_TRUE", "OP_FALSE", "OP_POP", "OP_DUP", "OP_SWAP",
        /* 7 */ "OP_GET_LOCAL", "OP_SET_LOCAL", "OP_INCR_LOCAL", "OP_DECR_LOCAL",
        /* 11 */ "OP_GET_GLOBAL", "OP_SET_GLOBAL", "OP_GET_GLOBAL_SLOT", "OP_SET_GLOBAL_SLOT",
        /* 15 */ "OP_DEFINE_GLOBAL", "OP_GET_UPVALUE", "OP_SET_UPVALUE",
        /* 18 */ "OP_EQUAL", "OP_NOT_EQUAL", "OP_GREATER",
        /* 21 */ "OP_GREATER_EQUAL", "OP_LESS", "OP_LESS_EQUAL",
        /* 24 */ "OP_ADD", "OP_SUBTRACT", "OP_MULTIPLY", "OP_DIVIDE",
        /* 28 */ "OP_MODULO", "OP_POWER", "OP_MATMUL",
        /* 31 */ "OP_NOT", "OP_NEGATE",
        /* 33 */ "OP_JUMP", "OP_JUMP_IF_FALSE", "OP_JUMP_IF_TRUE", "OP_LOOP",
        /* 37 */ "OP_CALL", "OP_CLOSURE", "OP_CLOSE_UPVALUE", "OP_RETURN", "OP_YIELD",
        /* 42 */ "OP_BUILD_LIST", "OP_BUILD_DICT", "OP_GET_INDEX", "OP_SET_INDEX",
        /* 46 */ "OP_SLICE", "OP_UNPACK",
        /* 48 */ "OP_CLASS", "OP_INHERIT", "OP_METHOD", "OP_GET_PROPERTY",
        /* 52 */ "OP_SET_PROPERTY", "OP_GET_SUPER", "OP_INVOKE", "OP_SUPER_INVOKE",
        /* 56 */ "OP_GET_ATTR", "OP_CALL_METHOD",
        /* 58 */ "OP_TRY", "OP_POP_TRY", "OP_RAISE",
        /* 61 */ "OP_IN", "OP_PRINT", "OP_IMPORT", "OP_IMPORT_FROM",
        /* 65 */ "OP_RECORD_DEF", "OP_SAFE_GET_PROPERTY", "OP_ENUM_DEF"
    };

    for (size_t i = 0; i < sizeof(opcodeNames)/sizeof(opcodeNames[0]); i++) {
        if (vm.opcodeCounts[i] > 0) {
            double pct = (double)vm.opcodeCounts[i] * 100.0 / (totalOpcodes > 0 ? totalOpcodes : 1);
            printf("%-20s %-15llu (%.2f%%)\n", opcodeNames[i], (unsigned long long)vm.opcodeCounts[i], pct);
        }
    }

    printf("--------------------------------------------------------------------------------------\n");
    printf("Total Bytecode Instructions Executed: %llu\n", (unsigned long long)totalOpcodes);
    printf("Current Memory Allocated:             %zu bytes\n", vm.bytesAllocated);
    printf("Peak Memory Allocated:                %zu bytes\n", vm.peakAllocated);
    printf("Garbage Collections Performed:        %d (Minor Gen0: %d, Major Gen1: %d)\n",
           vm.gcCollections, vm.minorGCCollections, vm.majorGCCollections);
    printf("======================================================================================\n\n");
}

Value vmInvokeCallable(Value callee, int argCount, Value* args) {
    if (IS_NATIVE(callee)) {
        NativeFn native = AS_NATIVE(callee)->function;
        push(callee);
        for (int i = 0; i < argCount; i++) {
            push(args[i]);
        }
        Value result = native(argCount, vm.stackTop - argCount);
        vm.stackTop -= (argCount + 1);
        return result;
    }
    if (IS_CLOSURE(callee) || IS_FUNCTION(callee)) {
        ObjClosure* closure = IS_CLOSURE(callee) ? AS_CLOSURE(callee) : newClosure(AS_FUNCTION(callee));
        int arity = closure->function->arity;
        int passCount = (argCount > arity && arity >= 0) ? arity : argCount;
        push(OBJ_VAL(closure));
        for (int i = 0; i < passCount; i++) {
            push(args[i]);
        }
        for (int i = passCount; i < arity; i++) {
            push(NONE_VAL);
        }
        int effectiveArgs = (arity >= 0) ? arity : passCount;
        if (!vmCall(closure, effectiveArgs)) {
            return NONE_VAL;
        }
        if (run() != INTERPRET_OK) {
            return NONE_VAL;
        }
        return pop();
    }
    if (IS_BOUND_METHOD(callee)) {
        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);
        int arity = bound->method->function->arity;
        int passCount = (argCount > arity && arity >= 0) ? arity : argCount;
        push(bound->receiver);
        for (int i = 0; i < passCount; i++) {
            push(args[i]);
        }
        for (int i = passCount; i < arity; i++) {
            push(NONE_VAL);
        }
        int effectiveArgs = (arity >= 0) ? arity : passCount;
        if (!vmCall(bound->method, effectiveArgs)) {
            return NONE_VAL;
        }
        if (run() != INTERPRET_OK) {
            return NONE_VAL;
        }
        return pop();
    }
    runtimeError("Value is not a callable function.");
    return NONE_VAL;
}

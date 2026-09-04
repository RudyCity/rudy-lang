#include "rudy/vm_internal.h"

VM vm;

void resetStack(void) {
    vm.stackTop = vm.stack;
    vm.frameCount = 0;
    vm.openUpvalues = NULL;
    vm.tryHandlerCount = 0;
    memset(vm.frames, 0, sizeof(vm.frames));
}

void raiseException(Value exceptionVal) {
    // M5: convert exception to string once for type-prefix matching
    char* errStr = valueToStringAlloc(exceptionVal);

    // Walk the try-handler stack from innermost to outermost
    while (vm.tryHandlerCount > 0) {
        TryHandler* handler = &vm.tryHandlers[vm.tryHandlerCount - 1];

        // If handler has a type filter, check if exception matches type or class
        bool matches = true;
        if (handler->exType != NULL) {
            matches = false;
            const char* p = handler->exType->chars;
            while (*p) {
                const char* nextPipe = strchr(p, '|');
                size_t segLen = nextPipe ? (size_t)(nextPipe - p) : strlen(p);
                if (IS_INSTANCE(exceptionVal)) {
                    for (ObjClass* k = AS_INSTANCE(exceptionVal)->klass; k != NULL; k = k->superclass) {
                        if (strncmp(k->name->chars, p, segLen) == 0 && k->name->chars[segLen] == '\0') {
                            matches = true;
                            break;
                        }
                    }
                    if (matches) break;
                }
                if ((segLen == 9 && strncmp(p, "Exception", 9) == 0) ||
                    (segLen == 13 && strncmp(p, "BaseException", 13) == 0) ||
                    (strncmp(errStr, p, segLen) == 0 &&
                     (errStr[segLen] == ':' || errStr[segLen] == '\0' || errStr[segLen] == ' '))) {
                    matches = true;
                    break;
                }
                if (!nextPipe) break;
                p = nextPipe + 1;
            }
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
        int line = (instruction < (size_t)function->chunk.count) ? function->chunk.lines[instruction] : 0;
        fprintf(stderr, "  [line %d] in ", line);
        if (function->name == NULL) {
            fprintf(stderr, "script\n");
        } else {
            fprintf(stderr, "%s()\n", function->name->chars);
        }
    }

    if (IS_INSTANCE(exceptionVal)) {
        ObjInstance* inst = AS_INSTANCE(exceptionVal);
        Value causeVal;
        ObjString* causeKey = copyString("__cause__", 9);
        if (tableGet(&inst->fields, causeKey, &causeVal)) {
            char* causeStr = valueToStringAlloc(causeVal);
            if (causeStr) {
                fprintf(stderr, "\nThe above exception was the direct cause of the following exception:\n  [Cause] %s\n", causeStr);
                free(causeStr);
            }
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

    for (int i = 0; i < 256; i++) {
        char c = (char)i;
        vm.asciiChars[i] = copyString(&c, 1);
        ((Obj*)vm.asciiChars[i])->generation = 1; // Immortal ASCII singletons
    }
    for (int i = 0; i < 256; i++) {
        char buf[8];
        int len = snprintf(buf, sizeof(buf), "%d", i);
        vm.smallIntStrs[i] = copyString(buf, len);
        ((Obj*)vm.smallIntStrs[i])->generation = 1; // Immortal small integer strings
    }
    vm.nurseryAllocated = 0;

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
    validateObjects("in freeVM start");
    freeJsEngine();
    freeFlutterBridge();
    validateObjects("in freeVM before freeTable");
    freeTable(&vm.globals);
    freeTable(&vm.strings);
    freeTable(&vm.modules);
    validateObjects("in freeVM after freeTable");
    vm.initString = NULL;
    for (int i = 0; i < 256; i++) {
        vm.asciiChars[i] = NULL;
        vm.smallIntStrs[i] = NULL;
    }
    validateObjects("in freeVM before freeObjects");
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

    // Designated initializers ensure array indices match OpCode enum values exactly.
    static const char* opcodeNames[256] = {
        [OP_CONSTANT] = "OP_CONSTANT",
        [OP_NONE] = "OP_NONE",
        [OP_TRUE] = "OP_TRUE",
        [OP_FALSE] = "OP_FALSE",
        [OP_POP] = "OP_POP",
        [OP_DUP] = "OP_DUP",
        [OP_SWAP] = "OP_SWAP",
        [OP_DUP_UNDER] = "OP_DUP_UNDER",
        [OP_DUP2] = "OP_DUP2",
        [OP_GET_LOCAL] = "OP_GET_LOCAL",
        [OP_GET_LOCAL_0] = "OP_GET_LOCAL_0",
        [OP_GET_LOCAL_1] = "OP_GET_LOCAL_1",
        [OP_GET_LOCAL_2] = "OP_GET_LOCAL_2",
        [OP_GET_LOCAL_3] = "OP_GET_LOCAL_3",
        [OP_GET_LOCAL_4] = "OP_GET_LOCAL_4",
        [OP_GET_LOCAL_5] = "OP_GET_LOCAL_5",
        [OP_GET_LOCAL_6] = "OP_GET_LOCAL_6",
        [OP_GET_LOCAL_7] = "OP_GET_LOCAL_7",
        [OP_SET_LOCAL] = "OP_SET_LOCAL",
        [OP_SET_LOCAL_0] = "OP_SET_LOCAL_0",
        [OP_SET_LOCAL_1] = "OP_SET_LOCAL_1",
        [OP_SET_LOCAL_2] = "OP_SET_LOCAL_2",
        [OP_SET_LOCAL_3] = "OP_SET_LOCAL_3",
        [OP_SET_LOCAL_4] = "OP_SET_LOCAL_4",
        [OP_SET_LOCAL_5] = "OP_SET_LOCAL_5",
        [OP_SET_LOCAL_6] = "OP_SET_LOCAL_6",
        [OP_SET_LOCAL_7] = "OP_SET_LOCAL_7",
        [OP_SET_LOCAL_POP] = "OP_SET_LOCAL_POP",
        [OP_INCR_LOCAL] = "OP_INCR_LOCAL",
        [OP_DECR_LOCAL] = "OP_DECR_LOCAL",
        [OP_GET_GLOBAL] = "OP_GET_GLOBAL",
        [OP_SET_GLOBAL] = "OP_SET_GLOBAL",
        [OP_GET_GLOBAL_SLOT] = "OP_GET_GLOBAL_SLOT",
        [OP_SET_GLOBAL_SLOT] = "OP_SET_GLOBAL_SLOT",
        [OP_DEFINE_GLOBAL] = "OP_DEFINE_GLOBAL",
        [OP_GET_UPVALUE] = "OP_GET_UPVALUE",
        [OP_SET_UPVALUE] = "OP_SET_UPVALUE",
        [OP_EQUAL] = "OP_EQUAL",
        [OP_NOT_EQUAL] = "OP_NOT_EQUAL",
        [OP_GREATER] = "OP_GREATER",
        [OP_GREATER_EQUAL] = "OP_GREATER_EQUAL",
        [OP_LESS] = "OP_LESS",
        [OP_LESS_EQUAL] = "OP_LESS_EQUAL",
        [OP_ADD] = "OP_ADD",
        [OP_SUBTRACT] = "OP_SUBTRACT",
        [OP_MULTIPLY] = "OP_MULTIPLY",
        [OP_DIVIDE] = "OP_DIVIDE",
        [OP_FLOOR_DIVIDE] = "OP_FLOOR_DIVIDE",
        [OP_MODULO] = "OP_MODULO",
        [OP_POWER] = "OP_POWER",
        [OP_MATMUL] = "OP_MATMUL",
        [OP_BIT_AND] = "OP_BIT_AND",
        [OP_BIT_OR] = "OP_BIT_OR",
        [OP_BIT_XOR] = "OP_BIT_XOR",
        [OP_BIT_NOT] = "OP_BIT_NOT",
        [OP_SHIFT_LEFT] = "OP_SHIFT_LEFT",
        [OP_SHIFT_RIGHT] = "OP_SHIFT_RIGHT",
        [OP_NOT] = "OP_NOT",
        [OP_NEGATE] = "OP_NEGATE",
        [OP_JUMP] = "OP_JUMP",
        [OP_JUMP_IF_FALSE] = "OP_JUMP_IF_FALSE",
        [OP_POP_JUMP_IF_FALSE] = "OP_POP_JUMP_IF_FALSE",
        [OP_JUMP_IF_TRUE] = "OP_JUMP_IF_TRUE",
        [OP_LOOP] = "OP_LOOP",
        [OP_FOR_RANGE_NEXT] = "OP_FOR_RANGE_NEXT",
        [OP_INCR_LOOP] = "OP_INCR_LOOP",
        [OP_CALL] = "OP_CALL",
        [OP_CALL_VARARGS] = "OP_CALL_VARARGS",
        [OP_CALL_KW] = "OP_CALL_KW",
        [OP_CLOSURE] = "OP_CLOSURE",
        [OP_CLOSE_UPVALUE] = "OP_CLOSE_UPVALUE",
        [OP_RETURN] = "OP_RETURN",
        [OP_YIELD] = "OP_YIELD",
        [OP_AWAIT] = "OP_AWAIT",
        [OP_BUILD_LIST] = "OP_BUILD_LIST",
        [OP_BUILD_DICT] = "OP_BUILD_DICT",
        [OP_BUILD_SET] = "OP_BUILD_SET",
        [OP_GET_INDEX] = "OP_GET_INDEX",
        [OP_SET_INDEX] = "OP_SET_INDEX",
        [OP_SET_INDEX_POP] = "OP_SET_INDEX_POP",
        [OP_DELETE_INDEX] = "OP_DELETE_INDEX",
        [OP_SLICE] = "OP_SLICE",
        [OP_UNPACK] = "OP_UNPACK",
        [OP_UNPACK_EX] = "OP_UNPACK_EX",
        [OP_CLASS] = "OP_CLASS",
        [OP_INHERIT] = "OP_INHERIT",
        [OP_METHOD] = "OP_METHOD",
        [OP_GET_PROPERTY] = "OP_GET_PROPERTY",
        [OP_SET_PROPERTY] = "OP_SET_PROPERTY",
        [OP_DELETE_PROPERTY] = "OP_DELETE_PROPERTY",
        [OP_GET_SUPER] = "OP_GET_SUPER",
        [OP_INVOKE] = "OP_INVOKE",
        [OP_INVOKE_KW] = "OP_INVOKE_KW",
        [OP_INVOKE_VARARGS] = "OP_INVOKE_VARARGS",
        [OP_SUPER_INVOKE] = "OP_SUPER_INVOKE",
        [OP_GET_ATTR] = "OP_GET_ATTR",
        [OP_CALL_METHOD] = "OP_CALL_METHOD",
        [OP_TRY] = "OP_TRY",
        [OP_POP_TRY] = "OP_POP_TRY",
        [OP_RAISE] = "OP_RAISE",
        [OP_RAISE_FROM] = "OP_RAISE_FROM",
        [OP_IN] = "OP_IN",
        [OP_PRINT] = "OP_PRINT",
        [OP_IMPORT] = "OP_IMPORT",
        [OP_IMPORT_FROM] = "OP_IMPORT_FROM",
        [OP_RECORD_DEF] = "OP_RECORD_DEF",
        [OP_SAFE_GET_PROPERTY] = "OP_SAFE_GET_PROPERTY",
        [OP_ENUM_DEF] = "OP_ENUM_DEF",
        [OP_ITER] = "OP_ITER",
        [OP_NOP] = "OP_NOP",
        [OP_CONSTANT_16] = "OP_CONSTANT_16",
        [OP_DELETE_PROPERTY_16] = "OP_DELETE_PROPERTY_16",
        [OP_INVOKE_KW_16] = "OP_INVOKE_KW_16",
        [OP_INVOKE_VARARGS_16] = "OP_INVOKE_VARARGS_16",
    };

    for (size_t i = 0; i < 256; i++) {
        if (opcodeNames[i] != NULL && vm.opcodeCounts[i] > 0) {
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

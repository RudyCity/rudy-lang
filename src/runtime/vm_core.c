#include "rudy/runtime/vm_internal.h"
#include "rudy/core/exceptions.h"
#include "rudy/core/diagnostic.h"
#include "rudy/web/http_server.h"
#include "rudy/web/react_server_actions.h"
#include "rudy/polyglot/python_bridge.h"
#include "rudy/ai/llama_engine.h"
#include "rudy/runtime/jit.h"
#include <errno.h>

VM vm;

void vmSetInstructionLimit(uint64_t limit) {
    vm.instructionLimit = limit;
    vm.instructionsExecuted = 0;
    vm.instructionLimitHit = false;
    jitSetInstructionBudgetActive(limit != 0);
}

static void vmLoadInstructionLimitFromEnv(void) {
    const char* raw = getenv("RUDY_MAX_INSTRUCTIONS");
    if (raw == NULL || raw[0] == '\0') return;

    errno = 0;
    char* end = NULL;
    unsigned long long value = strtoull(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || raw[0] == '-' || raw[0] == '+') {
        fprintf(stderr, "rudy: ignoring invalid RUDY_MAX_INSTRUCTIONS='%s' (expected a non-negative integer)\n", raw);
        return;
    }
    vmSetInstructionLimit((uint64_t)value);
}

void resetStack(void) {
    vm.stackTop = vm.stack;
    vm.frameCount = 0;
    vm.openUpvalues = NULL;
    vm.tryHandlerCount = 0;
    vm.activeExceptionCount = 0;
    vm.exceptionRaised = false;
    vm.lastTraceback = NONE_VAL;
    vm.kwCallDict = NONE_VAL; /* KI-27 (T31) */
    for (int i = 0; i < 32; i++) vm.activeExceptionStack[i] = NONE_VAL;
    memset(vm.frames, 0, sizeof(vm.frames));
}

void raiseException(Value exceptionVal) {
    /* KI-25 follow-up (KI-27 class): the incoming exception is not rooted
     * yet - runtimeError() receives it straight from newExceptionInstance(),
     * whose internal root is popped before returning. vmRecordTraceback()
     * then allocates (traceback list + per-frame dicts), and under
     * DEBUG_STRESS_GC the very first dictSet growth sweeps the instance:
     * the raise continues with a freed exception (native builds lose the
     * exception silently - trace-jit T4 ended with res=0; ASan reports
     * heap-use-after-free in hashValue via dictSet). Root it for the
     * whole raise window. Both exit paths reset the stack - the handler
     * match restores stackTop before re-pushing the exception, the
     * unhandled path ends in resetStack() - so no balanced pop is needed. */
    push(exceptionVal);

    // Record execution traceback and active exception before handler search
    vmRecordTraceback(exceptionVal);

    /* A VM instruction-budget abort is a hard stop: script try/except must
     * not be able to swallow it and keep running with an exhausted budget. */
    if (!vm.instructionLimitHit) {
        // Walk the try-handler stack from innermost to outermost
        while (vm.tryHandlerCount > 0) {
            TryHandler* handler = &vm.tryHandlers[vm.tryHandlerCount - 1];

            // If handler has a type filter, check if exception matches type or class
            bool matches = true;
            if (handler->exType != NULL) {
                matches = vmExceptionMatches(exceptionVal, objStringChars(handler->exType));
            }

            vm.tryHandlerCount--;

            if (matches) {
                vm.activeExceptionCount = handler->activeExceptionCount;
                vm.frameCount = handler->frameIndex;
                vm.stackTop = handler->stackTop;
                if (handler->catchIp != NULL && vm.frameCount > 0) {
                    CallFrame* frame = &vm.frames[vm.frameCount - 1];
                    frame->ip = handler->catchIp;
                }
                push(exceptionVal);
                vm.exceptionRaised = true;
                return;
            }
            // Type didn't match — pop handler and try the next one
        }
    }

    // No matching handler found — unhandled exception
    char* errStr = NULL;
    if (IS_INSTANCE(exceptionVal)) {
        ObjInstance* inst = AS_INSTANCE(exceptionVal);
        Value msgVal;
        if (tableGet(&inst->fields, copyString("message", 7), &msgVal) && IS_STRING(msgVal) && AS_STRING(msgVal)->length > 0) {
            errStr = _strdup(AS_CSTRING(msgVal));
        }
    }
    if (!errStr) errStr = valueToStringAlloc(exceptionVal);
    diagnosticReportRuntimeError(errStr ? errStr : "", exceptionVal);
    if (errStr) free(errStr);

    if (IS_INSTANCE(exceptionVal)) {
        ObjInstance* inst = AS_INSTANCE(exceptionVal);
        Value causeVal;
        ObjString* causeKey = copyString("__cause__", 9);
        if (tableGet(&inst->fields, causeKey, &causeVal) && !IS_NONE(causeVal)) {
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

    DiagnosticCategory cat = diagnosticClassify(buffer);
    const char* catName = diagnosticCategoryName(cat);
    ObjInstance* inst = newExceptionInstance(catName, buffer);
    Value exVal = inst ? OBJ_VAL(inst) : OBJ_VAL(copyString(buffer, (int)strlen(buffer)));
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
    /* Re-init safety (leak paydown): a bare initVM() after a previous VM
     * lifetime - a suite that re-inits, a REPL reload, an embedding host -
     * used to drop vm.objects on the floor here, leaking every object the
     * old lifetime still held (one full builtin-registration pass: ~3.6k
     * natives, modules and exception classes; the LSan suite probe
     * measured ~5k leaked blocks per dropped lifetime). Reclaim the old
     * lifetime first; freeVM() is a no-op on a fresh or already-torn-down
     * VM (vm.objects is NULL in both cases). */
    /* External resources (model-loader mmap handles, transformer contexts)
     * belong to the VM lifetime as well. Close them while the old
     * lifetime's GC objects are still alive - their closers deref
     * ObjTensors - before the object reclaim below tears the heap down.
     * On a fresh boot this is a no-op (the static registry starts NULL). */
    /* KI-25: suspend the DEBUG_STRESS_GC hook for the whole C-side boot
     * window. The builtin-registration pass (and the CLI boot that
     * follows initVM: setupSysModule's sys.argv / sys.orig_argv / sys.path
     * construction, init-script lookup, argument staging) holds unrooted
     * C-local table keys and values - see the guard in memory.c. The
     * first interpret() call re-arms the hook (see interpret() below). */
    rudySuppressStressGc();
    closeVmResources();
    if (vm.objects != NULL) {
        freeVM();
    }
    resetStack();
    vmSetInstructionLimit(0);
    vmLoadInstructionLimitFromEnv();
    vm.recursionLimit = FRAMES_MAX;
    vm.objects = NULL;
    vm.bytesAllocated = 0;
    vm.nextGC = 1024 * 1024;
    vm.grayCount = 0;
    vm.grayCapacity = 0;
    vm.grayStack = NULL;
    vm.isRepl = false;
    vm.isProfiling = false;
    vm.isDebugging = false; /* P3-3 (Task 36) */
    vm.dbgState = NULL;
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
    vm.hashStringDunder = NULL;
    vm.hashStringDunder = copyString("__hash__", 8);
    vm.eqStringDunder = NULL;
    vm.eqStringDunder = copyString("__eq__", 6);

    for (int i = 0; i < 256; i++) {
        char c = (char)i;
        vm.asciiChars[i] = copyString(&c, 1);
        ((Obj*)vm.asciiChars[i])->generation = 1; // Immortal ASCII singletons
    }
    for (int i = 0; i < SMALL_INT_CACHE_MAX; i++) {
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
    memset(vm.micMethods, 0, sizeof(vm.micMethods));
    vm.methodGen = 0;

    vm.nurseryCap = 1024 * 1024;
    vm.nurseryArena = (uint8_t*)malloc(vm.nurseryCap);
    vm.nurseryUsed = 0;

    initJsEngine();
    initFlutterBridge();
    pyResetBridge();

    registerBuiltins();
    initExceptions();
}

void freeVM(void) {
    stopHttpServer();
    validateObjects("in freeVM start");
    freeJsEngine();
    freeFlutterBridge();
    pyResetBridge();
    /* Task 51: C-static registries hold GC objects from THIS VM's heap; drop
     * them here or the next VM's markRoots reads freed memory (heap-use-
     * after-free found by the Task 50 ASan leg). */
    reactResetServerActionRegistry();
    validateObjects("in freeVM before freeTable");
    freeTable(&vm.globals);
    freeTable(&vm.strings);
    freeTable(&vm.modules);
    validateObjects("in freeVM after freeTable");
    vm.initString = NULL;
    vm.hashStringDunder = NULL;
    vm.eqStringDunder = NULL;
    for (int i = 0; i < 256; i++) {
        vm.asciiChars[i] = NULL;
    }
    for (int i = 0; i < SMALL_INT_CACHE_MAX; i++) {
        vm.smallIntStrs[i] = NULL;
    }
    /* Close raw external resources (model-loader mmap handles, transformer
     * contexts, KV caches) BEFORE freeObjects(): their closers still
     * dereference GC objects (a transformer context holds ObjTensor
     * pointers), so they must run while the object heap is alive. A no-op
     * when initVM()'s reclaim path already drained the registry. */
    closeVmResources();
    validateObjects("in freeVM before freeObjects");
    freeObjects();
    /* The llama engine caches point into arena-allocated objects freed in
     * bulk above; clear them or they dangle into the next VM lifetime. */
    llamaEngineResetCaches();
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
    if (vm.stackTop >= vm.stack + STACK_MAX) {
        fprintf(stderr, "\n[FATAL] VM Stack Overflow! stackTop=%lld entries\n", (long long)(vm.stackTop - vm.stack));
        exit(1);
    }
    *vm.stackTop = value;
    vm.stackTop++;
}

InterpretResult interpret(const char* source) {
    /* KI-25: first user program after boot re-arms the DEBUG_STRESS_GC
     * hook - every C-side boot path (builtin registration, sys-module
     * setup, CLI staging) has now finished holding unrooted C-local
     * temporaries. Depth-guarded and idempotent: REPL lines, repeated
     * suite programs and init-script entries are all no-ops here. */
    rudyResumeStressGc();
    /* Anonymous code (no file context staged by the caller): attribute
     * errors to <script> instead of whatever file ran last, and stage the
     * source so diagnostics can quote the offending line. File-backed
     * callers (runFileWithOptions, runStdin, the REPL, the test runner)
     * stage both the file name and the source before calling, so their
     * attribution is untouched. */
    bool stagedHere = false;
    if (diagnosticGetCurrentSource() == NULL) {
        diagnosticSetCurrentFile(NULL);
        diagnosticSetCurrentSource(source);
        stagedHere = true;
    }
    ObjFunction* function = compile(source);
    if (function == NULL) {
        if (stagedHere) diagnosticSetCurrentSource(NULL);
        return INTERPRET_COMPILE_ERROR;
    }

    push(OBJ_VAL(function));
    ObjClosure* closure = newClosure(function);
    pop();
    push(OBJ_VAL(closure));
    vmCall(closure, 0);

    InterpretResult result = run();
    if (stagedHere) diagnosticSetCurrentSource(NULL);
    return result;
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
        [OP_CONCAT_LOCAL] = "OP_CONCAT_LOCAL",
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
        [OP_BUILD_TUPLE] = "OP_BUILD_TUPLE",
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
        [OP_MATCH_EXCEPTION] = "OP_MATCH_EXCEPTION",
        [OP_BEGIN_EXCEPT] = "OP_BEGIN_EXCEPT",
        [OP_RERAISE] = "OP_RERAISE",
        [OP_END_EXCEPT] = "OP_END_EXCEPT",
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
        [OP_CALL_0] = "OP_CALL_0",
        [OP_CALL_1] = "OP_CALL_1",
        [OP_CALL_2] = "OP_CALL_2",
        [OP_CALL_3] = "OP_CALL_3",
        [OP_SUB_INT_1] = "OP_SUB_INT_1",
        [OP_SUB_INT_2] = "OP_SUB_INT_2",
        [OP_ADD_INT_1] = "OP_ADD_INT_1",
        [OP_LESS_INT_2] = "OP_LESS_INT_2",
        [OP_JUMP_IF_NOT_LESS_INT_2] = "OP_JUMP_IF_NOT_LESS_INT_2",
        [OP_JUMP_IF_NOT_GREATER] = "OP_JUMP_IF_NOT_GREATER",
        [OP_JUMP_IF_NOT_LESS] = "OP_JUMP_IF_NOT_LESS",
        [OP_JUMP_IF_NOT_GREATER_EQUAL] = "OP_JUMP_IF_NOT_GREATER_EQUAL",
        [OP_JUMP_IF_NOT_LESS_EQUAL] = "OP_JUMP_IF_NOT_LESS_EQUAL",
        [OP_JUMP_IF_NOT_EQUAL] = "OP_JUMP_IF_NOT_EQUAL",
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
        /* KI-19: bound plain functions receive the receiver twice - once
           as the implicit slot 0 and once as the formal self parameter. */
        int selfArgs = bound->method->function->includesSelf ? 1 : 0;
        int totalArgs = argCount + selfArgs;
        int passCount = (totalArgs > arity && arity >= 0) ? arity : totalArgs;
        push(bound->receiver);
        if (selfArgs) push(bound->receiver);
        for (int i = 0; i < passCount - selfArgs; i++) {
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

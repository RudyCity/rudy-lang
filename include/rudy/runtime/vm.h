#ifndef RUDY_VM_H
#define RUDY_VM_H

#include "rudy/common.h"
#include "rudy/core/chunk.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
// Note: do NOT include <windows.h> here — it pollutes all includers with macros.
// The vmGIL field uses void* and is cast to CRITICAL_SECTION* in vm.c/builtin.c.

typedef struct {
    ObjClosure* closure;
    uint8_t* ip;
    Value* slots;
    Table* globals;
    ObjGenerator* generator;
} CallFrame;

typedef struct {
    int frameIndex;
    uint8_t* catchIp;
    Value* stackTop;
    ObjString* exType;   // M5: expected exception type name (NULL = catch-all)
    int activeExceptionCount;
} TryHandler;

typedef enum {
    INTERPRET_OK,
    INTERPRET_COMPILE_ERROR,
    INTERPRET_RUNTIME_ERROR
} InterpretResult;

// Polymorphic Inline Cache (PIC) 4-shape entry
typedef struct {
    ObjClass* klass;
    ObjString* name;
    Value value;
} PicEntry;

#define PIC_CAPACITY 4

// P1-3: Generation-guarded monomorphic method resolution cache. Keyed by
// (class, interned method name); every class-method-table mutation bumps
// vm.methodGen so stale entries self-invalidate on their next probe.
typedef struct {
    ObjClass* klass;   // NULL = empty slot
    ObjString* name;
    Value method;      // the raw class-table value (closure or native)
    uint64_t gen;
} MicMethodEntry;

#define MIC_METHOD_CAPACITY 512 // power of two

typedef struct {
    CallFrame frames[FRAMES_MAX];
    int frameCount;
    int recursionLimit;   /* current frame-count limit; 1..FRAMES_MAX */

    Value stack[STACK_MAX];
    Value* stackTop;

    Table globals;
    Table strings;
    Table modules;
    ObjUpvalue* openUpvalues;

    Value globalSlots[1024];
    int globalSlotCount;

    TryHandler tryHandlers[TRY_HANDLERS_MAX];
    int tryHandlerCount;

    Value activeExceptionStack[32];
    int activeExceptionCount;
    Value lastTraceback;
    /* KI-27 (T31): the kwargs dict of the most recent OP_CALL_KW. It is
     * popped into a C local by vmExecuteCallKw and would otherwise be
     * unrooted across that function's allocations. Marked
     * unconditionally like lastTraceback; each call overwrites it, so
     * retention is bounded to the single most recent dict. */
    Value kwCallDict;
    bool exceptionRaised;

    size_t bytesAllocated;
    size_t nextGC;
    size_t peakAllocated;
    int gcCollections;
    int minorGCCollections;
    int majorGCCollections;
    size_t nurseryAllocated;
    size_t nextMinorGC;

    /* C-1: Remembered set for the generational GC. When an old-gen
     * container (list, dict, instance) is mutated to point at a young
     * object, the container is recorded here. A minor GC consults this
     * set so it can find young references held by old containers. */
    Obj* rememberedSet[1024];
    int  rememberedSetCount;

    Obj* objects;
    int grayCount;
    int grayCapacity;
    Obj** grayStack;

    // Cache common string method names for fast dispatch
    ObjString* initString;
    ObjString* hashStringDunder;
    ObjString* eqStringDunder;
    ObjString* asciiChars[256];
#define SMALL_INT_CACHE_MAX 1024
    ObjString* smallIntStrs[SMALL_INT_CACHE_MAX];

    // Global Variable Inline Cache
    uint32_t globalsVersion;
    ObjString* lastGlobalName;
    Entry* lastGlobalEntry;

    // Monomorphic & Polymorphic Inline Cache (MIC / PIC)
    ObjClass* lastGetPropClass;
    ObjString* lastGetPropName;
    Value lastGetPropValue;
    PicEntry picTable[PIC_CAPACITY];
    int picHead;

    // P1-3: monomorphic method cache + invalidation generation
    MicMethodEntry micMethods[MIC_METHOD_CAPACITY];
    uint64_t methodGen;

    // Gen-0 Nursery Fast Bump Allocator Arena
    uint8_t* nurseryArena;
    size_t nurseryCap;
    size_t nurseryUsed;

    bool isRepl;
    bool isProfiling;
    /* P3-3 (Task 36): debugger attach state. isDebugging gates the
     * per-instruction debug dispatch in run(); dbgState is opaque and
     * owned by the DAP adapter (dap_server.c). */
    bool isDebugging;
    void* dbgState;
    uint64_t opcodeCounts[256];
    /* Hard VM instruction budget. 0 disables the guard. Managed by
     * vmSetInstructionLimit(); counted at the top of run(). */
    uint64_t instructionLimit;
    uint64_t instructionsExecuted;
    bool instructionLimitHit;

#ifdef _WIN32
    void* vmGIL; // B3: GIL — heap-allocated CRITICAL_SECTION*, cast in vm.c/builtin.c
#endif
} VM;

extern VM vm;

void initVM(void);
void freeVM(void);
/* Set a hard per-VM instruction budget (0 = unlimited) and reset the
 * counter. An exhausted budget aborts run() even through script try/except;
 * call this again (including with 0) to re-arm the VM before reuse. */
void vmSetInstructionLimit(uint64_t limit);
InterpretResult interpret(const char* source);
InterpretResult run(void);
void vmDebugHook(CallFrame* frame); /* P3-3 (Task 36): DAP suspend/resume */
bool vmCall(ObjClosure* closure, int argCount);
void vmInvalidateMethodCaches(void);
MicMethodEntry* vmMicMethodProbe(ObjClass* klass, ObjString* name);
void vmMicMethodRecord(ObjClass* klass, ObjString* name, Value method);
int vmInvokeMethodFast(ObjString* name, int argCount);
Value vmInvokeCallable(Value callee, int argCount, Value* args);
void push(Value value);
Value pop(void);
Value peek(int distance);
void raiseException(Value exception);
void runtimeError(const char* format, ...);
void printProfileSummary(void);
void setVmScriptDir(const char* dir);
const char* getVmScriptDir(void);

/* B-7: -I / --isolated. When set, module resolution skips the working
 * directory and the script's own directory, mirroring Python's -I. */
void vmSetIsolatedImports(bool isolated);
bool vmIsolatedImports(void);

/* C-1: Write barrier. Call after storing a young Value into a heap-allocated
 * container so the generational GC can find the young reference from the
 * old container during a minor collection. Safe to call with NULL or with
 * a young container (no-op). */

#endif // RUDY_VM_H

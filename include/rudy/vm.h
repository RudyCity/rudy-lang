#ifndef RUDY_VM_H
#define RUDY_VM_H

#include "rudy/common.h"
#include "rudy/chunk.h"
#include "rudy/object.h"
#include "rudy/table.h"
#include "rudy/value.h"
// Note: do NOT include <windows.h> here — it pollutes all includers with macros.
// The vmGIL field uses void* and is cast to CRITICAL_SECTION* in vm.c/builtin.c.

typedef struct {
    ObjClosure* closure;
    uint8_t* ip;
    Value* slots;
} CallFrame;

typedef struct {
    int frameIndex;
    uint8_t* catchIp;
    Value* stackTop;
    ObjString* exType;   // M5: expected exception type name (NULL = catch-all)
} TryHandler;

typedef enum {
    INTERPRET_OK,
    INTERPRET_COMPILE_ERROR,
    INTERPRET_RUNTIME_ERROR
} InterpretResult;

typedef struct {
    CallFrame frames[FRAMES_MAX];
    int frameCount;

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

    size_t bytesAllocated;
    size_t nextGC;
    size_t peakAllocated;
    int gcCollections;
    int minorGCCollections;
    int majorGCCollections;
    size_t nurseryAllocated;
    size_t nextMinorGC;

    Obj* objects;
    int grayCount;
    int grayCapacity;
    Obj** grayStack;

    // Cache common string method names for fast dispatch
    ObjString* initString;

    bool isRepl;
    bool isProfiling;
    uint64_t opcodeCounts[256];

#ifdef _WIN32
    void* vmGIL; // B3: GIL — heap-allocated CRITICAL_SECTION*, cast in vm.c/builtin.c
#endif
} VM;

extern VM vm;

void initVM(void);
void freeVM(void);
InterpretResult interpret(const char* source);
InterpretResult run(void);
bool vmCall(ObjClosure* closure, int argCount);
void push(Value value);
Value pop(void);
Value peek(int distance);
void raiseException(Value exception);
void runtimeError(const char* format, ...);
void printProfileSummary(void);

#endif // RUDY_VM_H

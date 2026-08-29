#ifndef RUDY_VM_H
#define RUDY_VM_H

#include "rudy/common.h"
#include "rudy/chunk.h"
#include "rudy/object.h"
#include "rudy/table.h"
#include "rudy/value.h"

typedef struct {
    ObjClosure* closure;
    uint8_t* ip;
    Value* slots;
} CallFrame;

typedef struct {
    int frameIndex;
    uint8_t* catchIp;
    Value* stackTop;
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

    TryHandler tryHandlers[TRY_HANDLERS_MAX];
    int tryHandlerCount;

    size_t bytesAllocated;
    size_t nextGC;

    Obj* objects;
    int grayCount;
    int grayCapacity;
    Obj** grayStack;

    // Cache common string method names for fast dispatch
    ObjString* initString;

    bool isRepl;
} VM;

extern VM vm;

void initVM(void);
void freeVM(void);
InterpretResult interpret(const char* source);
void push(Value value);
Value pop(void);
Value peek(int distance);
void runtimeError(const char* format, ...);
void raiseException(Value exceptionVal);
void defineNative(const char* name, NativeFn function, int arity);
void defineNativeInTable(Table* table, const char* name, NativeFn function, int arity);

#endif // RUDY_VM_H

#ifndef RUDY_JIT_H
#define RUDY_JIT_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Check if host CPU is x86-64 / AMD64
#if defined(_M_X64) || defined(__x86_64__)
#define RUDY_JIT_X86_64 1
#else
#define RUDY_JIT_X86_64 0
#endif

typedef int64_t (*JitIntBinaryFn)(int64_t a, int64_t b);
typedef int64_t (*JitIntLoopSumFn)(int64_t start, int64_t count);

typedef struct {
    uint8_t* code;
    size_t size;
    size_t capacity;
} JitBuffer;

void initJit(void);
void freeJit(void);

/* BUG #1 regression (v7.2.2): Number of executable pages currently
 * tracked by the JIT. Used by tests to assert that freeJit() actually
 * releases every page allocated by jitCompile*(). */
size_t jitExecPageCount(void);

bool isJitSupported(void);
void* allocateExecutableMemory(size_t size);
void freeExecutableMemory(void* ptr, size_t size);

JitIntBinaryFn jitCompileBinaryOp(char op);
JitIntLoopSumFn jitCompileLoopSum(void);

#endif // RUDY_JIT_H

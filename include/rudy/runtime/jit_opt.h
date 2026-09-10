#ifndef RUDY_JIT_OPT_H
#define RUDY_JIT_OPT_H

#include "rudy/common.h"
#include "rudy/core/chunk.h"
#include "rudy/core/object.h"

typedef struct {
    int superInstructionsFused;
    int deadBytecodesEliminated;
    int constantsFolded;
    int loopsUnrolled;
} JitOptStats;

// Global optimization counters
extern JitOptStats g_jitOptStats;

// Optimizer passes on Rudy Bytecode Chunk
void jitOptimizeChunk(Chunk* chunk);
void jitOptimizeFunction(ObjFunction* function);
void jitResetStats(void);
JitOptStats jitGetStats(void);

#endif // RUDY_JIT_OPT_H

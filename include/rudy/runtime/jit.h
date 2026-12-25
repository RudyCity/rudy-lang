#ifndef RUDY_JIT_H
#define RUDY_JIT_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

// Raw executable-page JITs are incompatible with sanitizer-instrumented
// processes (AddressSanitizer's shadow mappings and interceptors); the
// callers provide scalar fallbacks and the tests skip when !isJitSupported().
#if defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#    define RUDY_JIT_UNDER_SANITIZER 1
#  endif
#elif defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#  define RUDY_JIT_UNDER_SANITIZER 1
#endif
#ifndef RUDY_JIT_UNDER_SANITIZER
#  define RUDY_JIT_UNDER_SANITIZER 0
#endif

// Check if host CPU is x86-64 / AMD64
#if (defined(_M_X64) || defined(__x86_64__)) && !RUDY_JIT_UNDER_SANITIZER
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

/* ===================================================================== *
 * P3-1: Trace JIT for hot bytecode loops (GRAND_PLAN 6.1)
 *
 * The interpreter counts loop back-edges (OP_LOOP / OP_INCR_LOOP); past
 * JIT_HOT_THRESHOLD it records one linear iteration and lowers it to a
 * native x86-64 loop with entry type guards and side-exits back to the
 * interpreter. Sanitizer builds compile every hook down to a no-op so
 * the ASan suite keeps its scalar oracle. The -X no-jit / --no-jit CLI
 * kill-switch is honored across VM re-initializations.
 * ===================================================================== */

/* Reset the trace tables/counters (called by initJit). */
void jitTraceReset(void);
/* Drop every compiled trace without releasing pages (freeJit releases them). */
void jitTraceClearAll(void);

/* CLI kill-switch (-X no-jit / --no-jit). Persists across initJit(). */
void jitSetEnabled(bool enabled);
bool jitIsEnabled(void);
/* While a VM instruction budget is active the trace JIT is suspended, so
 * every executed instruction passes through run()'s budget check. Does not
 * change the user-facing -X no-jit preference. */
void jitSetInstructionBudgetActive(bool active);

/* vm.c integration hooks. */
bool jitBackEdgeHook(CallFrame* frame, uint8_t* headerIp);
void jitRecordHook(CallFrame* frame);

/* Called from freeObject(OBJ_FUNCTION) so freed functions drop their
 * traces (and any in-flight recording for them aborts). ObjFunction is
 * the typedef from rudy/core/object.h (pulled in via vm.h). */
void jitInvalidateFunction(ObjFunction* fn);

/* Counters for tests and diagnostics. */
uint32_t jitTraceCount(void);       /* compiled traces, lifetime */
uint32_t jitTraceRejectCount(void); /* loops permanently rejected  */
uint32_t jitTraceExecCount(void);   /* native trace executions     */

/* vm.c gates its hot-loop hooks on these two globals (one compare each,
 * zero when the JIT is off so hot dispatch paths stay untouched). */
extern int g_jitEnabled;        /* effective master switch          */
extern int g_jitRecorderState; /* 0 idle, 1 armed, 2 recording     */

#endif // RUDY_JIT_H

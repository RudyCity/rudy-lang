#include "rudy/runtime/jit.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

/* Track every executable page we allocate so freeJit() can release it.
 * Without this, every jitCompile* call leaks a page (4 KiB Linux / 64 KiB
 * Windows by default) until the process exits. We also use the table to
 * VirtualProtect / mprotect the page to EXEC only (W^X) after the bytes
 * are written, and to call FlushInstructionCache / __clear_cache before
 * the page is executed. */
#define JIT_EXEC_MAX 64
#ifdef _WIN32
static LPVOID  jitExecPages[JIT_EXEC_MAX];
static size_t  g_jitExecPageCount = 0;
#else
typedef struct { void* addr; size_t size; } JitExecPage;
static JitExecPage jitExecPages[JIT_EXEC_MAX];
static size_t      g_jitExecPageCount = 0;
#endif

void initJit(void) {
    g_jitExecPageCount = 0;
    jitTraceReset();
}

void freeJit(void) {
#ifdef _WIN32
    for (size_t i = 0; i < g_jitExecPageCount; i++) {
        if (jitExecPages[i] != NULL) {
            VirtualFree(jitExecPages[i], 0, MEM_RELEASE);
            jitExecPages[i] = NULL;
        }
    }
#else
    for (size_t i = 0; i < g_jitExecPageCount; i++) {
        if (jitExecPages[i].addr != NULL) {
            munmap(jitExecPages[i].addr, jitExecPages[i].size);
            jitExecPages[i].addr = NULL;
        }
    }
#endif
    g_jitExecPageCount = 0;
    jitTraceClearAll();
}

size_t jitExecPageCount(void) {
    return g_jitExecPageCount;
}

bool isJitSupported(void) {
#if RUDY_JIT_X86_64
    return true;
#else
    return false;
#endif
}

void* allocateExecutableMemory(size_t size) {
    void* ptr = NULL;
#ifdef _WIN32
    /* W^X: allocate read+write, then narrow to read+exec after the bytes
     * are written. The page is recorded so freeJit() can release it. */
    ptr = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (ptr != NULL && g_jitExecPageCount < JIT_EXEC_MAX) {
        jitExecPages[g_jitExecPageCount++] = (LPVOID)ptr;
    }
#else
    ptr = mmap(NULL, size, PROT_READ | PROT_WRITE,
               MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    if (ptr == MAP_FAILED) return NULL;
    if (g_jitExecPageCount < JIT_EXEC_MAX) {
        jitExecPages[g_jitExecPageCount].addr = ptr;
        jitExecPages[g_jitExecPageCount].size = size;
        g_jitExecPageCount++;
    }
#endif
    return ptr;
}

void freeExecutableMemory(void* ptr, size_t size) {
    if (ptr == NULL) return;
    for (size_t i = 0; i < g_jitExecPageCount; i++) {
#ifdef _WIN32
        if (jitExecPages[i] == (LPVOID)ptr) {
            jitExecPages[i] = NULL;
            break;
        }
#else
        if (jitExecPages[i].addr == ptr) {
            jitExecPages[i].addr = NULL;
            break;
        }
#endif
    }
#ifdef _WIN32
    (void)size;
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    munmap(ptr, size);
#endif
}

#if RUDY_JIT_X86_64
/* Narrow the most recently allocated page from RW to RX and flush the
 * instruction cache so the CPU sees the new code. Must be called after
 * the bytes are written and before the function is jumped to. */
static void finalizeExecutablePage(void* ptr, size_t size) {
    if (ptr == NULL) return;
#ifdef _WIN32
    DWORD oldProt = 0;
    VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &oldProt);
    FlushInstructionCache(GetCurrentProcess(), ptr, size);
#else
    /* Round up to page boundary for mprotect. */
    size_t pageSize = (size_t)sysconf(_SC_PAGESIZE);
    if (pageSize == 0) pageSize = 4096;
    size_t aligned = (size + pageSize - 1) & ~(pageSize - 1);
    mprotect(ptr, aligned, PROT_READ | PROT_EXEC);
    /* __builtin___clear_cache is the GCC/Clang portable instruction-cache
     * flush; on x86 it is a no-op (coherent I-cache) but is required for
     * correctness on ARM and other weakly-ordered architectures. */
    __builtin___clear_cache((char*)ptr, (char*)ptr + size);
#endif
}
#endif

JitIntBinaryFn jitCompileBinaryOp(char op) {
#if RUDY_JIT_X86_64
    size_t size = 64;
    uint8_t* code = (uint8_t*)allocateExecutableMemory(size);
    if (code == NULL) return NULL;

    int idx = 0;
#ifdef _WIN32
    // Windows x64 ABI: arg1 in RCX, arg2 in RDX, return in RAX
    // mov rax, rcx
    code[idx++] = 0x48; code[idx++] = 0x89; code[idx++] = 0xC8;

    if (op == '+') {
        // add rax, rdx
        code[idx++] = 0x48; code[idx++] = 0x01; code[idx++] = 0xD0;
    } else if (op == '-') {
        // sub rax, rdx
        code[idx++] = 0x48; code[idx++] = 0x29; code[idx++] = 0xD0;
    } else if (op == '*') {
        // imul rax, rdx
        code[idx++] = 0x48; code[idx++] = 0x0F; code[idx++] = 0xAF; code[idx++] = 0xC2;
    } else {
        // add rax, rdx default
        code[idx++] = 0x48; code[idx++] = 0x01; code[idx++] = 0xD0;
    }
    // ret
    code[idx++] = 0xC3;
#else
    // System V x64 ABI: arg1 in RDI, arg2 in RSI, return in RAX
    // mov rax, rdi
    code[idx++] = 0x48; code[idx++] = 0x89; code[idx++] = 0xF8;

    if (op == '+') {
        // add rax, rsi
        code[idx++] = 0x48; code[idx++] = 0x01; code[idx++] = 0xF0;
    } else if (op == '-') {
        // sub rax, rsi
        code[idx++] = 0x48; code[idx++] = 0x29; code[idx++] = 0xF0;
    } else if (op == '*') {
        // imul rax, rsi
        code[idx++] = 0x48; code[idx++] = 0x0F; code[idx++] = 0xAF; code[idx++] = 0xC6;
    } else {
        // add rax, rsi
        code[idx++] = 0x48; code[idx++] = 0x01; code[idx++] = 0xF0;
    }
    // ret
    code[idx++] = 0xC3;
#endif

    finalizeExecutablePage(code, size);
    return (JitIntBinaryFn)(uintptr_t)code;
#else
    (void)op;
    return NULL;
#endif
}

JitIntLoopSumFn jitCompileLoopSum(void) {
#if RUDY_JIT_X86_64
    size_t size = 64;
    uint8_t* code = (uint8_t*)allocateExecutableMemory(size);
    if (code == NULL) return NULL;

    /* Compute sum_{i=0..count-1}(start + i) in RAX.
     * rax = sum accumulator
     * rcx = i (loop counter, 0..count-1)
     * r9  = running value, starts at `start`, incremented each iter
     * r8  = count
     */
    int idx = 0;
#ifdef _WIN32
    /* Windows x64: start=RCX, count=RDX */
    idx = 0;
    /* mov r9, rcx   (r9 = start) */
    code[idx++] = 0x49; code[idx++] = 0x89; code[idx++] = 0xC9;
    /* mov r8, rdx   (r8 = count) */
    code[idx++] = 0x49; code[idx++] = 0x89; code[idx++] = 0xD0;
    /* xor rax, rax  (sum = 0) */
    code[idx++] = 0x48; code[idx++] = 0x31; code[idx++] = 0xC0;
    /* xor rcx, rcx  (i = 0) */
    code[idx++] = 0x48; code[idx++] = 0x31; code[idx++] = 0xC9;
    int loopStart = idx;
    /* cmp rcx, r8   */
    code[idx++] = 0x4C; code[idx++] = 0x39; code[idx++] = 0xC1;
    int jgePos = idx;
    /* jge end (placeholder) */
    code[idx++] = 0x7D; code[idx++] = 0x00;
    /* add rax, r9   (sum += r9) */
    code[idx++] = 0x4C; code[idx++] = 0x01; code[idx++] = 0xC8;
    /* inc r9 */
    code[idx++] = 0x49; code[idx++] = 0xFF; code[idx++] = 0xC1;
    /* inc rcx */
    code[idx++] = 0x48; code[idx++] = 0xFF; code[idx++] = 0xC1;
    /* jmp loopStart  (rel8 = loopStart - (idx+2)) */
    int relJmp = (int)(loopStart - (idx + 2));
    code[idx++] = 0xEB; code[idx++] = (uint8_t)(relJmp & 0xFF);
    /* end: patch jge */
    int relEnd = (int)(idx - jgePos - 2);
    code[jgePos + 1] = (uint8_t)(relEnd & 0xFF);
    /* ret */
    code[idx++] = 0xC3;
#else
    /* System V x64: start=RDI, count=RSI */
    /* mov r9, rdi  (r9 = start) */
    code[idx++] = 0x49; code[idx++] = 0x89; code[idx++] = 0xF9;
    /* mov r8, rsi  (r8 = count) */
    code[idx++] = 0x49; code[idx++] = 0x89; code[idx++] = 0xF0;
    /* xor rax, rax */
    code[idx++] = 0x48; code[idx++] = 0x31; code[idx++] = 0xC0;
    /* xor rcx, rcx */
    code[idx++] = 0x48; code[idx++] = 0x31; code[idx++] = 0xC9;
    int loopStart = idx;
    /* cmp rcx, r8 */
    code[idx++] = 0x4C; code[idx++] = 0x39; code[idx++] = 0xC1;
    int jgePos = idx;
    /* jge end */
    code[idx++] = 0x7D; code[idx++] = 0x00;
    /* add rax, r9 */
    code[idx++] = 0x4C; code[idx++] = 0x01; code[idx++] = 0xC8;
    /* inc r9 */
    code[idx++] = 0x49; code[idx++] = 0xFF; code[idx++] = 0xC1;
    /* inc rcx */
    code[idx++] = 0x48; code[idx++] = 0xFF; code[idx++] = 0xC1;
    int relJmp = (int)(loopStart - (idx + 2));
    code[idx++] = 0xEB; code[idx++] = (uint8_t)(relJmp & 0xFF);
    int relEnd = (int)(idx - jgePos - 2);
    code[jgePos + 1] = (uint8_t)(relEnd & 0xFF);
    /* ret */
    code[idx++] = 0xC3;
#endif

    finalizeExecutablePage(code, size);
    return (JitIntLoopSumFn)(uintptr_t)code;
#else
    return NULL;
#endif
}

/* ===================================================================== *
 * P3-1: Trace JIT for hot bytecode loops (GRAND_PLAN 6.1)
 *
 * Design (v1, deliberately narrow):
 *   - The interpreter counts loop back-edges (OP_LOOP / OP_INCR_LOOP).
 *     At JIT_HOT_THRESHOLD hits the recorder is ARMED at the loop header.
 *   - One linear iteration is then recorded as a list of {offset,len}
 *     byte ranges into the owning function's chunk. Only a fixed allow-list
 *     of opcodes may appear: int/float arithmetic, local slots, comparisons,
 *     truthy tests and the loop-exit conditional jumps. Anything else
 *     (calls, globals, collections, upvalues, exceptions, yields) rejects
 *     the trace permanently for that loop header.
 *   - The recorded body is validated with a static type simulation: entry
 *     slot types are snapshotted from the live frame; every value produced
 *     in the body must be type-stable across the back edge.
 *   - The body is lowered to x86-64 machine code: entry type guards, a
 *     native operand stack at [rsp+d*16], direct frame->slots access,
 *     fused compare+conditional-jump loop exits, and a native back-jump.
 *     Entry guards, division-by-zero, NaN compares and taken exits all
 *     branch to a side-exit trampoline that flushes the native stack to
 *     the real VM stack, sets frame->ip to the exact bytecode offset of
 *     the faulting instruction, and returns to the interpreter with
 *     byte-identical VM state (classic on-trace-miss -> interpreter resume).
 *   - One native call runs the whole remaining loop to exhaustion; there
 *     is no per-iteration interaction with the interpreter.
 *   - Sanitizer builds compile all hooks down to no-ops (RUDY_JIT_X86_64
 *     is 0 under ASan), so the ASan suite keeps its scalar oracle intact.
 *   - A kill-switch (-X no-jit / --no-jit on the CLI) disables tier-2
 *     tracing entirely; initJit() re-evaluates the effective flag so REPL
 *     reloads keep honoring it.
 *   - Traces are invalidated when their ObjFunction is freed and when the
 *     whole JIT pool is torn down (freeJit). v1 traces never touch globals
 *     (a global read rejects the trace), so "invalidate on global
 *     mutation" holds vacuously; hot reload tears the VM down through
 *     freeVM() -> freeJit().
 * ===================================================================== */

int g_jitEnabled = 0;        /* effective master switch (0 under ASan / kill-switch) */
int g_jitRecorderState = 0;  /* 0 idle, 1 armed, 2 recording */
static int g_jitBudgetActive = 0;

#if RUDY_JIT_X86_64

#include "rudy/runtime/vm_internal.h"
#include "rudy/core/opcode.h"

#define JIT_TRACE_TABLE_SIZE   512u
#define JIT_HOT_THRESHOLD      128
#define JIT_MAX_TRACE_OPS      512
#define JIT_MAX_NATIVE_DEPTH  32
#define JIT_CODE_PAGE_SIZE     98304
#define JIT_MAX_ARM_TICKS      200000
#define JIT_MAX_EXITS          (JIT_MAX_TRACE_OPS + 64)

typedef enum {
    JTS_EMPTY = 0,
    JTS_COUNTING,
    JTS_REJECTED,   /* sticky: this loop header will not be retried */
    JTS_COMPILED
} JitSlotState;

typedef struct {
    ObjFunction* fn;        /* owning function (key part 1) */
    uint32_t     headerOff; /* loop header offset in chunk->code (key part 2) */
    uint8_t      state;     /* JitSlotState */
    uint16_t     count;     /* back-edge hits while counting */
    uint32_t     entryTopRel; /* vm.stackTop - frame->slots at the header */
    uint32_t     codeSize;
    uint8_t*     code;      /* executable page (W^X, page-tracked) */
    uint8_t      hasGlobals;      /* trace baked resolved name-table entries */
    uint32_t     globalsVersion;  /* vm.globalsVersion at compile time */
} JitTraceSlot;

typedef uint64_t (*JitTraceFn)(Value* slots, Value* stackTop, uint8_t** exitIpOut);

static JitTraceSlot g_jitTraces[JIT_TRACE_TABLE_SIZE];

typedef struct { uint32_t off; uint8_t len; } JitRecOp;
static JitRecOp  g_recOps[JIT_MAX_TRACE_OPS];
static int       g_recCount;
static ObjFunction* g_recFn;
static uint32_t  g_recHeaderOff;
static uint32_t  g_recEntryTopRel;
static uint32_t  g_armTickCount;

static uint32_t g_jitTraceCount;
static uint32_t g_jitRejectCount;
static uint32_t g_jitExecCount;

static int g_jitUserEnabled = 1; /* CLI kill-switch (-X no-jit / --no-jit) */

/* ------------------------------------------------------------------ */
/* Table management                                                    */
/* ------------------------------------------------------------------ */

static uint32_t jitSlotHash(ObjFunction* fn, uint32_t headerOff) {
    uintptr_t a = (uintptr_t)(void*)fn;
    uint32_t h = (uint32_t)(a >> 4) * 2654435761u;
    h ^= headerOff * 0x9E3779B1u;
    return h & (JIT_TRACE_TABLE_SIZE - 1);
}

static JitTraceSlot* jitFindSlot(ObjFunction* fn, uint32_t headerOff) {
    uint32_t i = jitSlotHash(fn, headerOff);
    for (uint32_t probe = 0; probe < JIT_TRACE_TABLE_SIZE; probe++) {
        JitTraceSlot* s = &g_jitTraces[(i + probe) & (JIT_TRACE_TABLE_SIZE - 1)];
        if (s->state == JTS_EMPTY) return NULL;
        if (s->fn == fn && s->headerOff == headerOff) return s;
    }
    return NULL;
}

static JitTraceSlot* jitInsertSlot(ObjFunction* fn, uint32_t headerOff) {
    uint32_t i = jitSlotHash(fn, headerOff);
    for (uint32_t probe = 0; probe < JIT_TRACE_TABLE_SIZE; probe++) {
        JitTraceSlot* s = &g_jitTraces[(i + probe) & (JIT_TRACE_TABLE_SIZE - 1)];
        if (s->state == JTS_EMPTY) {
            s->fn = fn;
            s->headerOff = headerOff;
            s->state = JTS_COUNTING;
            s->count = 0;
            s->code = NULL;
            s->codeSize = 0;
            return s;
        }
        if (s->state == JTS_REJECTED) {
            if (s->fn == fn && s->headerOff == headerOff) return s;
        }
    }
    return NULL;
}

static void jitFreeSlotCode(JitTraceSlot* s) {
    if (s->code != NULL) {
        freeExecutableMemory(s->code, s->codeSize ? s->codeSize : JIT_CODE_PAGE_SIZE);
        s->code = NULL;
        s->codeSize = 0;
    }
}

void jitTraceClearAll(void) {
    for (uint32_t i = 0; i < JIT_TRACE_TABLE_SIZE; i++) {
        JitTraceSlot* s = &g_jitTraces[i];
        s->code = NULL;   /* freeJit() released the pages through the registry */
        s->state = JTS_EMPTY;
        s->fn = NULL;
        s->count = 0;
        s->codeSize = 0;
    }
    g_jitRecorderState = 0;
    g_recFn = NULL;
    g_recCount = 0;
    g_armTickCount = 0;
}

void jitTraceReset(void) {
    jitTraceClearAll();
    g_jitTraceCount = 0;
    g_jitRejectCount = 0;
    g_jitExecCount = 0;
    g_jitEnabled = (g_jitUserEnabled != 0 && !g_jitBudgetActive) ? 1 : 0;
}

void jitInvalidateFunction(ObjFunction* fn) {
    if (fn == NULL) return;
    if (g_jitRecorderState != 0 && g_recFn == fn) {
        g_jitRecorderState = 0;
        g_recFn = NULL;
    }
    for (uint32_t i = 0; i < JIT_TRACE_TABLE_SIZE; i++) {
        JitTraceSlot* s = &g_jitTraces[i];
        if (s->state != JTS_EMPTY && s->fn == fn) {
            jitFreeSlotCode(s);
            s->state = JTS_EMPTY;
            s->fn = NULL;
            s->count = 0;
        }
    }
}

void jitSetEnabled(bool enabled) {
    g_jitUserEnabled = enabled ? 1 : 0;
    g_jitEnabled = (g_jitUserEnabled != 0 && !g_jitBudgetActive) ? 1 : 0;
    if (!g_jitUserEnabled) {
        g_jitRecorderState = 0;
        g_recFn = NULL;
    }
}

bool jitIsEnabled(void) { return g_jitEnabled != 0; }
void jitSetInstructionBudgetActive(bool active) {
    g_jitBudgetActive = active ? 1 : 0;
    g_jitEnabled = (g_jitUserEnabled != 0 && !g_jitBudgetActive) ? 1 : 0;
    if (g_jitBudgetActive) {
        g_jitRecorderState = 0;
        g_recFn = NULL;
    }
}
uint32_t jitTraceCount(void) { return g_jitTraceCount; }
uint32_t jitTraceRejectCount(void) { return g_jitRejectCount; }
uint32_t jitTraceExecCount(void) { return g_jitExecCount; }

#endif /* RUDY_JIT_X86_64 */

#if RUDY_JIT_X86_64
/* ------------------------------------------------------------------ */
/* Minimal x86-64 emitter                                              */
/* ------------------------------------------------------------------ */

enum {
    RRAX = 0, RRCX = 1, RRDX = 2, RRSP = 4, RRSI = 6, RRDI = 7,
    RR8 = 8, RR9 = 9, RR10 = 10
};

#ifdef _WIN32
#define REG_SLOTS  RRCX
#define REG_RSTACK RRDX
#define REG_EXIT   RR8
#else
#define REG_SLOTS  RRDI
#define REG_RSTACK RRSI
#define REG_EXIT   RRDX
#endif

#define RSCRATCH1 RR10
/* +2 slack slots: DUP_UNDER/DUP2 use d and d+1 as copy scratch */
#define JIT_FRAME_SZ ((JIT_MAX_NATIVE_DEPTH + 2) * 16)

#define NAT_OFF(d)    ((d) * 16)         /* native stack slot d: type offset */
#define NAT_OFF_PL(d) ((d) * 16 + 8)     /* native stack slot d: payload offset */
#define SLOT_OFF(s)    ((s) * 16)        /* frame slot s: type offset */
#define SLOT_OFF_PL(s) ((s) * 16 + 8)    /* frame slot s: payload offset */

/* ------------------------------------------------------------------ */
/* Recorder allow-list: full instruction length, or 0 = unsupported     */
/* ------------------------------------------------------------------ */

static uint8_t jitOperandLen(uint8_t op) {
    switch (op) {
        /* opcode byte only */
        case OP_NONE:
        case OP_TRUE:
        case OP_FALSE:
        case OP_POP:
        case OP_DUP:
        case OP_DUP_UNDER:
        case OP_DUP2:
        case OP_SWAP:
        case OP_GET_LOCAL_0: case OP_GET_LOCAL_1: case OP_GET_LOCAL_2: case OP_GET_LOCAL_3:
        case OP_GET_LOCAL_4: case OP_GET_LOCAL_5: case OP_GET_LOCAL_6: case OP_GET_LOCAL_7:
        case OP_SET_LOCAL_0: case OP_SET_LOCAL_1: case OP_SET_LOCAL_2: case OP_SET_LOCAL_3:
        case OP_SET_LOCAL_4: case OP_SET_LOCAL_5: case OP_SET_LOCAL_6: case OP_SET_LOCAL_7:
        case OP_SET_LOCAL_POP_0: case OP_SET_LOCAL_POP_1: case OP_SET_LOCAL_POP_2: case OP_SET_LOCAL_POP_3:
        case OP_SET_LOCAL_POP_4: case OP_SET_LOCAL_POP_5: case OP_SET_LOCAL_POP_6: case OP_SET_LOCAL_POP_7:
        case OP_ADD: case OP_SUBTRACT: case OP_MULTIPLY: case OP_DIVIDE: case OP_MODULO:
        case OP_EQUAL: case OP_NOT_EQUAL:
        case OP_GREATER: case OP_GREATER_EQUAL: case OP_LESS: case OP_LESS_EQUAL:
        case OP_NOT: case OP_NEGATE:
        case OP_ADD_INT_1: case OP_SUB_INT_1: case OP_SUB_INT_2: case OP_LESS_INT_2:
            return 1;
        /* opcode + 1 operand byte */
        case OP_CONSTANT:
        case OP_GET_LOCAL:
        case OP_SET_LOCAL:
        case OP_SET_LOCAL_POP:
        case OP_INCR_LOCAL:
        case OP_DECR_LOCAL:
        case OP_GET_GLOBAL:
        case OP_SET_GLOBAL:
            return 2;
        /* opcode + 2 operand bytes */
        case OP_CONSTANT_16:
        case OP_JUMP:
        case OP_JUMP_IF_FALSE:
        case OP_JUMP_IF_TRUE:
        case OP_POP_JUMP_IF_FALSE:
        case OP_JUMP_IF_NOT_GREATER:
        case OP_JUMP_IF_NOT_LESS:
        case OP_JUMP_IF_NOT_GREATER_EQUAL:
        case OP_JUMP_IF_NOT_LESS_EQUAL:
        case OP_JUMP_IF_NOT_EQUAL:
        case OP_JUMP_IF_NOT_LESS_INT_2:
        case OP_LOOP:
        case OP_GET_GLOBAL_16:
        case OP_SET_GLOBAL_16:
        case OP_CONCAT_LOCAL:   /* slot + count */
            return 3;
        /* opcode + varSlot + stopSlot + offset16 */
        case OP_FOR_RANGE_NEXT:
        case OP_INCR_LOOP:
            return 5;
        default:
            return 0;
    }
}

typedef struct {
    uint8_t* buf;
    size_t   len;
    size_t   cap;
    int      overflow;
} Emit;

static void eb(Emit* e, uint8_t b) {
    if (e->len < e->cap) e->buf[e->len++] = b;
    else e->overflow = 1;
}

static void eb32(Emit* e, uint32_t v) {
    eb(e, (uint8_t)(v & 0xFF));
    eb(e, (uint8_t)((v >> 8) & 0xFF));
    eb(e, (uint8_t)((v >> 16) & 0xFF));
    eb(e, (uint8_t)((v >> 24) & 0xFF));
}

static void eb64(Emit* e, uint64_t v) {
    eb32(e, (uint32_t)v);
    eb32(e, (uint32_t)(v >> 32));
}

static void patch32(Emit* e, size_t at, size_t target) {
    int32_t rel = (int32_t)(target - (at + 4));
    e->buf[at] = (uint8_t)(rel & 0xFF);
    e->buf[at + 1] = (uint8_t)((rel >> 8) & 0xFF);
    e->buf[at + 2] = (uint8_t)((rel >> 16) & 0xFF);
    e->buf[at + 3] = (uint8_t)((rel >> 24) & 0xFF);
}

static void emitRex(Emit* e, int w, int reg, int rm) {
    uint8_t r = 0x40;
    if (w) r |= 0x08;
    if (reg > 7) r |= 0x04;
    if (rm > 7) r |= 0x01;
    eb(e, r);
}

/* mov reg, [base+disp32] */
static void emitLoad64(Emit* e, int reg, int base, int32_t disp) {
    emitRex(e, 1, reg, base);
    eb(e, 0x8B);
    if (base == RRSP) {
        eb(e, (uint8_t)((2 << 6) | ((reg & 7) << 3) | 4));
        eb(e, 0x24);
    } else {
        eb(e, (uint8_t)((2 << 6) | ((reg & 7) << 3) | (base & 7)));
    }
    eb32(e, (uint32_t)disp);
}

/* mov [base+disp32], reg */
static void emitStore64(Emit* e, int base, int32_t disp, int reg) {
    emitRex(e, 1, reg, base);
    eb(e, 0x89);
    if (base == RRSP) {
        eb(e, (uint8_t)((2 << 6) | ((reg & 7) << 3) | 4));
        eb(e, 0x24);
    } else {
        eb(e, (uint8_t)((2 << 6) | ((reg & 7) << 3) | (base & 7)));
    }
    eb32(e, (uint32_t)disp);
}

/* mov dword [base+disp32], imm32 */
static void emitStoreImm32(Emit* e, int base, int32_t disp, uint32_t imm) {
    emitRex(e, 0, 0, base);
    eb(e, 0xC7);
    if (base == RRSP) {
        eb(e, (uint8_t)((2 << 6) | (0 << 3) | 4));
        eb(e, 0x24);
    } else {
        eb(e, (uint8_t)((2 << 6) | (0 << 3) | (base & 7)));
    }
    eb32(e, (uint32_t)disp);
    eb32(e, imm);
}

/* mov reg, imm64 */
static void emitMovImm64(Emit* e, int reg, uint64_t imm) {
    emitRex(e, 1, 0, reg);
    eb(e, (uint8_t)(0xB8 + (reg & 7)));
    eb64(e, imm);
}

/* register-register ALU (op /r, reg field + rm field, both regs) */
static void emitOpRR(Emit* e, uint8_t op, int reg, int rm) {
    emitRex(e, 1, reg, rm);
    eb(e, op);
    eb(e, (uint8_t)((3 << 6) | ((reg & 7) << 3) | (rm & 7)));
}

static void emitImulRR(Emit* e, int dst, int src) {
    emitRex(e, 1, dst, src);
    eb(e, 0x0F);
    eb(e, 0xAF);
    eb(e, (uint8_t)((3 << 6) | ((dst & 7) << 3) | (src & 7)));
}

/* cmp reg, [base+disp32] */
static void emitCmpRM(Emit* e, int reg, int base, int32_t disp) {
    emitRex(e, 1, reg, base);
    eb(e, 0x3B);
    if (base == RRSP) {
        eb(e, (uint8_t)((2 << 6) | ((reg & 7) << 3) | 4));
        eb(e, 0x24);
    } else {
        eb(e, (uint8_t)((2 << 6) | ((reg & 7) << 3) | (base & 7)));
    }
    eb32(e, (uint32_t)disp);
}

/* cmp dword [base+disp32], imm8 (sign-extended) — entry type guards */
static void emitCmpImm32Mem(Emit* e, int base, int32_t disp, int32_t imm) {
    emitRex(e, 0, 7, base);
    eb(e, 0x83);
    if (base == RRSP) {
        eb(e, (uint8_t)((2 << 6) | (7 << 3) | 4));
        eb(e, 0x24);
    } else {
        eb(e, (uint8_t)((2 << 6) | (7 << 3) | (base & 7)));
    }
    eb32(e, (uint32_t)disp);
    eb(e, (uint8_t)imm);
}

/* ALU rax, imm32 (sign-extended): ext 0=add 1=or 5=sub 7=cmp */
static void emitAluImmRax(Emit* e, uint8_t op, uint8_t ext, int32_t imm) {
    emitRex(e, 1, 0, RRAX);
    eb(e, op);
    eb(e, (uint8_t)((3 << 6) | (ext << 3) | 0));
    if (op == 0x81) eb32(e, (uint32_t)imm);
    else eb(e, (uint8_t)imm);
}

static void emitInc64(Emit* e, int reg) {
    emitRex(e, 1, 0, reg);
    eb(e, 0xFF);
    eb(e, (uint8_t)((3 << 6) | (0 << 3) | (reg & 7)));
}

static void emitDec64(Emit* e, int reg) {
    emitRex(e, 1, 0, reg);
    eb(e, 0xFF);
    eb(e, (uint8_t)((3 << 6) | (1 << 3) | (reg & 7)));
}

static void emitNeg64(Emit* e, int reg) {
    emitRex(e, 1, 3, reg);
    eb(e, 0xF7);
    eb(e, (uint8_t)((3 << 6) | (3 << 3) | (reg & 7)));
}

/* setcc al + movzx eax, al */
static void emitSetccAl(Emit* e, uint8_t scc) {
    eb(e, 0x0F);
    eb(e, (uint8_t)(0x90 + scc));
    eb(e, 0xC0);
    eb(e, 0x0F);
    eb(e, 0xB6);
    eb(e, 0xC0);
}

/* jcc rel32 — returns patch site */
static size_t emitJcc(Emit* e, uint8_t cc) {
    eb(e, 0x0F);
    eb(e, (uint8_t)(0x80 + cc));
    size_t at = e->len;
    eb32(e, 0);
    return at;
}

/* jmp rel32 — returns patch site */
static size_t emitJmp32(Emit* e) {
    eb(e, 0xE9);
    size_t at = e->len;
    eb32(e, 0);
    return at;
}

/* fixed XMM helpers (xmm0/xmm1 with r10/rax only) */
static void emitMovqX0FromR10(Emit* e)  { eb(e,0x66); eb(e,0x49); eb(e,0x0F); eb(e,0x6E); eb(e,0xC2); }
static void emitMovqX1FromR10(Emit* e)  { eb(e,0x66); eb(e,0x49); eb(e,0x0F); eb(e,0x6E); eb(e,0xCA); }
static void emitMovqR10FromX0(Emit* e)  { eb(e,0x66); eb(e,0x49); eb(e,0x0F); eb(e,0x7E); eb(e,0xC2); }
static void emitAddsdX0X1(Emit* e)      { eb(e,0xF2); eb(e,0x0F); eb(e,0x58); eb(e,0xC1); }
static void emitSubsdX0X1(Emit* e)      { eb(e,0xF2); eb(e,0x0F); eb(e,0x5C); eb(e,0xC1); }
static void emitMulsdX0X1(Emit* e)      { eb(e,0xF2); eb(e,0x0F); eb(e,0x59); eb(e,0xC1); }
static void emitDivsdX0X1(Emit* e)      { eb(e,0xF2); eb(e,0x0F); eb(e,0x5E); eb(e,0xC1); }
static void emitCvtsi2sdX0R10(Emit* e)  { eb(e,0xF2); eb(e,0x49); eb(e,0x0F); eb(e,0x2A); eb(e,0xC2); }
static void emitCvtsi2sdX1R10(Emit* e)  { eb(e,0xF2); eb(e,0x49); eb(e,0x0F); eb(e,0x2A); eb(e,0xCA); }
static void emitCvtsi2sdX0Rax(Emit* e)  { eb(e,0xF2); eb(e,0x48); eb(e,0x0F); eb(e,0x2A); eb(e,0xC0); }
static void emitUcomisdX0X1(Emit* e)    { eb(e,0x66); eb(e,0x0F); eb(e,0x2E); eb(e,0xC1); }
static void emitPxorX1(Emit* e)         { eb(e,0x66); eb(e,0x0F); eb(e,0xEF); eb(e,0xC9); }
static void emitCqo(Emit* e)             { eb(e,0x48); eb(e,0x99); }
static void emitIdivR10(Emit* e)         { emitRex(e,1,0,RSCRATCH1); eb(e,0xF7); eb(e,(uint8_t)((3<<6)|(7<<3)|(RSCRATCH1&7))); }
static void emitAddRspImm(Emit* e, int32_t imm) { emitRex(e,1,0,RRSP); eb(e,0x81); eb(e,(uint8_t)((3<<6)|(0<<3)|4)); eb32(e,(uint32_t)imm); }
static void emitSubRspImm(Emit* e, int32_t imm) { emitRex(e,1,5,RRSP); eb(e,0x81); eb(e,(uint8_t)((3<<6)|(5<<3)|4)); eb32(e,(uint32_t)imm); }
static void emitRet(Emit* e) { eb(e,0xC3); }

/* condition codes (jcc) */
#define CC_O  0x0
#define CC_NE 0x5
#define CC_P  0xA
#define CC_L  0xC
#define CC_GE 0xD
#define CC_LE 0xE
#define CC_G  0xF
#define CC_B  0x2
#define CC_AE 0x3
#define CC_BE 0x6
#define CC_A  0x7
#define CC_E  0x4
#define CC_S  0x8
/* setcc equivalents */
#define SCC_E  0x04
#define SCC_L  0x0C
#define SCC_GE 0x0D
#define SCC_LE 0x0E
#define SCC_G  0x0F
#define SCC_B  0x02
#define SCC_AE 0x03
#define SCC_BE 0x06
#define SCC_A  0x07
#define SCC_NE 0x05

/* Copy one Value (16 bytes) between locations through R11. Never use
 * RSCRATCH1 here: it may BE one of the bases (baked entry pointers). */
#define RSCRATCH2 11
static void emitCopyValue(Emit* e, int dstBase, int32_t dstDisp, int srcBase, int32_t srcDisp) {
    emitLoad64(e, RSCRATCH2, srcBase, srcDisp);
    emitStore64(e, dstBase, dstDisp, RSCRATCH2);
    emitLoad64(e, RSCRATCH2, srcBase, srcDisp + 8);
    emitStore64(e, dstBase, dstDisp + 8, RSCRATCH2);
}

/* Store a constant-typed value at native slot d. */
static void emitStoreConstVal(Emit* e, int d, uint8_t type, uint64_t payload) {
    emitStoreImm32(e, RRSP, NAT_OFF(d), (uint32_t)type);
    emitMovImm64(e, RSCRATCH1, payload);
    emitStore64(e, RRSP, NAT_OFF_PL(d), RSCRATCH1);
}

/* Store RAX (already a 0/1 via setcc+movzx) as a BOOL payload at slot d. */
static void emitStoreBoolFromRax(Emit* e, int d) {
    emitStoreImm32(e, RRSP, NAT_OFF(d), (uint32_t)VAL_BOOL);
    emitStore64(e, RRSP, NAT_OFF_PL(d), RRAX);
}

#endif /* RUDY_JIT_X86_64 */

#if RUDY_JIT_X86_64
/* ------------------------------------------------------------------ */
/* Pass 1: static type simulation + validation                         */
/*                                                                     */
/* Fills g_meta[] with per-op typing decisions so pass 2 is a pure     */
/* code generator. Returns 1 ok, 0 reject (reason in g_jitRejectReason).*/
/* ------------------------------------------------------------------ */

typedef struct {
    int      depth;
    uint8_t  st[JIT_MAX_NATIVE_DEPTH];
    uint8_t  slotT[256];
    int      firstRead[256];
    int      firstWrite[256];
    /* per-name in-flight types for globals touched by the trace */
    ObjString* gvName[16];
    uint8_t   gvType[16];
    int       gvFirstRead[16];
    int       gvFirstWrite[16];
    int       gvCount;
} Sim;

/* Resolve (find-or-add) the in-flight type slot for a global name. */
static int simGvar(Sim* sim, ObjString* name) {
    for (int i = 0; i < sim->gvCount; i++)
        if (sim->gvName[i] == name) return i;
    if (sim->gvCount >= 16) return -1;
    sim->gvName[sim->gvCount] = name;
    sim->gvType[sim->gvCount] = (uint8_t)0xFF;
    sim->gvFirstRead[sim->gvCount] = -1;
    sim->gvFirstWrite[sim->gvCount] = -1;
    return sim->gvCount++;
}

typedef struct {
    uint8_t  op;      /* opcode */
    uint8_t  a, b;    /* slot index / var,stop / const idx (lo,hi) */
    uint8_t  ta, tb;  /* operand static types */
    uint8_t  res;     /* result static type */
    uint8_t  d0;      /* native depth at entry to this op */
    int32_t  guardOff; /* >= 0: runtime guard site (div/mod zero, NaN, guards) */
} OpMeta;

static OpMeta g_meta[JIT_MAX_TRACE_OPS];
static const char* g_jitRejectReason = NULL;

/* Side tables filled during validation, consumed by the emitter. */
static void* g_traceEntries[JIT_MAX_TRACE_OPS];   /* resolved Entry* per global op */
static uint8_t g_partTypes[JIT_MAX_TRACE_OPS][4];  /* CONCAT_LOCAL part types */
static int g_traceHasGlobals = 0;                   /* any baked Entry pointer? */

#define JREJ(msg) do { g_jitRejectReason = (msg); return 0; } while (0)

static int simPush(Sim* s, uint8_t t) {
    if (s->depth >= JIT_MAX_NATIVE_DEPTH) return 0;
    s->st[s->depth++] = t;
    return 1;
}

static int simPop(Sim* s, uint8_t* t) {
    if (s->depth <= 0) return 0;
    *t = s->st[--s->depth];
    return 1;
}

static int typeIsNum(uint8_t t) { return t == VAL_INT || t == VAL_FLOAT; }

/* Lazy snapshot: the first time the trace reads a slot, seed its in-flight
 * type from the live frame (the close state IS the next iteration's entry
 * state). 0xFF is the "not yet touched" marker. */
static uint8_t jitSlotType(Sim* sim, CallFrame* frame, uint8_t slot) {
    if (sim->slotT[slot] == (uint8_t)0xFF) {
        sim->slotT[slot] = (uint8_t)frame->slots[slot].type;
    }
    return sim->slotT[slot];
}

static int jitValidateTrace(ObjFunction* fn, CallFrame* closeFrame, uint32_t headerOff,
                            uint8_t guardSlots[256], uint8_t guardTypes[256], int* guardCount,
                            void* guardEntries[64], uint8_t guardEntryTypes[64], int* guardEntryCount,
                            int* hasGlobals) {
    int recCount = g_recCount;
    if (recCount < 2) JREJ("empty trace");
    if (g_recOps[0].off != headerOff) JREJ("header mismatch");
    for (int i = 1; i < recCount; i++) {
        if (g_recOps[i].off <= g_recOps[i - 1].off) JREJ("non-monotonic trace");
    }
    uint32_t lastOff = g_recOps[recCount - 1].off;
    uint32_t lastLen = g_recOps[recCount - 1].len;
    uint32_t backEnd = lastOff + lastLen;
    uint8_t lastOp = fn->chunk.code[lastOff];
    if (lastOp != OP_LOOP && lastOp != OP_INCR_LOOP) JREJ("trace not closed by back edge");

    Sim sim;
    sim.depth = 0;
    memset(sim.slotT, 0xFF, sizeof(sim.slotT));
    for (int i = 0; i < 256; i++) { sim.firstRead[i] = -1; sim.firstWrite[i] = -1; }
    sim.gvCount = 0;
    g_traceHasGlobals = 0;
    Table* globalsTable = (closeFrame->globals != NULL) ? closeFrame->globals : &vm.globals;

    for (int i = 0; i < recCount; i++) {
        uint32_t off = g_recOps[i].off;
        uint8_t  len = g_recOps[i].len;
        const uint8_t* ins = fn->chunk.code + off;
        uint8_t op = ins[0];
        OpMeta* m = &g_meta[i];
        memset(m, 0, sizeof(*m));
        m->op = op;
        m->guardOff = -1;
        m->d0 = (uint8_t)sim.depth;
        int d = sim.depth;

        switch (op) {
            case OP_NONE: case OP_TRUE: case OP_FALSE:
                m->res = (op == OP_NONE) ? (uint8_t)VAL_NONE : (uint8_t)VAL_BOOL;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            case OP_POP:
                if (!simPop(&sim, &m->ta)) JREJ("underflow");
                break;
            case OP_DUP: {
                if (d < 1) JREJ("underflow");
                m->ta = sim.st[d - 1];
                m->res = m->ta;
                if (!simPush(&sim, m->ta)) JREJ("depth overflow");
                break;
            }
            case OP_DUP_UNDER: {
                if (d < 2) JREJ("underflow");
                uint8_t a = sim.st[d - 2], b = sim.st[d - 1];
                sim.st[d - 2] = b; sim.st[d - 1] = a;
                m->ta = a; m->tb = b;
                if (!simPush(&sim, b)) JREJ("depth overflow");
                break;
            }
            case OP_DUP2: {
                if (d < 2) JREJ("underflow");
                uint8_t a = sim.st[d - 2], b = sim.st[d - 1];
                m->ta = a; m->tb = b;
                if (!simPush(&sim, a)) JREJ("depth overflow");
                if (!simPush(&sim, b)) JREJ("depth overflow");
                break;
            }
            case OP_SWAP: {
                if (d < 2) JREJ("underflow");
                uint8_t t = sim.st[d - 1];
                sim.st[d - 1] = sim.st[d - 2];
                sim.st[d - 2] = t;
                m->ta = sim.st[d - 1]; m->tb = sim.st[d - 2];
                break;
            }
            case OP_GET_LOCAL: case OP_GET_LOCAL_0: case OP_GET_LOCAL_1: case OP_GET_LOCAL_2:
            case OP_GET_LOCAL_3: case OP_GET_LOCAL_4: case OP_GET_LOCAL_5: case OP_GET_LOCAL_6:
            case OP_GET_LOCAL_7: {
                uint8_t slot = (op == OP_GET_LOCAL) ? ins[1] : (uint8_t)(op - OP_GET_LOCAL_0);
                m->a = slot;
                if (sim.firstRead[slot] < 0) sim.firstRead[slot] = i;
                m->ta = jitSlotType(&sim, closeFrame, slot);
                m->res = m->ta;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_SET_LOCAL: case OP_SET_LOCAL_0: case OP_SET_LOCAL_1: case OP_SET_LOCAL_2:
            case OP_SET_LOCAL_3: case OP_SET_LOCAL_4: case OP_SET_LOCAL_5: case OP_SET_LOCAL_6:
            case OP_SET_LOCAL_7:
            case OP_SET_LOCAL_POP: case OP_SET_LOCAL_POP_0: case OP_SET_LOCAL_POP_1:
            case OP_SET_LOCAL_POP_2: case OP_SET_LOCAL_POP_3: case OP_SET_LOCAL_POP_4:
            case OP_SET_LOCAL_POP_5: case OP_SET_LOCAL_POP_6: case OP_SET_LOCAL_POP_7: {
                uint8_t slot; int isPop;
                if (op >= OP_SET_LOCAL_0 && op <= OP_SET_LOCAL_7) { slot = (uint8_t)(op - OP_SET_LOCAL_0); isPop = 0; }
                else if (op >= OP_SET_LOCAL_POP_0 && op <= OP_SET_LOCAL_POP_7) { slot = (uint8_t)(op - OP_SET_LOCAL_POP_0); isPop = 1; }
                else if (op == OP_SET_LOCAL) { slot = ins[1]; isPop = 0; }
                else { slot = ins[1]; isPop = 1; }
                m->a = slot;
                uint8_t t;
                if (isPop) {
                    if (!simPop(&sim, &t)) JREJ("underflow");
                } else {
                    if (d < 1) JREJ("underflow");
                    t = sim.st[d - 1];
                }
                m->ta = t;
                sim.slotT[slot] = t;
                if (sim.firstWrite[slot] < 0) sim.firstWrite[slot] = i;
                break;
            }
            case OP_INCR_LOCAL: case OP_DECR_LOCAL: {
                uint8_t slot = ins[1];
                m->a = slot;
                if (sim.firstRead[slot] < 0) sim.firstRead[slot] = i;
                uint8_t t = jitSlotType(&sim, closeFrame, slot);
                if (!typeIsNum(t)) JREJ("non-numeric slot inc/dec");
                m->ta = t; m->res = t;
                if (sim.firstWrite[slot] < 0) sim.firstWrite[slot] = i;
                break;
            }
            case OP_GET_GLOBAL: case OP_GET_GLOBAL_16: {
                uint16_t idx = (op == OP_GET_GLOBAL) ? ins[1]
                                                    : (uint16_t)((ins[1] << 8) | ins[2]);
                if (idx >= (uint32_t)fn->chunk.constants.count) JREJ("const oob");
                Value nv = fn->chunk.constants.values[idx];
                if (!IS_OBJ(nv) || !IS_STRING(nv)) JREJ("global name not string");
                ObjString* name = AS_STRING(nv);
                int gi = simGvar(&sim, name);
                if (gi < 0) JREJ("too many globals in trace");
                Entry* entry = tableFindEntry(globalsTable, name);
                if (entry == NULL || entry->key == NULL) JREJ("undefined global");
                g_traceEntries[i] = (void*)entry;
                g_traceHasGlobals = 1;
                if (sim.gvFirstRead[gi] < 0) {
                    sim.gvFirstRead[gi] = i;
                    if (sim.gvType[gi] == (uint8_t)0xFF)
                        sim.gvType[gi] = (uint8_t)entry->value.type;
                }
                uint8_t t = sim.gvType[gi];
                if (t != VAL_INT && t != VAL_FLOAT && t != VAL_BOOL && t != VAL_NONE)
                    JREJ("global holds object");
                m->ta = t;
                m->res = t;
                m->a = (uint8_t)(idx & 0xFF);
                m->b = (uint8_t)(idx >> 8);
                if (!simPush(&sim, t)) JREJ("depth overflow");
                break;
            }
            case OP_SET_GLOBAL: case OP_SET_GLOBAL_16: {
                uint16_t idx = (op == OP_SET_GLOBAL) ? ins[1]
                                                    : (uint16_t)((ins[1] << 8) | ins[2]);
                if (idx >= (uint32_t)fn->chunk.constants.count) JREJ("const oob");
                Value nv = fn->chunk.constants.values[idx];
                if (!IS_OBJ(nv) || !IS_STRING(nv)) JREJ("global name not string");
                ObjString* name = AS_STRING(nv);
                int gi = simGvar(&sim, name);
                if (gi < 0) JREJ("too many globals in trace");
                Entry* entry = tableFindEntry(globalsTable, name);
                if (entry == NULL || entry->key == NULL) JREJ("undefined global");
                g_traceEntries[i] = (void*)entry;
                g_traceHasGlobals = 1;
                if (sim.gvFirstWrite[gi] < 0) sim.gvFirstWrite[gi] = i;
                if (d < 1) JREJ("underflow");
                sim.gvType[gi] = sim.st[d - 1];
                m->a = (uint8_t)(idx & 0xFF);
                m->b = (uint8_t)(idx >> 8);
                m->ta = sim.st[d - 1];
                break;
            }
            case OP_CONCAT_LOCAL: {
                uint8_t slot = ins[1];
                uint8_t cnt = ins[2];
                if (cnt == 0 || cnt > 4) JREJ("concat chain too long");
                if (d < cnt) JREJ("underflow");
                if (sim.firstRead[slot] < 0) sim.firstRead[slot] = i;
                uint8_t tacc = jitSlotType(&sim, closeFrame, slot);
                if (!typeIsNum(tacc)) JREJ("concat-left non-numeric");
                m->a = slot;
                m->b = cnt;
                m->ta = tacc;
                for (int j = 0; j < cnt; j++) {
                    uint8_t tp = sim.st[d - cnt + j];
                    if (!typeIsNum(tp)) JREJ("concat part non-numeric");
                    g_partTypes[i][j] = tp;
                    tacc = (tacc == VAL_INT && tp == VAL_INT) ? (uint8_t)VAL_INT
                                                              : (uint8_t)VAL_FLOAT;
                }
                sim.depth = d - cnt;
                m->res = tacc;
                if (!simPush(&sim, tacc)) JREJ("depth overflow");
                break;
            }
            case OP_CONSTANT: case OP_CONSTANT_16: {
                uint16_t idx = (op == OP_CONSTANT) ? ins[1] : (uint16_t)((ins[1] << 8) | ins[2]);
                if (idx >= (uint32_t)fn->chunk.constants.count) JREJ("const oob");
                m->a = (uint8_t)(idx & 0xFF);
                m->b = (uint8_t)(idx >> 8);
                Value v = fn->chunk.constants.values[idx];
                if (v.type != VAL_INT && v.type != VAL_FLOAT && v.type != VAL_BOOL && v.type != VAL_NONE)
                    JREJ("constant not traceable");
                m->res = (uint8_t)v.type;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_ADD: case OP_SUBTRACT: case OP_MULTIPLY: {
                uint8_t ta, tb;
                if (!simPop(&sim, &tb) || !simPop(&sim, &ta)) JREJ("underflow");
                if (ta == VAL_INT && tb == VAL_INT) m->res = (uint8_t)VAL_INT;
                else if (typeIsNum(ta) && typeIsNum(tb)) m->res = (uint8_t)VAL_FLOAT;
                else JREJ("non-numeric arith");
                m->ta = ta; m->tb = tb;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_DIVIDE: {
                uint8_t ta, tb;
                if (!simPop(&sim, &tb) || !simPop(&sim, &ta)) JREJ("underflow");
                if ((ta == VAL_INT && tb == VAL_INT) || (ta == VAL_FLOAT && tb == VAL_FLOAT)) {
                    m->res = (uint8_t)VAL_FLOAT;
                    m->guardOff = (int32_t)off;   /* division-by-zero guard */
                } else JREJ("unsupported divide types");
                m->ta = ta; m->tb = tb;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_MODULO: {
                uint8_t ta, tb;
                if (!simPop(&sim, &tb) || !simPop(&sim, &ta)) JREJ("underflow");
                if (ta == VAL_INT && tb == VAL_INT) {
                    m->res = (uint8_t)VAL_INT;
                    m->guardOff = (int32_t)off;   /* modulo-by-zero guard */
                } else JREJ("unsupported modulo types");
                m->ta = ta; m->tb = tb;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_EQUAL: case OP_NOT_EQUAL:
            case OP_GREATER: case OP_GREATER_EQUAL: case OP_LESS: case OP_LESS_EQUAL: {
                uint8_t ta, tb;
                if (!simPop(&sim, &tb) || !simPop(&sim, &ta)) JREJ("underflow");
                if (!typeIsNum(ta) || !typeIsNum(tb)) JREJ("non-numeric compare");
                m->ta = ta; m->tb = tb;
                m->res = (uint8_t)VAL_BOOL;
                m->guardOff = (int32_t)off;  /* NaN parallel-exit for float compares */
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_NOT: {
                uint8_t t;
                if (!simPop(&sim, &t)) JREJ("underflow");
                if (t != VAL_BOOL && t != VAL_INT) JREJ("NOT on non-scalar");
                m->ta = t;
                m->res = (uint8_t)VAL_BOOL;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_NEGATE: {
                uint8_t t;
                if (!simPop(&sim, &t)) JREJ("underflow");
                if (!typeIsNum(t)) JREJ("negate non-number");
                m->ta = t; m->res = t;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_ADD_INT_1: case OP_SUB_INT_1: case OP_SUB_INT_2: {
                uint8_t t;
                if (!simPop(&sim, &t)) JREJ("underflow");
                if (!typeIsNum(t)) JREJ("const-fold op on non-number");
                m->ta = t; m->res = t;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_LESS_INT_2: {
                uint8_t t;
                if (!simPop(&sim, &t)) JREJ("underflow");
                if (!typeIsNum(t)) JREJ("LESS_INT_2 non-number");
                m->ta = t;
                m->res = (uint8_t)VAL_BOOL;
                m->guardOff = (int32_t)off;
                if (!simPush(&sim, m->res)) JREJ("depth overflow");
                break;
            }
            case OP_JUMP:
                JREJ("internal unconditional jump");
            case OP_JUMP_IF_FALSE: case OP_JUMP_IF_TRUE: case OP_POP_JUMP_IF_FALSE: {
                uint32_t tgt = off + len + (uint32_t)((ins[1] << 8) | ins[2]);
                if (tgt < backEnd) JREJ("jump target inside loop");
                if (d < 1) JREJ("underflow");
                uint8_t t = sim.st[d - 1];
                if (t != VAL_BOOL && t != VAL_INT) JREJ("truthy test on non-scalar");
                m->ta = t;
                if (op == OP_POP_JUMP_IF_FALSE) sim.depth = d - 1;
                break;
            }
            case OP_JUMP_IF_NOT_GREATER: case OP_JUMP_IF_NOT_LESS:
            case OP_JUMP_IF_NOT_GREATER_EQUAL: case OP_JUMP_IF_NOT_LESS_EQUAL: {
                uint32_t tgt = off + len + (uint32_t)((ins[1] << 8) | ins[2]);
                if (tgt < backEnd) JREJ("fused jump target inside loop");
                uint8_t ta, tb;
                if (!simPop(&sim, &tb) || !simPop(&sim, &ta)) JREJ("underflow");
                if (!typeIsNum(ta) || !typeIsNum(tb)) JREJ("fused jump non-numeric");
                m->ta = ta; m->tb = tb;
                m->guardOff = (int32_t)off;
                break;
            }
            case OP_JUMP_IF_NOT_EQUAL: {
                uint32_t tgt = off + len + (uint32_t)((ins[1] << 8) | ins[2]);
                if (tgt < backEnd) JREJ("fused jump target inside loop");
                uint8_t ta, tb;
                if (!simPop(&sim, &tb) || !simPop(&sim, &ta)) JREJ("underflow");
                if (!((ta == VAL_INT && tb == VAL_INT) || (ta == VAL_BOOL && tb == VAL_BOOL)))
                    JREJ("fused eq unsupported types");
                m->ta = ta; m->tb = tb;
                m->guardOff = (int32_t)off;
                break;
            }
            case OP_JUMP_IF_NOT_LESS_INT_2: {
                uint32_t tgt = off + len + (uint32_t)((ins[1] << 8) | ins[2]);
                if (tgt < backEnd) JREJ("jump target inside loop");
                uint8_t t;
                if (!simPop(&sim, &t)) JREJ("underflow");
                if (!typeIsNum(t)) JREJ("JIF_NOT_LESS_INT_2 non-number");
                m->ta = t;
                m->guardOff = (int32_t)off;
                break;
            }
            case OP_FOR_RANGE_NEXT: {
                if (i != 0) JREJ("FOR_RANGE_NEXT not at header");
                uint32_t tgt = off + len + (uint32_t)((ins[3] << 8) | ins[4]);
                if (tgt < backEnd) JREJ("for-range exit target inside loop");
                uint8_t varSlot = ins[1], stopSlot = ins[2];
                m->a = varSlot; m->b = stopSlot;
                if (sim.firstRead[varSlot] < 0) sim.firstRead[varSlot] = i;
                if (sim.firstRead[stopSlot] < 0) sim.firstRead[stopSlot] = i;
                if (jitSlotType(&sim, closeFrame, varSlot) != VAL_INT ||
                    jitSlotType(&sim, closeFrame, stopSlot) != VAL_INT)
                    JREJ("for-range slots not int");
                break;
            }
            case OP_INCR_LOOP: {
                if (i != recCount - 1) JREJ("INCR_LOOP not at end");
                if (d != 0) JREJ("unbalanced depth at back edge");
                uint32_t tgt = off + len - (uint32_t)((ins[3] << 8) | ins[4]);
                if (tgt != headerOff) JREJ("INCR_LOOP target mismatch");
                uint8_t varSlot = ins[1], stopSlot = ins[2];
                m->a = varSlot; m->b = stopSlot;
                if (sim.firstRead[varSlot] < 0) sim.firstRead[varSlot] = i;
                if (sim.firstRead[stopSlot] < 0) sim.firstRead[stopSlot] = i;
                if (jitSlotType(&sim, closeFrame, varSlot) != VAL_INT ||
                    jitSlotType(&sim, closeFrame, stopSlot) != VAL_INT)
                    JREJ("incr-loop slots not int");
                if (sim.firstWrite[varSlot] < 0) sim.firstWrite[varSlot] = i;
                break;
            }
            case OP_LOOP: {
                if (i != recCount - 1) JREJ("LOOP not at end");
                if (d != 0) JREJ("unbalanced depth at back edge");
                break;
            }
            default:
                JREJ("opcode not in allow-list");
        }
        if (sim.depth < 0) JREJ("negative depth");
    }

    if (sim.depth != 0) JREJ("final depth not zero");

    /* Entry guard list: slots read no later than they are written in the
     * trace (firstRead == firstWrite counts: INCR/DECR_LOCAL both reads and
     * writes the slot in one op, so its entry type still matters). The type
     * snapshot comes from the live frame at close time (which is the entry
     * state of the next iteration); the trace must leave the type fixed. */
    int nGuard = 0;
    for (int s = 0; s < 256; s++) {
        if (sim.firstRead[s] < 0) continue;
        int wr = (sim.firstWrite[s] < 0) ? INT32_MAX : sim.firstWrite[s];
        if (sim.firstRead[s] <= wr) {
            uint8_t t = (uint8_t)closeFrame->slots[s].type;
            if (t != VAL_INT && t != VAL_FLOAT && t != VAL_BOOL && t != VAL_NONE)
                JREJ("live-in slot holds object");
            if (sim.slotT[s] != t) JREJ("slot type not loop-stable");
            guardSlots[nGuard] = (uint8_t)s;
            guardTypes[nGuard] = t;
            nGuard++;
        }
    }
    *guardCount = nGuard;

    /* Global guards: names read no later than written in the trace; the
     * snapshot type comes from the resolved entry, and the trace must
     * leave the type fixed (writes inside the trace set gvType, and the
     * fixpoint check applies). */
    int nG = 0;
    for (int g = 0; g < sim.gvCount; g++) {
        int wr = (sim.gvFirstWrite[g] < 0) ? INT32_MAX : sim.gvFirstWrite[g];
        if (sim.gvFirstRead[g] < 0) continue;
        if (sim.gvFirstRead[g] > wr) continue;   /* write precedes first read */
        Entry* entry = tableFindEntry(globalsTable, sim.gvName[g]);
        if (entry == NULL || entry->key == NULL) JREJ("undefined global (guard)");
        uint8_t t = (uint8_t)entry->value.type;
        if (t != VAL_INT && t != VAL_FLOAT && t != VAL_BOOL && t != VAL_NONE)
            JREJ("live-in global holds object");
        if (sim.gvType[g] != t) JREJ("global type not loop-stable");
        guardEntries[nG] = (void*)((uint8_t*)entry + 8);   /* &entry->value */
        guardEntryTypes[nG] = t;
        nG++;
        if (nG >= 64) JREJ("too many guarded globals");
    }
    *guardEntryCount = nG;
    *hasGlobals = g_traceHasGlobals;
    return 1;
}
#endif /* RUDY_JIT_X86_64 */

#if RUDY_JIT_X86_64
/* ------------------------------------------------------------------ */
/* Pass 2: pure code generation from g_meta[]                          */
/*                                                                     */
/* Native ABI (SysV / Win64):                                          */
/*   arg1 = Value* slots          (frame->slots)                       */
/*   arg2 = Value* stackTop       (vm.stackTop at entry, depth 0)      */
/*   arg3 = uint8_t** exitIpOut   (receives resume pc)                 */
/*   ret  = uint64_t depth at the side exit (natives already flushed)  */
/*   Native stack slots: [rsp + d*16] after `sub rsp, JIT_FRAME_SZ`.    */
/*   Callee-saved registers are never touched (only rax/rcx/rdx/rsi/  */
/*   rdi/r8/r10/xmm0/xmm1 — all caller-saved on both ABIs).            */
/* ------------------------------------------------------------------ */

typedef struct {
    uint32_t pcOff;     /* bytecode offset to resume at */
    uint32_t depth;     /* native depth to flush to the VM stack */
    size_t   patchAt;   /* jcc patch site (SIZE_MAX = fallthrough) */
} ExitSite;

static ExitSite g_exits[JIT_MAX_EXITS];
static int      g_exitCount;
static int      g_traceCompileHasGlobals = 0;   /* set by jitCompileTrace, read by jitFinishRecording */

static int exitAdd(uint32_t pcOff, uint32_t depth, size_t patchAt) {
    if (g_exitCount >= JIT_MAX_EXITS) return 0;
    g_exits[g_exitCount].pcOff = pcOff;
    g_exits[g_exitCount].depth = depth;
    g_exits[g_exitCount].patchAt = patchAt;
    g_exitCount++;
    return 1;
}

static uint64_t jitDoubleBits(double d) {
    union { double d; uint64_t u; } cvt;
    cvt.d = d;
    return cvt.u;
}

/* Runtime debug dump (RUDY_JIT_DEBUG=1) — stderr, interpreter-neutral. */
static int g_jitDebugInit = 0;
static int g_jitDebug = 0;
static int jitDebugEnabled(void) {
    if (!g_jitDebugInit) {
        g_jitDebugInit = 1;
        const char* e = getenv("RUDY_JIT_DEBUG");
        g_jitDebug = (e != NULL && e[0] != '\0' && e[0] != '0');
    }
    return g_jitDebug;
}

static void jitDebugDumpCode(const char* tag, uint32_t headerOff, const uint8_t* page, size_t len) {
    if (!jitDebugEnabled()) return;
    fprintf(stderr, "[jit] %s header=%u len=%zu\n", tag, headerOff, len);
    for (size_t i = 0; i < len; i += 16) {
        fprintf(stderr, "[jit]   %04zx:", i);
        for (size_t k = 0; k < 16 && i + k < len; k++) fprintf(stderr, " %02x", page[i + k]);
        fprintf(stderr, "\n");
    }
}

/* Load a scalar operand of static type t from native slot d into xmm0
 * (converting INT to double when needed). */
static void emitLoadXmm0(Emit* e, int d, uint8_t t) {
    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d));
    if (t == VAL_INT) emitCvtsi2sdX0R10(e);
    else emitMovqX0FromR10(e);
}

static void emitLoadXmm1(Emit* e, int d, uint8_t t) {
    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d));
    if (t == VAL_INT) emitCvtsi2sdX1R10(e);
    else emitMovqX1FromR10(e);
}

/* Returns 1 on success, 0 on overflow/exhausted exit sites. */
static int jitEmitBody(Emit* e, ObjFunction* fn, uint32_t headerOff) {
    (void)headerOff;   /* only read by the RUDY_JIT_DEBUG dump below */
    int hasFallExit = 0;
    size_t fallJmpAt = 0;
    /* INCR_LOOP-terminated loops commit a counter increment at the back
     * edge, so the trace must ROTATE: increment+test first, then the body.
     * Entering at the body instead would re-process the iteration the
     * interpreter already ran. OP_LOOP-terminated (while) loops are pure
     * jumps and stay in natural order. */
    int rotated = (g_recCount > 0 && g_meta[g_recCount - 1].op == OP_INCR_LOOP);
    size_t traceTop;

    if (rotated) {
        const OpMeta* m = &g_meta[g_recCount - 1];
        uint32_t incOff = g_recOps[g_recCount - 1].off;
        traceTop = e->len;
        emitLoad64(e, RRAX, REG_SLOTS, SLOT_OFF_PL(m->a));
        emitInc64(e, RRAX);
        emitStore64(e, REG_SLOTS, SLOT_OFF_PL(m->a), RRAX);
        emitCmpRM(e, RRAX, REG_SLOTS, SLOT_OFF_PL(m->b));
        size_t jl = emitJcc(e, CC_L);            /* jl bodyStart */
        fallJmpAt = emitJmp32(e);                 /* exhausted: fall through to exit */
        if (!exitAdd(incOff + g_recOps[g_recCount - 1].len, 0, (size_t)-1)) return 0;
        hasFallExit = 1;
        patch32(e, jl, e->len);                   /* bodyStart lands here */
    } else {
        traceTop = e->len;
    }

    for (int i = 0; i < g_recCount - (rotated ? 1 : 0); i++) {
        const OpMeta* m = &g_meta[i];
        uint32_t off = g_recOps[i].off;
        int d = m->d0;
        uint8_t op = m->op;

        switch (op) {
            case OP_NONE:
                emitStoreConstVal(e, d, VAL_NONE, 0);
                break;
            case OP_TRUE:
                emitStoreConstVal(e, d, VAL_BOOL, 1);
                break;
            case OP_FALSE:
                emitStoreConstVal(e, d, VAL_BOOL, 0);
                break;
            case OP_POP:
                break; /* depth drops implicitly */
            case OP_DUP:
                emitCopyValue(e, RRSP, NAT_OFF(d), RRSP, NAT_OFF(d - 1));
                break;
            case OP_DUP_UNDER:
                /* [.., a, b] -> [.., b, a, b]; scratch slots d and d+1 */
                emitCopyValue(e, RRSP, NAT_OFF(d), RRSP, NAT_OFF(d - 1));     /* t1 = b */
                emitCopyValue(e, RRSP, NAT_OFF(d + 1), RRSP, NAT_OFF(d - 2)); /* t2 = a */
                emitCopyValue(e, RRSP, NAT_OFF(d - 2), RRSP, NAT_OFF(d));     /* (d-2) = b */
                emitCopyValue(e, RRSP, NAT_OFF(d - 1), RRSP, NAT_OFF(d + 1)); /* (d-1) = a */
                break;
            case OP_DUP2:
                emitCopyValue(e, RRSP, NAT_OFF(d), RRSP, NAT_OFF(d - 2));
                emitCopyValue(e, RRSP, NAT_OFF(d + 1), RRSP, NAT_OFF(d - 1));
                break;
            case OP_SWAP: {
                emitLoad64(e, RRAX, RRSP, NAT_OFF(d - 1));
                emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF(d - 2));
                emitStore64(e, RRSP, NAT_OFF(d - 2), RRAX);
                emitStore64(e, RRSP, NAT_OFF(d - 1), RSCRATCH1);
                emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 1));
                emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 2));
                emitStore64(e, RRSP, NAT_OFF_PL(d - 2), RRAX);
                emitStore64(e, RRSP, NAT_OFF_PL(d - 1), RSCRATCH1);
                break;
            }
            case OP_GET_LOCAL: case OP_GET_LOCAL_0: case OP_GET_LOCAL_1: case OP_GET_LOCAL_2:
            case OP_GET_LOCAL_3: case OP_GET_LOCAL_4: case OP_GET_LOCAL_5: case OP_GET_LOCAL_6:
            case OP_GET_LOCAL_7:
                emitCopyValue(e, RRSP, NAT_OFF(d), REG_SLOTS, SLOT_OFF(m->a));
                break;
            case OP_SET_LOCAL: case OP_SET_LOCAL_0: case OP_SET_LOCAL_1: case OP_SET_LOCAL_2:
            case OP_SET_LOCAL_3: case OP_SET_LOCAL_4: case OP_SET_LOCAL_5: case OP_SET_LOCAL_6:
            case OP_SET_LOCAL_7:
            case OP_SET_LOCAL_POP: case OP_SET_LOCAL_POP_0: case OP_SET_LOCAL_POP_1:
            case OP_SET_LOCAL_POP_2: case OP_SET_LOCAL_POP_3: case OP_SET_LOCAL_POP_4:
            case OP_SET_LOCAL_POP_5: case OP_SET_LOCAL_POP_6: case OP_SET_LOCAL_POP_7:
                emitCopyValue(e, REG_SLOTS, SLOT_OFF(m->a), RRSP, NAT_OFF(d - 1));
                break;
            case OP_INCR_LOCAL: case OP_DECR_LOCAL: {
                if (m->ta == VAL_INT) {
                    emitLoad64(e, RSCRATCH1, REG_SLOTS, SLOT_OFF_PL(m->a));
                    if (op == OP_INCR_LOCAL) emitInc64(e, RSCRATCH1);
                    else emitDec64(e, RSCRATCH1);
                    emitStore64(e, REG_SLOTS, SLOT_OFF_PL(m->a), RSCRATCH1);
                } else {
                    emitLoad64(e, RSCRATCH1, REG_SLOTS, SLOT_OFF_PL(m->a));
                    emitMovqX0FromR10(e);
                    emitMovImm64(e, RSCRATCH1, jitDoubleBits(1.0));
                    emitMovqX1FromR10(e);
                    if (op == OP_INCR_LOCAL) emitAddsdX0X1(e);
                    else emitSubsdX0X1(e);
                    emitMovqR10FromX0(e);
                    emitStore64(e, REG_SLOTS, SLOT_OFF_PL(m->a), RSCRATCH1);
                }
                break;
            }
            case OP_CONSTANT: case OP_CONSTANT_16: {
                uint16_t idx = (uint16_t)(m->a | (m->b << 8));
                Value v = fn->chunk.constants.values[idx];
                uint64_t payload = 0;
                if (v.type == VAL_INT) payload = (uint64_t)v.as.integer;
                else if (v.type == VAL_FLOAT) payload = jitDoubleBits(v.as.number);
                else payload = v.as.boolean ? 1 : 0;
                emitStoreConstVal(e, d, m->res, payload);
                break;
            }
            case OP_GET_GLOBAL: case OP_GET_GLOBAL_16: {
                /* baked resolved entry; value re-read every iteration */
                emitMovImm64(e, RSCRATCH1, (uint64_t)(uintptr_t)g_traceEntries[i]);
                emitCopyValue(e, RRSP, NAT_OFF(d), RSCRATCH1, 8);
                break;
            }
            case OP_SET_GLOBAL: case OP_SET_GLOBAL_16: {
                /* peek semantics: interpreter keeps the value on the stack */
                emitMovImm64(e, RSCRATCH1, (uint64_t)(uintptr_t)g_traceEntries[i]);
                emitCopyValue(e, RSCRATCH1, 8, RRSP, NAT_OFF(d - 1));
                break;
            }
            case OP_CONCAT_LOCAL: {
                /* left(slots[slot]) + p0 + p1 + ...; parts at natives[d-cnt..d-1);
                 * result replaces the part region; scratch slot d saves p0. */
                int cnt = m->b;
                int acc = d - cnt;
                emitCopyValue(e, RRSP, NAT_OFF(d), RRSP, NAT_OFF(acc));      /* save p0 */
                emitCopyValue(e, RRSP, NAT_OFF(acc), REG_SLOTS, SLOT_OFF(m->a)); /* acc = left */
                uint8_t tacc = m->ta;
                for (int j = 0; j < cnt; j++) {
                    int partSlot = (j == 0) ? d : (acc + j);
                    uint8_t tp = g_partTypes[i][j];
                    if (tacc == VAL_INT && tp == VAL_INT) {
                        emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(acc));
                        emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(partSlot));
                        emitOpRR(e, 0x01, RSCRATCH1, RRAX);
                        emitStoreImm32(e, RRSP, NAT_OFF(acc), (uint32_t)VAL_INT);
                        emitStore64(e, RRSP, NAT_OFF_PL(acc), RRAX);
                    } else {
                        emitLoadXmm0(e, acc, tacc);
                        emitLoadXmm1(e, partSlot, tp);
                        emitAddsdX0X1(e);
                        emitMovqR10FromX0(e);
                        emitStoreImm32(e, RRSP, NAT_OFF(acc), (uint32_t)VAL_FLOAT);
                        emitStore64(e, RRSP, NAT_OFF_PL(acc), RSCRATCH1);
                        tacc = (uint8_t)VAL_FLOAT;
                    }
                }
                break;
            }
            case OP_ADD: case OP_SUBTRACT: case OP_MULTIPLY: {
                if (m->ta == VAL_INT && m->tb == VAL_INT) {
                    emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 2));
                    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                    if (op == OP_ADD) emitOpRR(e, 0x01, RSCRATCH1, RRAX);
                    else if (op == OP_SUBTRACT) emitOpRR(e, 0x29, RSCRATCH1, RRAX);
                    else emitImulRR(e, RRAX, RSCRATCH1);
                    emitStoreImm32(e, RRSP, NAT_OFF(d - 2), (uint32_t)VAL_INT);
                    emitStore64(e, RRSP, NAT_OFF_PL(d - 2), RRAX);
                } else {
                    emitLoadXmm0(e, d - 2, m->ta);
                    emitLoadXmm1(e, d - 1, m->tb);
                    if (op == OP_ADD) emitAddsdX0X1(e);
                    else if (op == OP_SUBTRACT) emitSubsdX0X1(e);
                    else emitMulsdX0X1(e);
                    emitMovqR10FromX0(e);
                    emitStoreImm32(e, RRSP, NAT_OFF(d - 2), (uint32_t)VAL_FLOAT);
                    emitStore64(e, RRSP, NAT_OFF_PL(d - 2), RSCRATCH1);
                }
                break;
            }
            case OP_DIVIDE: {
                if (m->ta == VAL_INT && m->tb == VAL_INT) {
                    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                    emitOpRR(e, 0x85, RSCRATCH1, RSCRATCH1);
                    size_t jz = emitJcc(e, CC_E);
                    if (!exitAdd(off, (uint32_t)d, jz)) return 0;
                    emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 2));
                    emitCqo(e);
                    emitIdivR10(e);
                    emitCvtsi2sdX0Rax(e);
                    emitMovqR10FromX0(e);
                    emitStoreImm32(e, RRSP, NAT_OFF(d - 2), (uint32_t)VAL_FLOAT);
                    emitStore64(e, RRSP, NAT_OFF_PL(d - 2), RSCRATCH1);
                } else {
                    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                    emitMovqX0FromR10(e);
                    emitPxorX1(e);
                    emitUcomisdX0X1(e);
                    size_t jz = emitJcc(e, CC_E);
                    if (!exitAdd(off, (uint32_t)d, jz)) return 0;
                    emitLoadXmm0(e, d - 2, m->ta);
                    emitLoadXmm1(e, d - 1, m->tb);
                    emitDivsdX0X1(e);
                    emitMovqR10FromX0(e);
                    emitStoreImm32(e, RRSP, NAT_OFF(d - 2), (uint32_t)VAL_FLOAT);
                    emitStore64(e, RRSP, NAT_OFF_PL(d - 2), RSCRATCH1);
                }
                break;
            }
            case OP_MODULO: {
                emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                emitOpRR(e, 0x85, RSCRATCH1, RSCRATCH1);
                size_t jz = emitJcc(e, CC_E);
                if (!exitAdd(off, (uint32_t)d, jz)) return 0;
                /* KI-9: x86 IDIV truncates, Python % follows the divisor's
                 * sign. Side-exit to the interpreter (floor-correct there)
                 * whenever either operand is negative; the native path keeps
                 * handling the common non-negative case. */
                emitOpRR(e, 0x85, RSCRATCH1, RSCRATCH1);   /* test b, b */
                size_t jsb = emitJcc(e, CC_S);
                if (!exitAdd(off, (uint32_t)d, jsb)) return 0;
                emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 2));
                emitOpRR(e, 0x85, RRAX, RRAX);             /* test a, a */
                size_t jsa = emitJcc(e, CC_S);
                if (!exitAdd(off, (uint32_t)d, jsa)) return 0;
                emitCqo(e);
                emitIdivR10(e);
                emitStoreImm32(e, RRSP, NAT_OFF(d - 2), (uint32_t)VAL_INT);
                emitStore64(e, RRSP, NAT_OFF_PL(d - 2), 2 /* rdx */);
                break;
            }
            case OP_EQUAL: case OP_NOT_EQUAL:
            case OP_GREATER: case OP_GREATER_EQUAL: case OP_LESS: case OP_LESS_EQUAL: {
                uint8_t scc;
                if (op == OP_GREATER) scc = (m->ta == VAL_INT && m->tb == VAL_INT) ? SCC_G : SCC_A;
                else if (op == OP_GREATER_EQUAL) scc = (m->ta == VAL_INT && m->tb == VAL_INT) ? SCC_GE : SCC_AE;
                else if (op == OP_LESS) scc = (m->ta == VAL_INT && m->tb == VAL_INT) ? SCC_L : SCC_B;
                else if (op == OP_LESS_EQUAL) scc = (m->ta == VAL_INT && m->tb == VAL_INT) ? SCC_LE : SCC_BE;
                else if (op == OP_EQUAL) scc = SCC_E;
                else scc = SCC_NE;
                if (m->ta == VAL_INT && m->tb == VAL_INT) {
                    emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 2));
                    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                    emitOpRR(e, 0x39, RSCRATCH1, RRAX);
                } else {
                    emitLoadXmm0(e, d - 2, m->ta);
                    emitLoadXmm1(e, d - 1, m->tb);
                    emitUcomisdX0X1(e);
                    size_t jp = emitJcc(e, CC_P);
                    if (!exitAdd(off, (uint32_t)d, jp)) return 0;
                }
                emitSetccAl(e, scc);
                emitStoreBoolFromRax(e, d - 2);
                break;
            }
            case OP_NOT:
                emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 1));
                emitOpRR(e, 0x85, RRAX, RRAX);
                emitSetccAl(e, SCC_E);
                emitStoreBoolFromRax(e, d - 1);
                break;
            case OP_NEGATE:
                if (m->ta == VAL_INT) {
                    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                    emitNeg64(e, RSCRATCH1);
                    emitStoreImm32(e, RRSP, NAT_OFF(d - 1), (uint32_t)VAL_INT);
                    emitStore64(e, RRSP, NAT_OFF_PL(d - 1), RSCRATCH1);
                } else {
                    emitMovImm64(e, RSCRATCH1, 0x8000000000000000ULL);
                    emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 1));
                    emitOpRR(e, 0x31, RSCRATCH1, RRAX);
                    emitStoreImm32(e, RRSP, NAT_OFF(d - 1), (uint32_t)VAL_FLOAT);
                    emitStore64(e, RRSP, NAT_OFF_PL(d - 1), RRAX);
                }
                break;
            case OP_ADD_INT_1: case OP_SUB_INT_1: case OP_SUB_INT_2: {
                double delta = (op == OP_ADD_INT_1) ? 1.0 : ((op == OP_SUB_INT_1) ? -1.0 : -2.0);
                if (m->ta == VAL_INT) {
                    emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 1));
                    if (op == OP_ADD_INT_1) emitInc64(e, RRAX);
                    else if (op == OP_SUB_INT_1) emitDec64(e, RRAX);
                    else emitAluImmRax(e, 0x83, 5, 2);
                    emitStoreImm32(e, RRSP, NAT_OFF(d - 1), (uint32_t)VAL_INT);
                    emitStore64(e, RRSP, NAT_OFF_PL(d - 1), RRAX);
                } else {
                    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                    emitMovqX0FromR10(e);
                    emitMovImm64(e, RSCRATCH1, jitDoubleBits(delta));
                    emitMovqX1FromR10(e);
                    if (op == OP_ADD_INT_1) emitAddsdX0X1(e);
                    else emitSubsdX0X1(e);
                    emitMovqR10FromX0(e);
                    emitStoreImm32(e, RRSP, NAT_OFF(d - 1), (uint32_t)VAL_FLOAT);
                    emitStore64(e, RRSP, NAT_OFF_PL(d - 1), RSCRATCH1);
                }
                break;
            }
            case OP_LESS_INT_2:
                if (m->ta == VAL_INT) {
                    emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 1));
                    emitAluImmRax(e, 0x83, 7, 2);
                    emitSetccAl(e, SCC_L);
                } else {
                    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                    emitMovqX0FromR10(e);
                    emitMovImm64(e, RSCRATCH1, jitDoubleBits(2.0));
                    emitMovqX1FromR10(e);
                    emitUcomisdX0X1(e);
                    size_t jp = emitJcc(e, CC_P);
                    if (!exitAdd(off, (uint32_t)d, jp)) return 0;
                    emitSetccAl(e, SCC_B);
                }
                emitStoreBoolFromRax(e, d - 1);
                break;
            case OP_JUMP_IF_FALSE: case OP_JUMP_IF_TRUE: case OP_POP_JUMP_IF_FALSE: {
                uint8_t cc = (op == OP_JUMP_IF_FALSE || op == OP_POP_JUMP_IF_FALSE) ? CC_E : CC_NE;
                emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 1));
                emitOpRR(e, 0x85, RRAX, RRAX);
                size_t jc = emitJcc(e, cc);
                if (!exitAdd(off, (uint32_t)d, jc)) return 0;
                break;
            }
            case OP_JUMP_IF_NOT_GREATER: case OP_JUMP_IF_NOT_LESS:
            case OP_JUMP_IF_NOT_GREATER_EQUAL: case OP_JUMP_IF_NOT_LESS_EQUAL: {
                uint8_t cc;
                if (op == OP_JUMP_IF_NOT_GREATER) cc = (m->ta == VAL_INT && m->tb == VAL_INT) ? CC_LE : CC_BE;
                else if (op == OP_JUMP_IF_NOT_LESS) cc = (m->ta == VAL_INT && m->tb == VAL_INT) ? CC_GE : CC_AE;
                else if (op == OP_JUMP_IF_NOT_GREATER_EQUAL) cc = (m->ta == VAL_INT && m->tb == VAL_INT) ? CC_L : CC_B;
                else cc = (m->ta == VAL_INT && m->tb == VAL_INT) ? CC_G : CC_A;
                if (m->ta == VAL_INT && m->tb == VAL_INT) {
                    emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 2));
                    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                    emitOpRR(e, 0x39, RSCRATCH1, RRAX);
                } else {
                    emitLoadXmm0(e, d - 2, m->ta);
                    emitLoadXmm1(e, d - 1, m->tb);
                    emitUcomisdX0X1(e);
                    size_t jp = emitJcc(e, CC_P);
                    if (!exitAdd(off, (uint32_t)d, jp)) return 0;
                }
                size_t jc = emitJcc(e, cc);
                if (!exitAdd(off, (uint32_t)d, jc)) return 0;
                break;
            }
            case OP_JUMP_IF_NOT_EQUAL: {
                emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 2));
                emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                emitOpRR(e, 0x39, RSCRATCH1, RRAX);
                size_t jc = emitJcc(e, CC_NE);
                if (!exitAdd(off, (uint32_t)d, jc)) return 0;
                break;
            }
            case OP_JUMP_IF_NOT_LESS_INT_2:
                if (m->ta == VAL_INT) {
                    emitLoad64(e, RRAX, RRSP, NAT_OFF_PL(d - 1));
                    emitAluImmRax(e, 0x83, 7, 2);
                    size_t jc = emitJcc(e, CC_GE);
                    if (!exitAdd(off, (uint32_t)d, jc)) return 0;
                } else {
                    emitLoad64(e, RSCRATCH1, RRSP, NAT_OFF_PL(d - 1));
                    emitMovqX0FromR10(e);
                    emitMovImm64(e, RSCRATCH1, jitDoubleBits(2.0));
                    emitMovqX1FromR10(e);
                    emitUcomisdX0X1(e);
                    size_t jp = emitJcc(e, CC_P);
                    if (!exitAdd(off, (uint32_t)d, jp)) return 0;
                    size_t jc = emitJcc(e, CC_AE);
                    if (!exitAdd(off, (uint32_t)d, jc)) return 0;
                }
                break;
            case OP_FOR_RANGE_NEXT: {
                emitLoad64(e, RRAX, REG_SLOTS, SLOT_OFF_PL(m->a));
                emitCmpRM(e, RRAX, REG_SLOTS, SLOT_OFF_PL(m->b));
                size_t jc = emitJcc(e, CC_GE);
                if (!exitAdd(off, (uint32_t)d, jc)) return 0;
                break;
            }
            case OP_INCR_LOOP:
                /* handled by the rotated prologue (validator guarantees it
                 * is the last recorded op); unreachable here. */
                return 0;
            case OP_LOOP: {
                size_t jl = emitJmp32(e);
                patch32(e, jl, traceTop);
                break;
            }
            default:
                return 0;
        }
        if (e->overflow) return 0;
    }

    if (rotated) {
        size_t back = emitJmp32(e);
        patch32(e, back, traceTop);
        if (e->overflow) return 0;
    }

    /* trampolines: jcc-exits first (patch sites), then the fallthrough exit */
    size_t fallTrampAt = 0;
    int fallIdx = -1;
    for (int x = 0; x < g_exitCount; x++) {
        if (g_exits[x].patchAt == (size_t)-1) { fallIdx = x; continue; }
        patch32(e, g_exits[x].patchAt, e->len);
        for (uint32_t v = 0; v < g_exits[x].depth; v++)
            emitCopyValue(e, REG_RSTACK, (int32_t)(v * 16), RRSP, (int32_t)(v * 16));
        emitMovImm64(e, RSCRATCH1, (uint64_t)(uintptr_t)(fn->chunk.code + g_exits[x].pcOff));
        emitStore64(e, REG_EXIT, 0, RSCRATCH1);
        emitMovImm64(e, RRAX, g_exits[x].depth);
        emitAddRspImm(e, JIT_FRAME_SZ);
        emitRet(e);
        if (e->overflow) return 0;
    }
    if (hasFallExit && fallIdx >= 0) {
        fallTrampAt = e->len;
        for (uint32_t v = 0; v < g_exits[fallIdx].depth; v++)
            emitCopyValue(e, REG_RSTACK, (int32_t)(v * 16), RRSP, (int32_t)(v * 16));
        emitMovImm64(e, RSCRATCH1, (uint64_t)(uintptr_t)(fn->chunk.code + g_exits[fallIdx].pcOff));
        emitStore64(e, REG_EXIT, 0, RSCRATCH1);
        emitMovImm64(e, RRAX, g_exits[fallIdx].depth);
        emitAddRspImm(e, JIT_FRAME_SZ);
        emitRet(e);
        patch32(e, fallJmpAt, fallTrampAt);
    }
    return e->overflow ? 0 : 1;
}

/* Compile a recorded trace. Returns a finalized executable page or NULL.
 * Sets *sticky=0 for transient failures (page pressure) vs 1 for rejects. */
static uint8_t* jitCompileTrace(ObjFunction* fn, CallFrame* closeFrame, uint32_t headerOff,
                                 int* sticky) {
    uint8_t guardSlots[256];
    uint8_t guardTypes[256];
    int guardCount = 0;
    void* guardEntries[64];
    uint8_t guardEntryTypes[64];
    int guardEntryCount = 0;
    int hasGlobals = 0;
    if (!jitValidateTrace(fn, closeFrame, headerOff, guardSlots, guardTypes, &guardCount,
                          guardEntries, guardEntryTypes, &guardEntryCount, &hasGlobals)) {
        *sticky = 1;
        return NULL;
    }
    g_traceCompileHasGlobals = hasGlobals;
    uint8_t* page = (uint8_t*)allocateExecutableMemory(JIT_CODE_PAGE_SIZE);
    if (page == NULL) { *sticky = 0; return NULL; }
    Emit e;
    e.buf = page;
    e.len = 0;
    e.cap = JIT_CODE_PAGE_SIZE;
    e.overflow = 0;
    g_exitCount = 0;

    emitSubRspImm(&e, JIT_FRAME_SZ);
    for (int g = 0; g < guardCount; g++) {
        emitCmpImm32Mem(&e, REG_SLOTS, SLOT_OFF(guardSlots[g]), guardTypes[g]);
        size_t jc = emitJcc(&e, CC_NE);
        if (!exitAdd(headerOff, 0, jc)) {
            freeExecutableMemory(page, JIT_CODE_PAGE_SIZE);
            *sticky = 1;
            return NULL;
        }
    }
    for (int g = 0; g < guardEntryCount; g++) {
        emitMovImm64(&e, RSCRATCH1, (uint64_t)(uintptr_t)guardEntries[g]);
        emitCmpImm32Mem(&e, RSCRATCH1, 0, guardEntryTypes[g]);
        size_t jc = emitJcc(&e, CC_NE);
        if (!exitAdd(headerOff, 0, jc)) {
            freeExecutableMemory(page, JIT_CODE_PAGE_SIZE);
            *sticky = 1;
            return NULL;
        }
    }
    if (!jitEmitBody(&e, fn, headerOff)) {
        freeExecutableMemory(page, JIT_CODE_PAGE_SIZE);
        *sticky = 1;
        return NULL;
    }
    if (e.overflow) {
        freeExecutableMemory(page, JIT_CODE_PAGE_SIZE);
        *sticky = 1;
        return NULL;
    }
    if (jitDebugEnabled()) jitDebugDumpCode("code", headerOff, page, e.len);
    finalizeExecutablePage(page, e.len);
    return page;
}

/* ------------------------------------------------------------------ */
/* Recorder state machine + back-edge hook                             */
/* ------------------------------------------------------------------ */

static JitTraceSlot* g_armedSlot = NULL;
static const char* g_abortReason = "";
static uint8_t g_abortOp = 0;
static uint32_t g_abortOff = 0;

static void jitAbortRecording(void) {
    if (g_armedSlot != NULL) {
        if (jitDebugEnabled())
            fprintf(stderr, "[jit] ABORT slot=%u op=%u(off=%u) reason=%s\n",
                    g_armedSlot->headerOff, g_abortOp, g_abortOff, g_abortReason);
        g_armedSlot->state = JTS_REJECTED;
        g_jitRejectCount++;
        g_armedSlot = NULL;
    }
    g_jitRecorderState = 0;
    g_recFn = NULL;
}

static void jitFinishRecording(CallFrame* frame) {
    JitTraceSlot* slot = g_armedSlot;
    g_armedSlot = NULL;
    g_jitRecorderState = 0;
    if (slot == NULL || slot->fn == NULL) return;
    ObjFunction* fn = slot->fn;
    int sticky = 1;
    uint8_t* page = jitCompileTrace(fn, frame, slot->headerOff, &sticky);
    if (page == NULL) {
        if (sticky) {
            if (jitDebugEnabled()) fprintf(stderr, "[jit] REJECT header=%u reason=%s\n", slot->headerOff, g_jitRejectReason ? g_jitRejectReason : "?");
            slot->state = JTS_REJECTED;
            g_jitRejectCount++;
        } else {
            /* transient (page pressure): retry after a few more iterations */
            if (jitDebugEnabled()) fprintf(stderr, "[jit] TRANSIENT header=%u\n", slot->headerOff);
            slot->state = JTS_COUNTING;
            slot->count = (uint16_t)(JIT_HOT_THRESHOLD - 16);
        }
        return;
    }
    slot->code = page;
    slot->codeSize = (uint32_t)JIT_CODE_PAGE_SIZE;
    slot->entryTopRel = g_recEntryTopRel;
    slot->state = JTS_COMPILED;
    slot->hasGlobals = (uint8_t)(g_traceCompileHasGlobals ? 1 : 0);
    slot->globalsVersion = vm.globalsVersion;
    g_jitTraceCount++;
    if (jitDebugEnabled()) {
        fprintf(stderr, "[jit] COMPILED fn=%p header=%u ops=%d entryTopRel=%u\n",
                (void*)fn, slot->headerOff, g_recCount, g_recEntryTopRel);
        for (int i = 0; i < g_recCount; i++) {
            fprintf(stderr, "[jit]   op[%d] off=%u len=%u op=%u\n", i,
                    g_recOps[i].off, g_recOps[i].len,
                    (unsigned)fn->chunk.code[g_recOps[i].off]);
        }
    }
}

void jitRecordHook(CallFrame* frame) {
    if (g_jitRecorderState == 1) {
        ObjFunction* fn = frame->closure->function;
        if (fn == g_recFn &&
            (uint32_t)(frame->ip - fn->chunk.code) == g_recHeaderOff) {
            g_jitRecorderState = 2;
            g_recCount = 0;
            g_recEntryTopRel = (uint32_t)(vm.stackTop - frame->slots);
        } else if (++g_armTickCount > JIT_MAX_ARM_TICKS) {
            g_jitRecorderState = 0;
            g_armedSlot = NULL;
            return;
        } else {
            return;
        }
    }
    if (g_jitRecorderState == 2) {
        ObjFunction* fn = frame->closure->function;
        if (fn != g_recFn) return;
        if (g_recCount >= JIT_MAX_TRACE_OPS) {
            g_abortReason = "trace too long";
            g_abortOp = 0;
            g_abortOff = 0;
            jitAbortRecording();
            return;
        }
        uint8_t op = *frame->ip;
        uint8_t len = jitOperandLen(op);
        if (len == 0) {
            g_abortReason = "opcode not in allow-list";
            g_abortOp = op;
            g_abortOff = (uint32_t)(frame->ip - fn->chunk.code);
            jitAbortRecording();
            return;
        }
        g_recOps[g_recCount].off = (uint32_t)(frame->ip - fn->chunk.code);
        g_recOps[g_recCount].len = len;
        g_recCount++;
    }
}

static bool jitRunTrace(CallFrame* frame, JitTraceSlot* s) {
    Value* entryTop = vm.stackTop;
    uint8_t* exitIp = NULL;
    uint64_t depth = 0;
    if (jitDebugEnabled()) {
        fprintf(stderr, "[jit] EXEC header=%u entryTopRel=(stackTop-slots)=%ld rel=%u code=%p\n",
                s->headerOff, (long)(vm.stackTop - frame->slots), s->entryTopRel, (void*)s->code);
    }
    if (s->code != NULL) {
        JitTraceFn fn = (JitTraceFn)(void*)s->code;
        depth = fn(frame->slots, entryTop, &exitIp);
    }
    if (jitDebugEnabled()) {
        fprintf(stderr, "[jit] EXIT depth=%llu exitOff=%ld code=%p\n",
                (unsigned long long)depth,
                exitIp ? (long)(exitIp - frame->closure->function->chunk.code) : -1L,
                (void*)s->code);
    }
    if (depth > JIT_MAX_NATIVE_DEPTH) {
        /* defensive: never trust a corrupt depth; resume clean at header */
        vm.stackTop = entryTop;
        frame->ip = frame->closure->function->chunk.code + s->headerOff;
        g_jitExecCount++;
        return true;
    }
    vm.stackTop = entryTop + (size_t)depth;
    if (exitIp != NULL) frame->ip = exitIp;
    else frame->ip = frame->closure->function->chunk.code + s->headerOff;
    g_jitExecCount++;
    return true;
}

bool jitBackEdgeHook(CallFrame* frame, uint8_t* headerIp) {
    ObjFunction* fn = frame->closure->function;
    uint32_t headerOff = (uint32_t)(headerIp - fn->chunk.code);

    if (g_jitRecorderState == 2) {
        if (fn == g_recFn && headerOff == g_recHeaderOff) {
            jitFinishRecording(frame);
        } else {
            g_abortReason = "closed on different loop";
            g_abortOp = 0;
            g_abortOff = headerOff;
            jitAbortRecording();
        }
        return false;
    }

    JitTraceSlot* s = jitFindSlot(fn, headerOff);
    if (s == NULL) {
        s = jitInsertSlot(fn, headerOff);
        if (s == NULL) return false;
    }
    if (s->state == JTS_COMPILED) {
        /* Any global define/set-miss re-keys the name table: baked entry
         * pointers may be stale, so drop the trace and let the loop re-warm. */
        if (s->hasGlobals && s->globalsVersion != vm.globalsVersion) {
            jitFreeSlotCode(s);
            s->state = JTS_COUNTING;
            s->count = (uint16_t)(JIT_HOT_THRESHOLD - 16);
            return false;
        }
        if ((uint32_t)(vm.stackTop - frame->slots) == s->entryTopRel) {
            return jitRunTrace(frame, s);
        }
        return false;
    }
    if (s->state == JTS_COUNTING) {
        if (s->count < 0xFFFF) s->count++;
        if (s->count >= JIT_HOT_THRESHOLD) {
            g_jitRecorderState = 1;
            g_recFn = fn;
            g_recHeaderOff = headerOff;
            g_armTickCount = 0;
            g_armedSlot = s;
        }
    }
    return false;
}

#else /* !RUDY_JIT_X86_64: sanitizer builds keep the scalar oracle */

void jitTraceReset(void) {
    g_jitEnabled = 0;
    g_jitRecorderState = 0;
}

void jitTraceClearAll(void) {
    g_jitRecorderState = 0;
}

void jitSetEnabled(bool enabled) {
    (void)enabled;
    g_jitEnabled = 0;
    g_jitRecorderState = 0;
}

bool jitIsEnabled(void) { return false; }
void jitSetInstructionBudgetActive(bool active) {
    g_jitBudgetActive = active ? 1 : 0;
    g_jitEnabled = 0;
    g_jitRecorderState = 0;
}

bool jitBackEdgeHook(CallFrame* frame, uint8_t* headerIp) {
    (void)frame;
    (void)headerIp;
    return false;
}

void jitRecordHook(CallFrame* frame) {
    (void)frame;
}

void jitInvalidateFunction(ObjFunction* fn) {
    (void)fn;
}

uint32_t jitTraceCount(void) { return 0; }
uint32_t jitTraceRejectCount(void) { return 0; }
uint32_t jitTraceExecCount(void) { return 0; }

#endif /* RUDY_JIT_X86_64 */

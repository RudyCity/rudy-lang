#include "rudy/runtime/jit.h"
#include <stdlib.h>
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
    /* xor rax, rax   sum = 0 */
    code[idx++] = 0x48; code[idx++] = 0x31; code[idx++] = 0xC0;
    /* xor rcx, rcx   i = 0 */
    code[idx++] = 0x48; code[idx++] = 0x31; code[idx++] = 0xC9;
    /* mov r9, rcx   (BUG: this would zero r9, we want r9=rcx which is 0!) */
    /* correct: r9 already = old rcx, but we just zeroed rcx. Reload from saved start. */
    /* Instead: stash start in r9 BEFORE zeroing rcx. Reorder. */
    /* Rewrite: do mov r9, rcx first, then zero rcx. */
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

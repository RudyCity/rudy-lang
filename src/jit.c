#include "rudy/jit.h"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

void initJit(void) {
    // Initialization if needed
}

void freeJit(void) {
    // Cleanup if needed
}

bool isJitSupported(void) {
#if RUDY_JIT_X86_64
    return true;
#else
    return false;
#endif
}

void* allocateExecutableMemory(size_t size) {
#ifdef _WIN32
    void* ptr = VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    return ptr;
#else
    void* ptr = mmap(NULL, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    if (ptr == MAP_FAILED) return NULL;
    return ptr;
#endif
}

void freeExecutableMemory(void* ptr, size_t size) {
    if (ptr == NULL) return;
#ifdef _WIN32
    (void)size;
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    munmap(ptr, size);
#endif
}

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

    return (JitIntBinaryFn)code;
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

    int idx = 0;
#ifdef _WIN32
    // Windows x64: RCX = start, RDX = count, returns RAX = sum
    // xor rax, rax (rax = 0)
    code[idx++] = 0x48; code[idx++] = 0x31; code[idx++] = 0xC0;
    // test rdx, rdx
    code[idx++] = 0x48; code[idx++] = 0x85; code[idx++] = 0xD2;
    // jle end (+11 bytes)
    code[idx++] = 0x7E; code[idx++] = 0x0B;

    // loop: (idx = 8)
    // add rax, rcx
    code[idx++] = 0x48; code[idx++] = 0x01; code[idx++] = 0xC8;
    // inc rcx
    code[idx++] = 0x48; code[idx++] = 0xFF; code[idx++] = 0xC1;
    // dec rdx
    code[idx++] = 0x48; code[idx++] = 0xFF; code[idx++] = 0xCA;
    // jnz loop (-11 bytes offset)
    code[idx++] = 0x75; code[idx++] = 0xF5;

    // end:
    // ret
    code[idx++] = 0xC3;
#else
    // System V x64: RDI = start, RSI = count, returns RAX = sum
    // xor rax, rax
    code[idx++] = 0x48; code[idx++] = 0x31; code[idx++] = 0xC0;
    // test rsi, rsi
    code[idx++] = 0x48; code[idx++] = 0x85; code[idx++] = 0xF6;
    // jle end
    code[idx++] = 0x7E; code[idx++] = 0x0B;

    // loop:
    // add rax, rdi
    code[idx++] = 0x48; code[idx++] = 0x01; code[idx++] = 0xF8;
    // inc rdi
    code[idx++] = 0x48; code[idx++] = 0xFF; code[idx++] = 0xC7;
    // dec rsi
    code[idx++] = 0x48; code[idx++] = 0xFF; code[idx++] = 0xCE;
    // jnz loop
    code[idx++] = 0x75; code[idx++] = 0xF5;

    // ret
    code[idx++] = 0xC3;
#endif

    return (JitIntLoopSumFn)code;
#else
    return NULL;
#endif
}

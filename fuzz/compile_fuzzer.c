/*
 * Rudy compiler fuzzer (libFuzzer target).
 *
 * The compiler is the only entry point for untrusted user input --
 * it consumes a NUL-terminated string and either returns a valid
 * `ObjFunction*` or NULL (compile error). A crash, hang, or UB in
 * this path is unambiguously a bug.
 *
 * Build:
 *   clang -g -O1 -fsanitize=fuzzer,address,undefined \
 *         -Iinclude fuzz/compile_fuzzer.c \
 *         $(git ls-files 'src' | grep '[.]c$' | grep -v 'main[.]c' | grep -v 'repl[.]c') \
 *         -o fuzz/compile_fuzzer
 *
 * Run (60s):
 *   ./fuzz/compile_fuzzer fuzz/seed/ -max_total_time=60
 *
 * The harness does NOT execute the bytecode it produces -- that
 * would require running arbitrary VM code, which is unsafe by
 * design. The boundary we fuzz is the parser + compiler.
 *
 * What the harness checks:
 *   1. `compile(source)` returns NULL (parse error) or a non-NULL
 *      `ObjFunction*`. Anything else is a bug.
 *   2. ASan / UBSan catch any out-of-bounds reads, use-after-free,
 *      integer overflow, or misaligned access during parsing or
 *      compilation.
 *   3. The harness calls `initVM()` / `freeVM()` around each input
 *      to make sure the GC is in a clean state.
 *
 * Coverage:
 *   libFuzzer collects code coverage from the sanitizer. The
 *   `fuzz/seed/` directory contains two small .rdy files that
 *   exercise the lexer, parser, and code generator's hot paths
 *   so the fuzzer starts with non-zero coverage.
 */

#include "rudy/common.h"
#include "rudy/frontend/compiler.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/object.h"

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* libFuzzer entry point. The runtime calls this with random bytes;
 * we treat them as a NUL-terminated string. The `data` pointer is
 * not NUL-terminated, so we must copy it into a buffer. */
int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    /* Cap the input size. libFuzzer will shrink long inputs
     * automatically, but we want a hard ceiling so a single
     * invocation can't run for hours. 64 KB is generous -- the
     * largest example in `examples/` is under 4 KB. */
    if (size == 0 || size > 65536) {
        return 0;
    }

    /* Copy into a NUL-terminated buffer. We add 1 byte for the
     * terminator. The compiler reads `data[i]` until it sees a
     * NUL, so the extra byte is required. */
    char* source = (char*)malloc(size + 1);
    if (source == NULL) {
        return 0;  /* OOM -- not a fuzzer bug */
    }
    memcpy(source, data, size);
    source[size] = '\0';

    /* Initialize the VM. The compiler allocates ObjFunctions which
     * are tracked by the GC, and the compiler emits bytecode that
     * references VM-side structures (e.g. the constant pool). */
    initVM();

    /* The actual fuzz target. Either:
     *   - returns NULL (parse/compile error) -- fine
     *   - returns a non-NULL ObjFunction* -- fine
     * Any other return value, or a crash/UB during the call, is
     * a bug. The compiler does its own internal cleanup via
     * `endCompiler()` when it succeeds; on failure it leaves the
     * heap in a state that the next `initVM` will reclaim. */
    ObjFunction* function = compile(source);

    /* If we got a function, mark it gray so the GC knows about
     * it. This is defensive: a future change to the compiler
     * that leaks an ObjFunction would be caught by the next
     * collection. */
    if (function != NULL) {
        /* No-op for now -- the VM will collect it on freeVM().
         * This comment is here to remind us that running the
         * bytecode (interpreting `function`) is INTENTIONALLY
         * not done: that would be unsafe. */
        (void)function;
    }

    /* Tear down the VM. The GC runs in here and reclaims the
     * ObjFunction (and any other objects allocated during
     * compilation). ASan will catch any leaks or use-after-free
     * at this point. */
    freeVM();

    free(source);
    return 0;
}

/* libFuzzer provides its own `main()`. We don't need to define
 * one. If the harness is ever compiled without libFuzzer (e.g.
 * for a unit test), this stub is a placeholder that the user
 * can replace. */
#ifdef RUDY_FUZZER_STANDALONE
int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    return 0;
}
#endif

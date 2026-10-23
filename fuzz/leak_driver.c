/*
 * Rudy compiler leak driver (deterministic LSan probe).
 *
 * Standalone sibling of fuzz/compile_fuzzer.c: runs the same
 * initVM() -> compile(source) -> freeVM() cycle over a fixed
 * corpus of valid + error-path snippets, one process per snippet
 * (or "all"), so LeakSanitizer attributes leaks deterministically
 * without libFuzzer's noise (thousands of iterations churning one
 * exit-report number).
 *
 * This is the tool that traced the historical fuzz-exit leak report
 * (481 allocs / ~589KB, then attributed to "compiler error-path
 * mallocs") to the eager CPython bridge load inside initVM() -- the
 * compiler itself never leaked -- and confirmed zero leaks after the
 * bridge went lazy.
 *
 * Build (see fuzz/build_leak.sh):
 *   ./fuzz/build_leak.sh
 * Run:
 *   ASAN_OPTIONS=detect_leaks=1 fuzz/build/leak_driver all
 *   ASAN_OPTIONS=detect_leaks=1 fuzz/build/leak_driver <snippet-index>
 *
 * Exit status: 0 when LeakSanitizer finds nothing (per snippet or in
 * aggregate), non-zero on any leak - suitable for CI gating.
 */
#include "rudy/common.h"
#include "rudy/frontend/compiler.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/object.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* SNIPPETS[] = {
    /* 0-9: error paths (parse/compile failures) */
    "def f(:\n",
    "class\n",
    "x = [1, 2\n",
    "\"abc\n",
    "for i in\n",
    "import\n",
    "return 1 +\n",
    "if x\n",
    "while\n",
    "try\n",
    /* 10-13: more error paths */
    "def f():\n  return\nf(\n",
    "x = {\"a\": 1\n",
    "x = 1;\ny = \n",
    "@decorator\n",
    /* 14-16: valid programs */
    "print(1)\n",
    "def f(a, b):\n    return a + b\nprint(f(1, 2))\n",
    "class A:\n    def m(self):\n        return self.x\na = A()\n",
};
#define NSNIP ((int)(sizeof(SNIPPETS) / sizeof(SNIPPETS[0])))

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <snippet-index|all>\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "all") == 0) {
        for (int i = 0; i < NSNIP; i++) {
            initVM();
            ObjFunction* fn = compile(SNIPPETS[i]);
            (void)fn;
            freeVM();
        }
        fprintf(stderr, "ran all %d snippets\n", NSNIP);
        return 0;
    }
    int i = atoi(argv[1]);
    if (i < 0 || i >= NSNIP) {
        fprintf(stderr, "index out of range 0..%d\n", NSNIP - 1);
        return 2;
    }
    initVM();
    ObjFunction* fn = compile(SNIPPETS[i]);
    (void)fn;
    freeVM();
    fprintf(stderr, "ran snippet %d: %.50s\n", i, SNIPPETS[i]);
    return 0;
}

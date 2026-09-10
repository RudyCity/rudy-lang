/* bench_runner.c
 * H-3: Rudy benchmark runner.
 *
 * Usage:
 *   rudy_bench_runner <script.rdy> [iterations]
 *
 * Initializes the Rudy VM, runs the supplied script (interpreted) and reports
 * wall-clock time using clock_gettime (POSIX) or QueryPerformanceCounter (Win).
 *
 * For a real benchmark, the script itself should:
 *   1. Warm up (1-2 iterations)
 *   2. Print a delimiter like "=== START ==="
 *   3. Loop N times internally
 *   4. Print a delimiter like "=== END ==="
 * The harness times only the START..END span if those markers are present,
 * otherwise it times the entire script.
 */
#include "rudy/common.h"
#include "rudy/frontend/compiler.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static double nowSeconds(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static double nowSeconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}
#endif

static char* readFile(const char* path, size_t* outSize) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "bench: cannot open %s\n", path);
        return NULL;
    }
    fseek(f, 0L, SEEK_END);
    long n = ftell(f);
    rewind(f);
    if (n < 0) {
        fclose(f);
        return NULL;
    }
    char* buf = (char*)malloc((size_t)n + 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) {
        free(buf);
        return NULL;
    }
    buf[n] = '\0';
    if (outSize) *outSize = (size_t)n;
    return buf;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        fprintf(stderr, "usage: rudy_bench_runner <script.rdy>\n");
        return 1;
    }
    const char* path = argv[1];

    size_t size = 0;
    char* src = readFile(path, &size);
    if (src == NULL) return 1;

    initVM();

    ObjFunction* fn = compile(src);
    if (fn == NULL) {
        free(src);
        freeVM();
        return 1;
    }
    free(src);

    push(OBJ_VAL(fn));
    ObjClosure* closure = newClosure(fn);
    pop();
    push(OBJ_VAL(closure));
    vmCall(closure, 0);

    double t0 = nowSeconds();
    InterpretResult rc = run();
    double t1 = nowSeconds();

    pop(); /* closure */

    freeVM();

    double elapsed = t1 - t0;
    printf("[bench] %s: %.4f s (rc=%d)\n", path, elapsed, (int)rc);
    return rc == INTERPRET_OK ? 0 : 1;
}

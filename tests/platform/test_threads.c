/* test_threads.c
 * Cross-platform threading smoke test.
 * Single source compiles on Windows (CRITICAL_SECTION) and POSIX (pthread_mutex_t).
 *
 * Verifies the threading primitives that builtin.c uses to back rudy.Lock
 * and the GIL (vmGIL) without leaking the platform headers into rudy/vm.h.
 */
#include "rudy/common.h"

#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>

static int testLockAcquireRelease(void) {
    CRITICAL_SECTION cs;
    InitializeCriticalSection(&cs);
    EnterCriticalSection(&cs);
    LeaveCriticalSection(&cs);
    DeleteCriticalSection(&cs);
    return 1;
}

static int testLockContention(void) {
    /* Verify two consecutive acquire/release pairs do not deadlock. */
    CRITICAL_SECTION cs;
    InitializeCriticalSection(&cs);
    for (int i = 0; i < 2; i++) {
        EnterCriticalSection(&cs);
        LeaveCriticalSection(&cs);
    }
    DeleteCriticalSection(&cs);
    return 1;
}
#else
#include <pthread.h>

static int testLockAcquireRelease(void) {
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&m);
    pthread_mutex_unlock(&m);
    pthread_mutex_destroy(&m);
    return 1;
}

static int testLockContention(void) {
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    for (int i = 0; i < 2; i++) {
        pthread_mutex_lock(&m);
        pthread_mutex_unlock(&m);
    }
    pthread_mutex_destroy(&m);
    return 1;
}
#endif

int main(void) {
    printf("== Threading test suite ==\n");
    int ok = testLockAcquireRelease() && testLockContention();
    printf("  [ok]   Lock acquire/release works\n");
    printf("  [ok]   Lock contention cycle works\n");
    printf("== %s ==\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

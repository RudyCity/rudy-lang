#include "rudy_tensor_residency.h"
#include <stdint.h>
#include <stdio.h>

#ifdef _WIN32
#include <windows.h>
typedef HANDLE TestThread;
typedef DWORD (WINAPI *TestThreadFn)(LPVOID);
#else
#include <pthread.h>
typedef pthread_t TestThread;
#endif

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

typedef struct WorkerCtx {
    RudyResidencyManager *manager;
    uint64_t tensor_id;
    int loops;
    int failures;
} WorkerCtx;

#ifdef _WIN32
static DWORD WINAPI worker(LPVOID arg)
#else
static void *worker(void *arg)
#endif
{
    WorkerCtx *ctx = (WorkerCtx *)arg;
    for (int i = 0; i < ctx->loops; ++i) {
        if (!rudy_residency_acquire(ctx->manager, ctx->tensor_id)) ctx->failures++;
        if (!rudy_residency_release(ctx->manager, ctx->tensor_id)) ctx->failures++;
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

int main(void) {
    enum { THREADS = 4, LOOPS = 5000 };
    RudyTensorRecord records[1];
    RudyResidencyManager manager;
    WorkerCtx contexts[THREADS];
    TestThread threads[THREADS];
    RudyTensorRecord snap;

    CHECK(rudy_residency_init(&manager, records, 1, 128, 128, 128));
    CHECK(rudy_residency_register(&manager, 77, 123, 64, RUDY_TIER_RAM));

    for (int i = 0; i < THREADS; ++i) {
        contexts[i].manager = &manager;
        contexts[i].tensor_id = 77;
        contexts[i].loops = LOOPS;
        contexts[i].failures = 0;
#ifdef _WIN32
        threads[i] = CreateThread(NULL, 0, worker, &contexts[i], 0, NULL);
        CHECK(threads[i] != NULL);
#else
        CHECK(pthread_create(&threads[i], NULL, worker, &contexts[i]) == 0);
#endif
    }

    for (int i = 0; i < THREADS; ++i) {
#ifdef _WIN32
        CHECK(WaitForSingleObject(threads[i], INFINITE) == WAIT_OBJECT_0);
        CloseHandle(threads[i]);
#else
        CHECK(pthread_join(threads[i], NULL) == 0);
#endif
        CHECK(contexts[i].failures == 0);
    }

    CHECK(rudy_residency_snapshot(&manager, 77, &snap));
    CHECK(snap.owner_count == 0 && snap.anonymous_owner_count == 0);
    CHECK(rudy_residency_unregister(&manager, 77));
    rudy_residency_destroy(&manager);
    puts("residency concurrent acquire/release: PASS");
    return 0;
}

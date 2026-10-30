#include "rudy_tensor_worker_pool.h"

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>

typedef struct RudyWorkerRuntime {
    CRITICAL_SECTION lock;
    CONDITION_VARIABLE wake;
    CONDITION_VARIABLE idle;
    HANDLE *threads;
    RudyTransferWorkerPool *pool;
    int running;
} RudyWorkerRuntime;

static unsigned __stdcall worker_main(void *arg) {
    RudyTransferWorkerPool *pool = (RudyTransferWorkerPool *)arg;
    RudyWorkerRuntime *runtime = (RudyWorkerRuntime *)pool->runtime;

    for (;;) {
        EnterCriticalSection(&runtime->lock);
        int running = runtime->running;
        LeaveCriticalSection(&runtime->lock);
        if (!running) break;

        if (rudy_transfer_run_next(pool->queue, NULL)) {
            EnterCriticalSection(&runtime->lock);
            WakeAllConditionVariable(&runtime->idle);
            LeaveCriticalSection(&runtime->lock);
            continue;
        }

        EnterCriticalSection(&runtime->lock);
        if (runtime->running) {
            SleepConditionVariableCS(&runtime->wake, &runtime->lock, 50);
        }
        LeaveCriticalSection(&runtime->lock);
    }

    EnterCriticalSection(&runtime->lock);
    WakeAllConditionVariable(&runtime->idle);
    LeaveCriticalSection(&runtime->lock);
    return 0;
}

#else

#include <errno.h>
#include <pthread.h>
#include <time.h>

typedef struct RudyWorkerRuntime {
    pthread_mutex_t lock;
    pthread_cond_t wake;
    pthread_cond_t idle;
    pthread_t *threads;
    RudyTransferWorkerPool *pool;
    int running;
} RudyWorkerRuntime;

static void add_millis(struct timespec *ts, uint32_t millis) {
    ts->tv_sec += (time_t)(millis / 1000);
    ts->tv_nsec += (long)(millis % 1000) * 1000000L;
    if (ts->tv_nsec >= 1000000000L) {
        ts->tv_sec += 1;
        ts->tv_nsec -= 1000000000L;
    }
}

static void *worker_main(void *arg) {
    RudyTransferWorkerPool *pool = (RudyTransferWorkerPool *)arg;
    RudyWorkerRuntime *runtime = (RudyWorkerRuntime *)pool->runtime;

    for (;;) {
        pthread_mutex_lock(&runtime->lock);
        int running = runtime->running;
        pthread_mutex_unlock(&runtime->lock);
        if (!running) break;

        if (rudy_transfer_run_next(pool->queue, NULL)) {
            pthread_mutex_lock(&runtime->lock);
            pthread_cond_broadcast(&runtime->idle);
            pthread_mutex_unlock(&runtime->lock);
            continue;
        }

        pthread_mutex_lock(&runtime->lock);
        if (runtime->running) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            add_millis(&ts, 50);
            (void)pthread_cond_timedwait(&runtime->wake, &runtime->lock, &ts);
        }
        pthread_mutex_unlock(&runtime->lock);
    }

    pthread_mutex_lock(&runtime->lock);
    pthread_cond_broadcast(&runtime->idle);
    pthread_mutex_unlock(&runtime->lock);
    return NULL;
}

#endif

static int queue_is_idle(RudyTransferQueue *queue) {
    RudyTransferQueueStats stats;
    if (!rudy_transfer_queue_stats(queue, &stats)) return 0;
    return stats.queued_jobs == 0 &&
           stats.copying_jobs == 0 &&
           stats.verified_jobs == 0 &&
           stats.outstanding_bytes == 0;
}

int rudy_transfer_worker_pool_init(RudyTransferWorkerPool *pool,
                                   RudyTransferQueue *queue,
                                   int worker_count) {
    if (!pool || !queue || worker_count <= 0 || worker_count > 64) return 0;
    memset(pool, 0, sizeof(*pool));

    RudyWorkerRuntime *runtime =
        (RudyWorkerRuntime *)calloc(1, sizeof(RudyWorkerRuntime));
    if (!runtime) return 0;

    pool->queue = queue;
    pool->worker_count = worker_count;
    pool->runtime = runtime;
    runtime->pool = pool;
    runtime->running = 1;

#ifdef _WIN32
    InitializeCriticalSection(&runtime->lock);
    InitializeConditionVariable(&runtime->wake);
    InitializeConditionVariable(&runtime->idle);
    runtime->threads = (HANDLE *)calloc((size_t)worker_count, sizeof(HANDLE));
    if (!runtime->threads) {
        DeleteCriticalSection(&runtime->lock);
        free(runtime);
        memset(pool, 0, sizeof(*pool));
        return 0;
    }

    for (int i = 0; i < worker_count; ++i) {
        uintptr_t handle = _beginthreadex(NULL, 0, worker_main, pool, 0, NULL);
        if (!handle) {
            pool->worker_count = i;
            rudy_transfer_worker_pool_destroy(pool);
            return 0;
        }
        runtime->threads[i] = (HANDLE)handle;
    }
#else
    if (pthread_mutex_init(&runtime->lock, NULL) != 0 ||
        pthread_cond_init(&runtime->wake, NULL) != 0 ||
        pthread_cond_init(&runtime->idle, NULL) != 0) {
        free(runtime);
        memset(pool, 0, sizeof(*pool));
        return 0;
    }

    runtime->threads =
        (pthread_t *)calloc((size_t)worker_count, sizeof(pthread_t));
    if (!runtime->threads) {
        pthread_cond_destroy(&runtime->idle);
        pthread_cond_destroy(&runtime->wake);
        pthread_mutex_destroy(&runtime->lock);
        free(runtime);
        memset(pool, 0, sizeof(*pool));
        return 0;
    }

    for (int i = 0; i < worker_count; ++i) {
        if (pthread_create(&runtime->threads[i], NULL, worker_main, pool) != 0) {
            pool->worker_count = i;
            rudy_transfer_worker_pool_destroy(pool);
            return 0;
        }
    }
#endif

    return 1;
}

void rudy_transfer_worker_pool_notify(RudyTransferWorkerPool *pool) {
    if (!pool || !pool->runtime) return;
    RudyWorkerRuntime *runtime = (RudyWorkerRuntime *)pool->runtime;
#ifdef _WIN32
    EnterCriticalSection(&runtime->lock);
    if (runtime->running) WakeConditionVariable(&runtime->wake);
    LeaveCriticalSection(&runtime->lock);
#else
    pthread_mutex_lock(&runtime->lock);
    if (runtime->running) pthread_cond_signal(&runtime->wake);
    pthread_mutex_unlock(&runtime->lock);
#endif
}

int rudy_transfer_worker_pool_enqueue(RudyTransferWorkerPool *pool,
                                      uint64_t tensor_id,
                                      RudyTier destination,
                                      int priority,
                                      const void *source_handle,
                                      void *destination_handle,
                                      RudyTransferCopyFn copy_fn,
                                      RudyTransferVerifyFn verify_fn,
                                      void *callback_ctx,
                                      uint64_t *out_job_id) {
    if (!pool || !pool->runtime) return 0;
    RudyWorkerRuntime *runtime = (RudyWorkerRuntime *)pool->runtime;
#ifdef _WIN32
    EnterCriticalSection(&runtime->lock);
    int running = runtime->running;
    LeaveCriticalSection(&runtime->lock);
#else
    pthread_mutex_lock(&runtime->lock);
    int running = runtime->running;
    pthread_mutex_unlock(&runtime->lock);
#endif
    if (!running) return 0;
    int ok = rudy_transfer_enqueue(pool->queue,
                                   tensor_id,
                                   destination,
                                   priority,
                                   source_handle,
                                   destination_handle,
                                   copy_fn,
                                   verify_fn,
                                   callback_ctx,
                                   out_job_id);
    if (ok) rudy_transfer_worker_pool_notify(pool);
    return ok;
}

int rudy_transfer_worker_pool_wait_idle(RudyTransferWorkerPool *pool,
                                        uint32_t timeout_ms) {
    if (!pool || !pool->runtime) return 0;
    if (queue_is_idle(pool->queue)) return 1;

    RudyWorkerRuntime *runtime = (RudyWorkerRuntime *)pool->runtime;

#ifdef _WIN32
    ULONGLONG deadline = GetTickCount64() + (ULONGLONG)timeout_ms;
    EnterCriticalSection(&runtime->lock);
    while (runtime->running && !queue_is_idle(pool->queue)) {
        ULONGLONG now = GetTickCount64();
        if (now >= deadline) {
            LeaveCriticalSection(&runtime->lock);
            return 0;
        }
        DWORD remaining = (DWORD)(deadline - now);
        if (remaining > 50) remaining = 50;
        (void)SleepConditionVariableCS(&runtime->idle,
                                       &runtime->lock,
                                       remaining);
    }
    int idle = queue_is_idle(pool->queue);
    LeaveCriticalSection(&runtime->lock);
    return idle;
#else
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    add_millis(&deadline, timeout_ms);

    pthread_mutex_lock(&runtime->lock);
    while (runtime->running && !queue_is_idle(pool->queue)) {
        int rc = pthread_cond_timedwait(&runtime->idle,
                                        &runtime->lock,
                                        &deadline);
        if (rc == ETIMEDOUT) {
            pthread_mutex_unlock(&runtime->lock);
            return 0;
        }
    }
    int idle = queue_is_idle(pool->queue);
    pthread_mutex_unlock(&runtime->lock);
    return idle;
#endif
}

void rudy_transfer_worker_pool_destroy(RudyTransferWorkerPool *pool) {
    if (!pool || !pool->runtime) return;
    RudyWorkerRuntime *runtime = (RudyWorkerRuntime *)pool->runtime;

#ifdef _WIN32
    EnterCriticalSection(&runtime->lock);
    runtime->running = 0;
    WakeAllConditionVariable(&runtime->wake);
    WakeAllConditionVariable(&runtime->idle);
    LeaveCriticalSection(&runtime->lock);

    if (runtime->threads) {
        for (int i = 0; i < pool->worker_count; ++i) {
            if (runtime->threads[i]) {
                WaitForSingleObject(runtime->threads[i], INFINITE);
                CloseHandle(runtime->threads[i]);
            }
        }
        free(runtime->threads);
    }
    DeleteCriticalSection(&runtime->lock);
#else
    pthread_mutex_lock(&runtime->lock);
    runtime->running = 0;
    pthread_cond_broadcast(&runtime->wake);
    pthread_cond_broadcast(&runtime->idle);
    pthread_mutex_unlock(&runtime->lock);

    if (runtime->threads) {
        for (int i = 0; i < pool->worker_count; ++i) {
            pthread_join(runtime->threads[i], NULL);
        }
        free(runtime->threads);
    }
    pthread_cond_destroy(&runtime->idle);
    pthread_cond_destroy(&runtime->wake);
    pthread_mutex_destroy(&runtime->lock);
#endif

    free(runtime);
    memset(pool, 0, sizeof(*pool));
}

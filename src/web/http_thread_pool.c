#include "rudy/web/http_thread_pool.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_WORKER_RX_CAP (64 * 1024)

#ifdef _WIN32
static unsigned __stdcall workerThreadProcWin(void* arg) {
    HttpWorkerContext* ctx = (HttpWorkerContext*)arg;
    HttpThreadPool* pool = (HttpThreadPool*)ctx->userPtr;

    while (pool->isRunning) {
        SocketHandle sock = INVALID_SOCKET;

        EnterCriticalSection(&pool->lock);
        while (pool->count == 0 && pool->isRunning) {
            SleepConditionVariableCS(&pool->notEmpty, &pool->lock, 250);
        }

        if (!pool->isRunning && pool->count == 0) {
            LeaveCriticalSection(&pool->lock);
            break;
        }

        if (pool->count > 0) {
            sock = pool->queue[pool->head];
            pool->head = (pool->head + 1) % pool->capacity;
            pool->count--;
            WakeConditionVariable(&pool->notFull);
        }
        LeaveCriticalSection(&pool->lock);

        if (sock != INVALID_SOCKET && pool->handler) {
            pool->handler(sock, ctx);
        }
    }
    return 0;
}
#else
static void* workerThreadProcPosix(void* arg) {
    HttpWorkerContext* ctx = (HttpWorkerContext*)arg;
    HttpThreadPool* pool = (HttpThreadPool*)ctx->userPtr;

    while (pool->isRunning) {
        SocketHandle sock = (SocketHandle)-1;

        pthread_mutex_lock(&pool->lock);
        while (pool->count == 0 && pool->isRunning) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 250000000;
            if (ts.tv_nsec >= 1000000000) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1000000000;
            }
            pthread_cond_timedwait(&pool->notEmpty, &pool->lock, &ts);
        }

        if (!pool->isRunning && pool->count == 0) {
            pthread_mutex_unlock(&pool->lock);
            break;
        }

        if (pool->count > 0) {
            sock = pool->queue[pool->head];
            pool->head = (pool->head + 1) % pool->capacity;
            pool->count--;
            pthread_cond_signal(&pool->notFull);
        }
        pthread_mutex_unlock(&pool->lock);

        if (sock >= 0 && pool->handler) {
            pool->handler(sock, ctx);
        }
    }
    return NULL;
}
#endif

HttpThreadPool* createHttpThreadPool(int workerCount, int queueCap, HttpConnectionHandler handler, void* userPtr) {
    if (workerCount <= 0) {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        workerCount = (int)si.dwNumberOfProcessors * 2;
#else
        workerCount = (int)sysconf(_SC_NPROCESSORS_ONLN) * 2;
#endif
        if (workerCount < 8) workerCount = 8;
        if (workerCount > 64) workerCount = 64;
    }
    if (queueCap < 128) queueCap = 4096;

    HttpThreadPool* pool = (HttpThreadPool*)calloc(1, sizeof(HttpThreadPool));
    if (!pool) return NULL;

    pool->capacity = queueCap;
    pool->head = 0;
    pool->tail = 0;
    pool->count = 0;
    pool->workerCount = workerCount;
    pool->isRunning = true;
    pool->handler = handler;
    pool->userPtr = userPtr;

    pool->queue = (SocketHandle*)malloc(sizeof(SocketHandle) * queueCap);
    if (!pool->queue) {
        free(pool);
        return NULL;
    }

    pool->contexts = (HttpWorkerContext*)calloc((size_t)workerCount, sizeof(HttpWorkerContext));
    if (!pool->contexts) {
        free(pool->queue);
        free(pool);
        return NULL;
    }

    for (int i = 0; i < workerCount; i++) {
        pool->contexts[i].workerId = i;
        pool->contexts[i].rxCap = DEFAULT_WORKER_RX_CAP;
        pool->contexts[i].rxBuf = (char*)malloc(DEFAULT_WORKER_RX_CAP);
        pool->contexts[i].userPtr = pool;
        if (!pool->contexts[i].rxBuf) {
            /* Cleanup already allocated */
            for (int j = 0; j < i; j++) free(pool->contexts[j].rxBuf);
            free(pool->contexts);
            free(pool->queue);
            free(pool);
            return NULL;
        }
    }

#ifdef _WIN32
    InitializeCriticalSection(&pool->lock);
    InitializeConditionVariable(&pool->notEmpty);
    InitializeConditionVariable(&pool->notFull);

    pool->threads = (HANDLE*)malloc(sizeof(HANDLE) * workerCount);
    if (!pool->threads) {
        destroyHttpThreadPool(pool);
        return NULL;
    }

    for (int i = 0; i < workerCount; i++) {
        pool->threads[i] = (HANDLE)_beginthreadex(NULL, 131072, workerThreadProcWin, &pool->contexts[i], 0, NULL);
        if (!pool->threads[i]) {
            pool->workerCount = i;
            break;
        }
    }
#else
    pthread_mutex_init(&pool->lock, NULL);
    pthread_cond_init(&pool->notEmpty, NULL);
    pthread_cond_init(&pool->notFull, NULL);

    pool->threads = (pthread_t*)malloc(sizeof(pthread_t) * workerCount);
    if (!pool->threads) {
        destroyHttpThreadPool(pool);
        return NULL;
    }

    for (int i = 0; i < workerCount; i++) {
        if (pthread_create(&pool->threads[i], NULL, workerThreadProcPosix, &pool->contexts[i]) != 0) {
            pool->workerCount = i;
            break;
        }
    }
#endif

    return pool;
}

bool httpThreadPoolEnqueue(HttpThreadPool* pool, SocketHandle sock) {
    if (!pool || !pool->isRunning) return false;

#ifdef _WIN32
    EnterCriticalSection(&pool->lock);
    if (!pool->isRunning) {
        LeaveCriticalSection(&pool->lock);
        return false;
    }

    /* If queue is full, drop or quickly reject to prevent deadlock under shock loads */
    if (pool->count >= pool->capacity) {
        LeaveCriticalSection(&pool->lock);
        return false;
    }

    pool->queue[pool->tail] = sock;
    pool->tail = (pool->tail + 1) % pool->capacity;
    pool->count++;

    WakeConditionVariable(&pool->notEmpty);
    LeaveCriticalSection(&pool->lock);
#else
    pthread_mutex_lock(&pool->lock);
    if (!pool->isRunning) {
        pthread_mutex_unlock(&pool->lock);
        return false;
    }

    if (pool->count >= pool->capacity) {
        pthread_mutex_unlock(&pool->lock);
        return false;
    }

    pool->queue[pool->tail] = sock;
    pool->tail = (pool->tail + 1) % pool->capacity;
    pool->count++;

    pthread_cond_signal(&pool->notEmpty);
    pthread_mutex_unlock(&pool->lock);
#endif

    return true;
}

void destroyHttpThreadPool(HttpThreadPool* pool) {
    if (!pool) return;

#ifdef _WIN32
    EnterCriticalSection(&pool->lock);
    pool->isRunning = false;
    WakeAllConditionVariable(&pool->notEmpty);
    WakeAllConditionVariable(&pool->notFull);
    LeaveCriticalSection(&pool->lock);

    if (pool->threads) {
        for (int i = 0; i < pool->workerCount; i++) {
            if (pool->threads[i]) {
                WaitForSingleObject(pool->threads[i], 1000);
                CloseHandle(pool->threads[i]);
                pool->threads[i] = NULL;
            }
        }
        free(pool->threads);
        pool->threads = NULL;
    }

    DeleteCriticalSection(&pool->lock);
#else
    pthread_mutex_lock(&pool->lock);
    pool->isRunning = false;
    pthread_cond_broadcast(&pool->notEmpty);
    pthread_cond_broadcast(&pool->notFull);
    pthread_mutex_unlock(&pool->lock);

    if (pool->threads) {
        for (int i = 0; i < pool->workerCount; i++) {
            pthread_join(pool->threads[i], NULL);
        }
        free(pool->threads);
        pool->threads = NULL;
    }

    pthread_mutex_destroy(&pool->lock);
    pthread_cond_destroy(&pool->notEmpty);
    pthread_cond_destroy(&pool->notFull);
#endif

    if (pool->contexts) {
        for (int i = 0; i < pool->workerCount; i++) {
            if (pool->contexts[i].rxBuf) {
                free(pool->contexts[i].rxBuf);
                pool->contexts[i].rxBuf = NULL;
            }
        }
        free(pool->contexts);
        pool->contexts = NULL;
    }

    if (pool->queue) {
        free(pool->queue);
        pool->queue = NULL;
    }

    free(pool);
}

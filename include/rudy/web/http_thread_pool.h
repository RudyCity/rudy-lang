#ifndef RUDY_HTTP_THREAD_POOL_H
#define RUDY_HTTP_THREAD_POOL_H

#include "rudy/common.h"
#include "rudy/web/http_server.h"
#include <stdbool.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HttpWorkerContext {
    int workerId;
    char* rxBuf;
    size_t rxCap;
    HttpRequest req;
    void* userPtr;
} HttpWorkerContext;

typedef void (*HttpConnectionHandler)(SocketHandle sock, HttpWorkerContext* ctx);

typedef struct HttpThreadPool {
    SocketHandle* queue;
    int capacity;
    int head;
    int tail;
    int count;
    int workerCount;
    volatile bool isRunning;
    HttpConnectionHandler handler;
    void* userPtr;
    HttpWorkerContext* contexts;

#ifdef _WIN32
    CRITICAL_SECTION lock;
    CONDITION_VARIABLE notEmpty;
    CONDITION_VARIABLE notFull;
    HANDLE* threads;
#else
    pthread_mutex_t lock;
    pthread_cond_t notEmpty;
    pthread_cond_t notFull;
    pthread_t* threads;
#endif
} HttpThreadPool;

HttpThreadPool* createHttpThreadPool(int workerCount, int queueCap, HttpConnectionHandler handler, void* userPtr);
bool httpThreadPoolEnqueue(HttpThreadPool* pool, SocketHandle sock);
void destroyHttpThreadPool(HttpThreadPool* pool);

#ifdef __cplusplus
}
#endif

#endif // RUDY_HTTP_THREAD_POOL_H

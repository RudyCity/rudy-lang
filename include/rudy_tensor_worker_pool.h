#ifndef RUDY_TENSOR_WORKER_POOL_H
#define RUDY_TENSOR_WORKER_POOL_H

#include "rudy_tensor_transfer.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RudyTransferWorkerPool {
    RudyTransferQueue *queue;
    int worker_count;
    void *runtime;
} RudyTransferWorkerPool;

int rudy_transfer_worker_pool_init(RudyTransferWorkerPool *pool,
                                   RudyTransferQueue *queue,
                                   int worker_count);

void rudy_transfer_worker_pool_destroy(RudyTransferWorkerPool *pool);

/* Wake workers after direct queue enqueue. */
void rudy_transfer_worker_pool_notify(RudyTransferWorkerPool *pool);

/* Convenience enqueue that always wakes a worker on success. */
int rudy_transfer_worker_pool_enqueue(RudyTransferWorkerPool *pool,
                                      uint64_t tensor_id,
                                      RudyTier destination,
                                      int priority,
                                      const void *source_handle,
                                      void *destination_handle,
                                      RudyTransferCopyFn copy_fn,
                                      RudyTransferVerifyFn verify_fn,
                                      void *callback_ctx,
                                      uint64_t *out_job_id);

/* Wait until queued/copying/verified jobs and outstanding bytes reach zero. */
int rudy_transfer_worker_pool_wait_idle(RudyTransferWorkerPool *pool,
                                        uint32_t timeout_ms);

#ifdef __cplusplus
}
#endif
#endif

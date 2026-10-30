#ifndef RUDY_TENSOR_TRANSFER_H
#define RUDY_TENSOR_TRANSFER_H

#include "rudy_tensor_residency.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum RudyTransferState {
    RUDY_TRANSFER_EMPTY = 0,
    RUDY_TRANSFER_QUEUED,
    RUDY_TRANSFER_COPYING,
    RUDY_TRANSFER_VERIFIED,
    RUDY_TRANSFER_COMMITTED,
    RUDY_TRANSFER_ROLLED_BACK,
    RUDY_TRANSFER_CANCELLED
} RudyTransferState;

typedef int (*RudyTransferCancelFn)(void *ctx);

typedef int (*RudyTransferCopyFn)(void *ctx,
                                  uint64_t tensor_id,
                                  const void *source_handle,
                                  void *destination_handle,
                                  uint64_t bytes,
                                  RudyTransferCancelFn should_cancel,
                                  void *cancel_ctx);

typedef int (*RudyTransferVerifyFn)(void *ctx,
                                    uint64_t tensor_id,
                                    const void *destination_handle,
                                    uint64_t bytes,
                                    const RudyTensorRecord *expected_record);

typedef struct RudyTransferJob {
    uint64_t job_id;
    uint64_t tensor_id;
    uint64_t expected_generation;
    uint64_t bytes;
    uint64_t sequence;
    int priority;
    int cancel_requested;
    RudyTier source_tier;
    RudyTier destination_tier;
    RudyTransferState state;
    const void *source_handle;
    void *destination_handle;
    RudyTransferCopyFn copy_fn;
    RudyTransferVerifyFn verify_fn;
    void *callback_ctx;
} RudyTransferJob;

typedef struct RudyTransferQueue {
    RudyResidencyManager *residency;
    RudyTransferJob *jobs;
    size_t capacity;
    uint64_t max_outstanding_bytes;
    uint64_t outstanding_bytes;
    uint64_t next_job_id;
    uint64_t next_sequence;
    void *lock;
    int lock_initialized;
} RudyTransferQueue;

typedef struct RudyTransferQueueStats {
    size_t queued_jobs;
    size_t copying_jobs;
    size_t verified_jobs;
    uint64_t outstanding_bytes;
} RudyTransferQueueStats;

int rudy_transfer_queue_init(RudyTransferQueue *queue,
                             RudyResidencyManager *residency,
                             RudyTransferJob *storage,
                             size_t capacity,
                             uint64_t max_outstanding_bytes);
void rudy_transfer_queue_destroy(RudyTransferQueue *queue);

int rudy_transfer_enqueue(RudyTransferQueue *queue,
                          uint64_t tensor_id,
                          RudyTier destination,
                          int priority,
                          const void *source_handle,
                          void *destination_handle,
                          RudyTransferCopyFn copy_fn,
                          RudyTransferVerifyFn verify_fn,
                          void *callback_ctx,
                          uint64_t *out_job_id);

/* Queued jobs are cancelled immediately. A copying job receives a
 * cooperative cancellation request that chunked adapters can poll. */
int rudy_transfer_cancel(RudyTransferQueue *queue, uint64_t job_id);

/* Processes one highest-priority queued job synchronously.
 * The queue is thread-safe, so callers may run this function from worker
 * threads. Returns 1 when a queued job was processed. */
int rudy_transfer_run_next(RudyTransferQueue *queue, RudyTransferJob *out_result);

int rudy_transfer_snapshot(RudyTransferQueue *queue,
                           uint64_t job_id,
                           RudyTransferJob *out_job);

int rudy_transfer_queue_stats(RudyTransferQueue *queue,
                              RudyTransferQueueStats *out_stats);

#ifdef __cplusplus
}
#endif
#endif

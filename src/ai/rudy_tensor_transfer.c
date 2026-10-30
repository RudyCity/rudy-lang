#include "rudy_tensor_transfer.h"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
typedef CRITICAL_SECTION RudyTransferMutex;
#else
#include <pthread.h>
typedef pthread_mutex_t RudyTransferMutex;
#endif

typedef struct RudyCancelCtx {
    RudyTransferQueue *queue;
    uint64_t job_id;
} RudyCancelCtx;

static int queue_mutex_init(RudyTransferQueue *queue) {
    RudyTransferMutex *m = (RudyTransferMutex *)malloc(sizeof(*m));
    if (!m) return 0;
#ifdef _WIN32
    InitializeCriticalSection(m);
#else
    if (pthread_mutex_init(m, NULL) != 0) {
        free(m);
        return 0;
    }
#endif
    queue->lock = m;
    queue->lock_initialized = 1;
    return 1;
}

static void queue_mutex_destroy(RudyTransferQueue *queue) {
    if (!queue || !queue->lock_initialized || !queue->lock) return;
#ifdef _WIN32
    DeleteCriticalSection((RudyTransferMutex *)queue->lock);
#else
    pthread_mutex_destroy((RudyTransferMutex *)queue->lock);
#endif
    free(queue->lock);
    queue->lock = NULL;
    queue->lock_initialized = 0;
}

static int queue_lock(RudyTransferQueue *queue) {
    if (!queue || !queue->lock_initialized || !queue->lock) return 0;
#ifdef _WIN32
    EnterCriticalSection((RudyTransferMutex *)queue->lock);
    return 1;
#else
    return pthread_mutex_lock((RudyTransferMutex *)queue->lock) == 0;
#endif
}

static void queue_unlock(RudyTransferQueue *queue) {
    if (!queue || !queue->lock_initialized || !queue->lock) return;
#ifdef _WIN32
    LeaveCriticalSection((RudyTransferMutex *)queue->lock);
#else
    pthread_mutex_unlock((RudyTransferMutex *)queue->lock);
#endif
}

static int terminal_state(RudyTransferState state) {
    return state == RUDY_TRANSFER_EMPTY ||
           state == RUDY_TRANSFER_COMMITTED ||
           state == RUDY_TRANSFER_ROLLED_BACK ||
           state == RUDY_TRANSFER_CANCELLED;
}

static RudyTransferJob *find_job_unlocked(RudyTransferQueue *queue, uint64_t job_id) {
    if (!queue || job_id == 0) return NULL;
    for (size_t i = 0; i < queue->capacity; ++i) {
        if (queue->jobs[i].state != RUDY_TRANSFER_EMPTY && queue->jobs[i].job_id == job_id) {
            return &queue->jobs[i];
        }
    }
    return NULL;
}

static void finish_outstanding_unlocked(RudyTransferQueue *queue, RudyTransferJob *job) {
    if (!queue || !job) return;
    if (job->bytes <= queue->outstanding_bytes) queue->outstanding_bytes -= job->bytes;
    else queue->outstanding_bytes = 0;
}

static int should_cancel_job(void *ctx) {
    RudyCancelCtx *cancel = (RudyCancelCtx *)ctx;
    if (!cancel || !cancel->queue || !queue_lock(cancel->queue)) return 1;
    RudyTransferJob *job = find_job_unlocked(cancel->queue, cancel->job_id);
    int requested = !job || job->cancel_requested || job->state == RUDY_TRANSFER_CANCELLED;
    queue_unlock(cancel->queue);
    return requested;
}

int rudy_transfer_queue_init(RudyTransferQueue *queue,
                             RudyResidencyManager *residency,
                             RudyTransferJob *storage,
                             size_t capacity,
                             uint64_t max_outstanding_bytes) {
    if (!queue || !residency || !storage || capacity == 0 || max_outstanding_bytes == 0) return 0;
    memset(queue, 0, sizeof(*queue));
    memset(storage, 0, capacity * sizeof(*storage));
    queue->residency = residency;
    queue->jobs = storage;
    queue->capacity = capacity;
    queue->max_outstanding_bytes = max_outstanding_bytes;
    queue->next_job_id = 1;
    queue->next_sequence = 1;
    if (!queue_mutex_init(queue)) {
        memset(queue, 0, sizeof(*queue));
        return 0;
    }
    return 1;
}

void rudy_transfer_queue_destroy(RudyTransferQueue *queue) {
    if (!queue) return;
    queue_mutex_destroy(queue);
}

int rudy_transfer_enqueue(RudyTransferQueue *queue,
                          uint64_t tensor_id,
                          RudyTier destination,
                          int priority,
                          const void *source_handle,
                          void *destination_handle,
                          RudyTransferCopyFn copy_fn,
                          RudyTransferVerifyFn verify_fn,
                          void *callback_ctx,
                          uint64_t *out_job_id) {
    if (!queue || !copy_fn || !verify_fn || !source_handle || !destination_handle) return 0;

    RudyTensorRecord record;
    if (!rudy_residency_snapshot(queue->residency, tensor_id, &record)) return 0;
    if (record.tier == destination || record.owner_count || record.pin_count || record.inflight_count) return 0;

    if (!queue_lock(queue)) return 0;
    for (size_t i = 0; i < queue->capacity; ++i) {
        RudyTransferJob *existing = &queue->jobs[i];
        if (!terminal_state(existing->state) && existing->tensor_id == tensor_id) {
            queue_unlock(queue);
            return 0;
        }
    }
    if (record.bytes > queue->max_outstanding_bytes ||
        queue->outstanding_bytes > queue->max_outstanding_bytes - record.bytes) {
        queue_unlock(queue);
        return 0;
    }

    RudyTransferJob *slot = NULL;
    for (size_t i = 0; i < queue->capacity; ++i) {
        if (terminal_state(queue->jobs[i].state)) {
            slot = &queue->jobs[i];
            break;
        }
    }
    if (!slot) {
        queue_unlock(queue);
        return 0;
    }

    uint64_t job_id = queue->next_job_id++;
    if (job_id == 0) job_id = queue->next_job_id++;
    uint64_t sequence = queue->next_sequence++;
    if (sequence == 0) sequence = queue->next_sequence++;

    memset(slot, 0, sizeof(*slot));
    slot->job_id = job_id;
    slot->tensor_id = tensor_id;
    slot->expected_generation = record.generation;
    slot->bytes = record.bytes;
    slot->sequence = sequence;
    slot->priority = priority;
    slot->source_tier = record.tier;
    slot->destination_tier = destination;
    slot->state = RUDY_TRANSFER_QUEUED;
    slot->source_handle = source_handle;
    slot->destination_handle = destination_handle;
    slot->copy_fn = copy_fn;
    slot->verify_fn = verify_fn;
    slot->callback_ctx = callback_ctx;
    queue->outstanding_bytes += record.bytes;
    if (out_job_id) *out_job_id = job_id;
    queue_unlock(queue);
    return 1;
}

int rudy_transfer_cancel(RudyTransferQueue *queue, uint64_t job_id) {
    if (!queue_lock(queue)) return 0;
    RudyTransferJob *job = find_job_unlocked(queue, job_id);
    if (!job) {
        queue_unlock(queue);
        return 0;
    }
    if (job->state == RUDY_TRANSFER_QUEUED) {
        job->cancel_requested = 1;
        job->state = RUDY_TRANSFER_CANCELLED;
        finish_outstanding_unlocked(queue, job);
        queue_unlock(queue);
        return 1;
    }
    if (job->state == RUDY_TRANSFER_COPYING) {
        job->cancel_requested = 1;
        queue_unlock(queue);
        return 1;
    }
    queue_unlock(queue);
    return 0;
}

int rudy_transfer_snapshot(RudyTransferQueue *queue,
                           uint64_t job_id,
                           RudyTransferJob *out_job) {
    if (!out_job || !queue_lock(queue)) return 0;
    RudyTransferJob *job = find_job_unlocked(queue, job_id);
    if (!job) {
        queue_unlock(queue);
        return 0;
    }
    *out_job = *job;
    queue_unlock(queue);
    return 1;
}

int rudy_transfer_run_next(RudyTransferQueue *queue, RudyTransferJob *out_result) {
    if (!queue_lock(queue)) return 0;
    RudyTransferJob *job = NULL;
    for (size_t i = 0; i < queue->capacity; ++i) {
        RudyTransferJob *candidate = &queue->jobs[i];
        if (candidate->state != RUDY_TRANSFER_QUEUED) continue;
        if (!job || candidate->priority > job->priority ||
            (candidate->priority == job->priority && candidate->sequence < job->sequence)) {
            job = candidate;
        }
    }
    if (!job) {
        queue_unlock(queue);
        return 0;
    }

    job->state = RUDY_TRANSFER_COPYING;
    RudyTransferJob local = *job;
    RudyCancelCtx cancel_ctx = { queue, local.job_id };
    queue_unlock(queue);

    RudyTensorRecord current;
    int began = rudy_residency_snapshot(queue->residency, local.tensor_id, &current) &&
                current.generation == local.expected_generation &&
                current.tier == local.source_tier &&
                rudy_residency_begin_io(queue->residency, local.tensor_id);

    int copied = began && !should_cancel_job(&cancel_ctx) &&
                 local.copy_fn(local.callback_ctx,
                               local.tensor_id,
                               local.source_handle,
                               local.destination_handle,
                               local.bytes,
                               should_cancel_job,
                               &cancel_ctx);

    int cancelled = should_cancel_job(&cancel_ctx);
    int verified = copied && !cancelled &&
                   local.verify_fn(local.callback_ctx,
                                   local.tensor_id,
                                   local.destination_handle,
                                   local.bytes,
                                   &current);

    cancelled = cancelled || should_cancel_job(&cancel_ctx);
    if (verified && !cancelled) {
        if (queue_lock(queue)) {
            RudyTransferJob *live = find_job_unlocked(queue, local.job_id);
            if (live) live->state = RUDY_TRANSFER_VERIFIED;
            queue_unlock(queue);
        }
    }

    int committed = verified && !cancelled &&
                    rudy_residency_commit_transfer(queue->residency,
                                                   local.tensor_id,
                                                   local.destination_tier,
                                                   local.expected_generation);

    if (!committed && began) {
        (void)rudy_residency_abort_transfer(queue->residency,
                                            local.tensor_id,
                                            local.expected_generation);
    }

    if (!queue_lock(queue)) return 0;
    RudyTransferJob *live = find_job_unlocked(queue, local.job_id);
    if (!live) {
        queue_unlock(queue);
        return 0;
    }
    cancelled = cancelled || live->cancel_requested;
    live->state = cancelled ? RUDY_TRANSFER_CANCELLED :
                  (committed ? RUDY_TRANSFER_COMMITTED : RUDY_TRANSFER_ROLLED_BACK);
    finish_outstanding_unlocked(queue, live);
    if (out_result) *out_result = *live;
    queue_unlock(queue);
    return 1;
}

int rudy_transfer_queue_stats(RudyTransferQueue *queue,
                              RudyTransferQueueStats *out_stats) {
    if (!out_stats || !queue_lock(queue)) return 0;
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->outstanding_bytes = queue->outstanding_bytes;
    for (size_t i = 0; i < queue->capacity; ++i) {
        switch (queue->jobs[i].state) {
            case RUDY_TRANSFER_QUEUED: out_stats->queued_jobs++; break;
            case RUDY_TRANSFER_COPYING: out_stats->copying_jobs++; break;
            case RUDY_TRANSFER_VERIFIED: out_stats->verified_jobs++; break;
            default: break;
        }
    }
    queue_unlock(queue);
    return 1;
}

#include "rudy_tensor_transfer.h"
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

typedef struct FaultCtx {
    int fail_copy;
    int fail_verify;
} FaultCtx;

static void sleep_millis(int ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
#endif
}

static int copy_bytes(void *ctx, uint64_t tensor_id, const void *src, void *dst, uint64_t bytes,
                      RudyTransferCancelFn should_cancel, void *cancel_ctx) {
    FaultCtx *f = (FaultCtx *)ctx;
    (void)tensor_id;
    if (f && f->fail_copy) return 0;
    if (should_cancel && should_cancel(cancel_ctx)) return 0;
    memcpy(dst, src, (size_t)bytes);
    return 1;
}

static int slow_copy(void *ctx, uint64_t tensor_id, const void *src, void *dst, uint64_t bytes,
                     RudyTransferCancelFn should_cancel, void *cancel_ctx) {
    (void)ctx;
    (void)tensor_id;
    const unsigned char *s = (const unsigned char *)src;
    unsigned char *d = (unsigned char *)dst;
    for (uint64_t i = 0; i < bytes; ++i) {
        if (should_cancel && should_cancel(cancel_ctx)) return 0;
        d[i] = s[i];
        sleep_millis(2);
    }
    return 1;
}

static int verify_bytes(void *ctx, uint64_t tensor_id, const void *dst, uint64_t bytes,
                        const RudyTensorRecord *expected) {
    FaultCtx *f = (FaultCtx *)ctx;
    (void)tensor_id;
    if (f && f->fail_verify) return 0;
    return expected && rudy_tensor_hash64(dst, (size_t)bytes) == expected->content_hash;
}

#ifdef _WIN32
typedef struct RunCtx { RudyTransferQueue *queue; RudyTransferJob result; int ran; } RunCtx;
static DWORD WINAPI run_worker(LPVOID arg) {
    RunCtx *ctx = (RunCtx *)arg;
    ctx->ran = rudy_transfer_run_next(ctx->queue, &ctx->result);
    return 0;
}
#else
#include <pthread.h>
typedef struct RunCtx { RudyTransferQueue *queue; RudyTransferJob result; int ran; } RunCtx;
static void *run_worker(void *arg) {
    RunCtx *ctx = (RunCtx *)arg;
    ctx->ran = rudy_transfer_run_next(ctx->queue, &ctx->result);
    return NULL;
}
#endif

int main(void) {
    RudyTensorRecord records[5];
    RudyResidencyManager residency;
    RudyTransferJob jobs[5];
    RudyTransferQueue queue;
    char src_a[] = "abcdefgh";
    char dst_a[sizeof(src_a)] = {0};
    char src_b[] = "12345678";
    char dst_b[sizeof(src_b)] = {0};
    char src_big[40];
    char dst_big[40] = {0};
    char src_slow[] = "cancel-me-mid-copy";
    char dst_slow[sizeof(src_slow)] = {0};
    FaultCtx ok = {0, 0};
    FaultCtx fail_copy = {1, 0};
    FaultCtx fail_verify = {0, 1};
    uint64_t job_id = 0, low_job = 0, high_job = 0;
    RudyTransferJob result;
    RudyTensorRecord snap;

    memset(src_big, 'x', sizeof(src_big));

    CHECK(rudy_residency_init(&residency, records, 5, 256, 256, 512));
    CHECK(rudy_residency_register(&residency, 101, rudy_tensor_hash64(src_a, sizeof(src_a)), sizeof(src_a), RUDY_TIER_VRAM));
    CHECK(rudy_residency_register(&residency, 202, rudy_tensor_hash64(src_b, sizeof(src_b)), sizeof(src_b), RUDY_TIER_VRAM));
    CHECK(rudy_residency_register(&residency, 303, rudy_tensor_hash64(src_big, sizeof(src_big)), sizeof(src_big), RUDY_TIER_RAM));
    CHECK(rudy_residency_register(&residency, 404, rudy_tensor_hash64(src_slow, sizeof(src_slow)), sizeof(src_slow), RUDY_TIER_VRAM));
    CHECK(rudy_transfer_queue_init(&queue, &residency, jobs, 5, 64));

    CHECK(rudy_transfer_enqueue(&queue, 303, RUDY_TIER_DISK, 1, src_big, dst_big, copy_bytes, verify_bytes, &ok, &job_id));

    CHECK(rudy_transfer_enqueue(&queue, 101, RUDY_TIER_RAM, 10, src_a, dst_a, copy_bytes, verify_bytes, &ok, &job_id));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.job_id == job_id && result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(memcmp(src_a, dst_a, sizeof(src_a)) == 0);
    CHECK(rudy_residency_snapshot(&residency, 101, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2 && snap.inflight_count == 0);

    memset(dst_b, 0, sizeof(dst_b));
    CHECK(rudy_transfer_enqueue(&queue, 202, RUDY_TIER_RAM, 5, src_b, dst_b, copy_bytes, verify_bytes, &fail_copy, &job_id));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.state == RUDY_TRANSFER_ROLLED_BACK);
    CHECK(rudy_residency_snapshot(&residency, 202, &snap));
    CHECK(snap.tier == RUDY_TIER_VRAM && snap.generation == 1 && snap.inflight_count == 0);

    CHECK(rudy_transfer_enqueue(&queue, 202, RUDY_TIER_RAM, 5, src_b, dst_b, copy_bytes, verify_bytes, &fail_verify, &job_id));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.state == RUDY_TRANSFER_ROLLED_BACK);

    CHECK(rudy_transfer_enqueue(&queue, 202, RUDY_TIER_DISK, 1, src_b, dst_b, copy_bytes, verify_bytes, &ok, &job_id));
    CHECK(rudy_transfer_cancel(&queue, job_id));
    CHECK(rudy_transfer_snapshot(&queue, job_id, &result));
    CHECK(result.state == RUDY_TRANSFER_CANCELLED);

    CHECK(rudy_transfer_enqueue(&queue, 101, RUDY_TIER_DISK, 2, src_a, dst_a, copy_bytes, verify_bytes, &ok, &low_job));
    CHECK(!rudy_transfer_enqueue(&queue, 101, RUDY_TIER_VRAM, 100, src_a, dst_a, copy_bytes, verify_bytes, &ok, NULL));
    CHECK(rudy_transfer_enqueue(&queue, 202, RUDY_TIER_RAM, 9, src_b, dst_b, copy_bytes, verify_bytes, &ok, &high_job));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.job_id == high_job && result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.job_id == low_job && result.state == RUDY_TRANSFER_COMMITTED);

    /* Cooperative mid-copy cancellation from a second thread. */
    CHECK(rudy_transfer_enqueue(&queue, 404, RUDY_TIER_RAM, 50, src_slow, dst_slow, slow_copy, verify_bytes, &ok, &job_id));
    RunCtx run = { &queue, {0}, 0 };
#ifdef _WIN32
    HANDLE thread = CreateThread(NULL, 0, run_worker, &run, 0, NULL);
    CHECK(thread != NULL);
    sleep_millis(8);
    CHECK(rudy_transfer_cancel(&queue, job_id));
    CHECK(WaitForSingleObject(thread, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(thread);
#else
    pthread_t thread;
    CHECK(pthread_create(&thread, NULL, run_worker, &run) == 0);
    sleep_millis(8);
    CHECK(rudy_transfer_cancel(&queue, job_id));
    CHECK(pthread_join(thread, NULL) == 0);
#endif
    CHECK(run.ran && run.result.state == RUDY_TRANSFER_CANCELLED);
    CHECK(rudy_residency_snapshot(&residency, 404, &snap));
    CHECK(snap.tier == RUDY_TIER_VRAM && snap.generation == 1 && snap.inflight_count == 0);

    /* Remaining oversized-ish queued job is still processable and bounded. */
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.tensor_id == 303 && result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(queue.outstanding_bytes == 0);

    rudy_transfer_queue_destroy(&queue);
    CHECK(rudy_residency_unregister(&residency, 101));
    CHECK(rudy_residency_unregister(&residency, 202));
    CHECK(rudy_residency_unregister(&residency, 303));
    CHECK(rudy_residency_unregister(&residency, 404));
    rudy_residency_destroy(&residency);
    puts("tensor transfer priority/rollback/cooperative-cancel: PASS");
    return 0;
}

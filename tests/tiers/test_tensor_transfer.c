#include "rudy_tensor_transfer.h"
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

typedef struct FaultCtx {
    int fail_copy;
    int fail_verify;
} FaultCtx;

static int copy_bytes(void *ctx, uint64_t tensor_id, const void *src, void *dst, uint64_t bytes) {
    FaultCtx *f = (FaultCtx *)ctx;
    (void)tensor_id;
    if (f && f->fail_copy) return 0;
    memcpy(dst, src, (size_t)bytes);
    return 1;
}

static int verify_bytes(void *ctx, uint64_t tensor_id, const void *dst, uint64_t bytes, uint64_t expected_hash) {
    FaultCtx *f = (FaultCtx *)ctx;
    (void)tensor_id;
    if (f && f->fail_verify) return 0;
    return rudy_tensor_hash64(dst, (size_t)bytes) == expected_hash;
}

int main(void) {
    RudyTensorRecord records[4];
    RudyResidencyManager residency;
    RudyTransferJob jobs[4];
    RudyTransferQueue queue;
    char src_a[] = "abcdefgh";
    char dst_a[sizeof(src_a)] = {0};
    char src_b[] = "12345678";
    char dst_b[sizeof(src_b)] = {0};
    char src_big[40];
    char dst_big[40] = {0};
    FaultCtx ok = {0, 0};
    FaultCtx fail_copy = {1, 0};
    FaultCtx fail_verify = {0, 1};
    uint64_t job_id = 0;
    uint64_t low_job = 0;
    uint64_t high_job = 0;
    RudyTransferJob result;
    RudyTensorRecord snap;

    memset(src_big, 'x', sizeof(src_big));

    CHECK(rudy_residency_init(&residency, records, 4, 128, 128, 512));
    CHECK(rudy_residency_register(&residency, 101, rudy_tensor_hash64(src_a, sizeof(src_a)), sizeof(src_a), RUDY_TIER_VRAM));
    CHECK(rudy_residency_register(&residency, 202, rudy_tensor_hash64(src_b, sizeof(src_b)), sizeof(src_b), RUDY_TIER_VRAM));
    CHECK(rudy_residency_register(&residency, 303, rudy_tensor_hash64(src_big, sizeof(src_big)), sizeof(src_big), RUDY_TIER_RAM));
    CHECK(rudy_transfer_queue_init(&queue, &residency, jobs, 4, 32));

    /* A tensor larger than queue byte budget cannot be scheduled. */
    CHECK(!rudy_transfer_enqueue(&queue, 303, RUDY_TIER_DISK, 1, src_big, dst_big, copy_bytes, verify_bytes, &ok, &job_id));

    /* Successful copy commits residency only after verification. */
    CHECK(rudy_transfer_enqueue(&queue, 101, RUDY_TIER_RAM, 10, src_a, dst_a, copy_bytes, verify_bytes, &ok, &job_id));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.job_id == job_id && result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(memcmp(src_a, dst_a, sizeof(src_a)) == 0);
    CHECK(rudy_residency_snapshot(&residency, 101, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2 && snap.inflight_count == 0);

    /* Copy failure rolls back metadata. */
    memset(dst_b, 0, sizeof(dst_b));
    CHECK(rudy_transfer_enqueue(&queue, 202, RUDY_TIER_RAM, 5, src_b, dst_b, copy_bytes, verify_bytes, &fail_copy, &job_id));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.state == RUDY_TRANSFER_ROLLED_BACK);
    CHECK(rudy_residency_snapshot(&residency, 202, &snap));
    CHECK(snap.tier == RUDY_TIER_VRAM && snap.generation == 1 && snap.inflight_count == 0);

    /* Verification failure also rolls back residency even though bytes copied. */
    CHECK(rudy_transfer_enqueue(&queue, 202, RUDY_TIER_RAM, 5, src_b, dst_b, copy_bytes, verify_bytes, &fail_verify, &job_id));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.state == RUDY_TRANSFER_ROLLED_BACK);
    CHECK(rudy_residency_snapshot(&residency, 202, &snap));
    CHECK(snap.tier == RUDY_TIER_VRAM && snap.generation == 1 && snap.inflight_count == 0);

    /* Queued cancellation never starts I/O or changes residency. */
    CHECK(rudy_transfer_enqueue(&queue, 202, RUDY_TIER_DISK, 1, src_b, dst_b, copy_bytes, verify_bytes, &ok, &job_id));
    CHECK(rudy_transfer_cancel(&queue, job_id));
    CHECK(rudy_transfer_snapshot(&queue, job_id, &result));
    CHECK(result.state == RUDY_TRANSFER_CANCELLED);
    CHECK(rudy_residency_snapshot(&residency, 202, &snap));
    CHECK(snap.tier == RUDY_TIER_VRAM && snap.inflight_count == 0);
    CHECK(queue.outstanding_bytes == 0);

    /* One tensor cannot have two queued transfers; higher priority wins globally. */
    CHECK(rudy_transfer_enqueue(&queue, 101, RUDY_TIER_DISK, 1, src_a, dst_a, copy_bytes, verify_bytes, &ok, &low_job));
    CHECK(!rudy_transfer_enqueue(&queue, 101, RUDY_TIER_VRAM, 100, src_a, dst_a, copy_bytes, verify_bytes, &ok, NULL));
    CHECK(rudy_transfer_enqueue(&queue, 202, RUDY_TIER_RAM, 9, src_b, dst_b, copy_bytes, verify_bytes, &ok, &high_job));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.job_id == high_job && result.tensor_id == 202 && result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.job_id == low_job && result.tensor_id == 101 && result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(queue.outstanding_bytes == 0);

    rudy_transfer_queue_destroy(&queue);
    CHECK(rudy_residency_unregister(&residency, 101));
    CHECK(rudy_residency_unregister(&residency, 202));
    CHECK(rudy_residency_unregister(&residency, 303));
    rudy_residency_destroy(&residency);
    puts("tensor transfer budget/priority/commit/rollback/cancel: PASS");
    return 0;
}

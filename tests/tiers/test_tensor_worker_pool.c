#include "rudy_tensor_worker_pool.h"

#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int copy_bytes(void *ctx,
                      uint64_t tensor_id,
                      const void *source,
                      void *destination,
                      uint64_t bytes,
                      RudyTransferCancelFn should_cancel,
                      void *cancel_ctx) {
    (void)ctx;
    (void)tensor_id;
    if (should_cancel && should_cancel(cancel_ctx)) return 0;
    memcpy(destination, source, (size_t)bytes);
    return 1;
}

static int verify_bytes(void *ctx,
                        uint64_t tensor_id,
                        const void *destination,
                        uint64_t bytes,
                        const RudyTensorRecord *expected) {
    (void)ctx;
    (void)tensor_id;
    return expected &&
           rudy_tensor_hash64(destination, (size_t)bytes) == expected->content_hash;
}

int main(void) {
    RudyTensorRecord records[3];
    RudyResidencyManager residency;
    RudyTransferJob jobs[4];
    RudyTransferQueue queue;
    RudyTransferWorkerPool pool;

    char src_a[] = "worker-a";
    char src_b[] = "worker-b";
    char src_c[] = "worker-c";
    char dst_a[sizeof(src_a)] = {0};
    char dst_b[sizeof(src_b)] = {0};
    char dst_c[sizeof(src_c)] = {0};

    CHECK(rudy_residency_init(&residency, records, 3, 0, 256, 256));
    CHECK(rudy_residency_register(&residency, 1, rudy_tensor_hash64(src_a, sizeof(src_a)), sizeof(src_a), RUDY_TIER_DISK));
    CHECK(rudy_residency_register(&residency, 2, rudy_tensor_hash64(src_b, sizeof(src_b)), sizeof(src_b), RUDY_TIER_DISK));
    CHECK(rudy_residency_register(&residency, 3, rudy_tensor_hash64(src_c, sizeof(src_c)), sizeof(src_c), RUDY_TIER_DISK));

    CHECK(rudy_transfer_queue_init(&queue, &residency, jobs, 4, 128));
    CHECK(rudy_transfer_worker_pool_init(&pool, &queue, 2));

    CHECK(rudy_transfer_worker_pool_enqueue(&pool, 1, RUDY_TIER_RAM, 1,
                                            src_a, dst_a,
                                            copy_bytes, verify_bytes,
                                            NULL, NULL));
    CHECK(rudy_transfer_worker_pool_enqueue(&pool, 2, RUDY_TIER_RAM, 3,
                                            src_b, dst_b,
                                            copy_bytes, verify_bytes,
                                            NULL, NULL));
    CHECK(rudy_transfer_worker_pool_enqueue(&pool, 3, RUDY_TIER_RAM, 2,
                                            src_c, dst_c,
                                            copy_bytes, verify_bytes,
                                            NULL, NULL));

    CHECK(rudy_transfer_worker_pool_wait_idle(&pool, 3000));

    RudyTransferQueueStats stats;
    CHECK(rudy_transfer_queue_stats(&queue, &stats));
    CHECK(stats.queued_jobs == 0 && stats.copying_jobs == 0 &&
          stats.verified_jobs == 0 && stats.outstanding_bytes == 0);

    RudyTensorRecord snap;
    CHECK(rudy_residency_snapshot(&residency, 1, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2);
    CHECK(rudy_residency_snapshot(&residency, 2, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2);
    CHECK(rudy_residency_snapshot(&residency, 3, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2);

    CHECK(memcmp(src_a, dst_a, sizeof(src_a)) == 0);
    CHECK(memcmp(src_b, dst_b, sizeof(src_b)) == 0);
    CHECK(memcmp(src_c, dst_c, sizeof(src_c)) == 0);

    rudy_transfer_worker_pool_destroy(&pool);
    rudy_transfer_queue_destroy(&queue);
    CHECK(rudy_residency_unregister(&residency, 1));
    CHECK(rudy_residency_unregister(&residency, 2));
    CHECK(rudy_residency_unregister(&residency, 3));
    rudy_residency_destroy(&residency);

    puts("managed transfer worker pool: PASS");
    return 0;
}

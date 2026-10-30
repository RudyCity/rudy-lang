#include "rudy_sha256.h"
#include "rudy_tensor_cuda_adapter.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

typedef struct FakeCuda {
    int available;
    int h2d_calls;
    int d2h_calls;
    int fail_h2d_on_call;
    int memset_calls;
    int sync_calls;
} FakeCuda;

static int fake_available(void *ctx) {
    return ((FakeCuda *)ctx)->available;
}

static void *fake_alloc(void *ctx, size_t bytes) {
    (void)ctx;
    return calloc(bytes, 1);
}

static void fake_free(void *ctx, void *ptr) {
    (void)ctx;
    free(ptr);
}

static int fake_h2d(void *ctx, void *dst, const void *src, size_t bytes) {
    FakeCuda *cuda = (FakeCuda *)ctx;
    cuda->h2d_calls++;
    if (cuda->fail_h2d_on_call > 0 &&
        cuda->h2d_calls == cuda->fail_h2d_on_call) {
        return 0;
    }
    memcpy(dst, src, bytes);
    return 1;
}

static int fake_d2h(void *ctx, void *dst, const void *src, size_t bytes) {
    FakeCuda *cuda = (FakeCuda *)ctx;
    cuda->d2h_calls++;
    memcpy(dst, src, bytes);
    return 1;
}

static int fake_memset_zero(void *ctx, void *dst, size_t bytes) {
    FakeCuda *cuda = (FakeCuda *)ctx;
    cuda->memset_calls++;
    memset(dst, 0, bytes);
    return 1;
}

static void fake_sync(void *ctx) {
    ((FakeCuda *)ctx)->sync_calls++;
}

int main(void) {
    FakeCuda fake = {1, 0, 0, 0, 0, 0};
    RudyCudaTransferBackend backend = {
        &fake,
        fake_available,
        fake_alloc,
        fake_free,
        fake_h2d,
        fake_d2h,
        fake_memset_zero,
        fake_sync
    };

    unsigned char payload[] = "cuda-transfer-page";
    unsigned char roundtrip[sizeof(payload)] = {0};
    uint8_t sha[32] = {0};
    compute_sha256_raw(payload, sizeof(payload), sha);

    RudyTensorRecord records[2];
    RudyResidencyManager residency;
    RudyTransferJob jobs[2];
    RudyTransferQueue queue;
    RudyCudaBufferHandle device = {0};
    RudyMemoryReadHandle host_source = {payload, sizeof(payload), 4};
    RudyMemoryWriteHandle host_destination = {roundtrip, sizeof(roundtrip)};
    RudyTransferJob result;
    RudyTensorRecord snap;

    CHECK(rudy_residency_init(&residency, records, 2, 256, 256, 0));
    CHECK(rudy_residency_register(&residency, 501,
                                  rudy_tensor_hash64(payload, sizeof(payload)),
                                  sizeof(payload),
                                  RUDY_TIER_RAM));
    CHECK(rudy_residency_set_sha256(&residency, 501, sha));
    CHECK(rudy_transfer_queue_init(&queue, &residency, jobs, 2, 256));
    CHECK(rudy_cuda_buffer_alloc(&device, sizeof(payload), &backend));

    CHECK(rudy_transfer_enqueue(&queue, 501, RUDY_TIER_VRAM, 10,
                                &host_source, &device,
                                rudy_transfer_copy_memory_to_cuda,
                                rudy_transfer_verify_cuda_sha256,
                                NULL, NULL));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(rudy_residency_snapshot(&residency, 501, &snap));
    CHECK(snap.tier == RUDY_TIER_VRAM && snap.generation == 2);
    CHECK(fake.h2d_calls > 1 && fake.d2h_calls >= 1 && fake.sync_calls >= 2);

    CHECK(rudy_transfer_enqueue(&queue, 501, RUDY_TIER_RAM, 10,
                                &device, &host_destination,
                                rudy_transfer_copy_cuda_to_memory,
                                rudy_transfer_verify_memory_sha256,
                                NULL, NULL));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(memcmp(payload, roundtrip, sizeof(payload)) == 0);
    CHECK(rudy_residency_snapshot(&residency, 501, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 3);

    /* Inject an H2D failure on the second chunk. Destination must be zeroed
     * and residency must remain on RAM. */
    unsigned char payload2[] = "cuda-failure-test";
    uint8_t sha2[32] = {0};
    compute_sha256_raw(payload2, sizeof(payload2), sha2);
    RudyMemoryReadHandle source2 = {payload2, sizeof(payload2), 4};
    RudyCudaBufferHandle device2 = {0};

    CHECK(rudy_residency_register(&residency, 502,
                                  rudy_tensor_hash64(payload2, sizeof(payload2)),
                                  sizeof(payload2),
                                  RUDY_TIER_RAM));
    CHECK(rudy_residency_set_sha256(&residency, 502, sha2));
    CHECK(rudy_cuda_buffer_alloc(&device2, sizeof(payload2), &backend));

    fake.h2d_calls = 0;
    fake.fail_h2d_on_call = 2;
    CHECK(rudy_transfer_enqueue(&queue, 502, RUDY_TIER_VRAM, 5,
                                &source2, &device2,
                                rudy_transfer_copy_memory_to_cuda,
                                rudy_transfer_verify_cuda_sha256,
                                NULL, NULL));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.state == RUDY_TRANSFER_ROLLED_BACK);
    CHECK(rudy_residency_snapshot(&residency, 502, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 1);
    CHECK(fake.memset_calls >= 1);
    for (size_t i = 0; i < sizeof(payload2); ++i) {
        CHECK(((unsigned char *)device2.device_ptr)[i] == 0);
    }

    rudy_cuda_buffer_release(&device2);
    rudy_cuda_buffer_release(&device);
    rudy_transfer_queue_destroy(&queue);
    CHECK(rudy_residency_unregister(&residency, 501));
    CHECK(rudy_residency_unregister(&residency, 502));
    rudy_residency_destroy(&residency);

    puts("CUDA adapter H2D/D2H/SHA-256/failure rollback: PASS");
    return 0;
}

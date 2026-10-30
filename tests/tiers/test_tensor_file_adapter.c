#include "rudy_sha256.h"
#include "rudy_tensor_file_adapter.h"
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int never_cancel(void *ctx) {
    (void)ctx;
    return 0;
}

int main(void) {
    const char *path = "rudy_file_adapter_fixture.bin";
    const unsigned char payload[] = "cold-page-data-for-rudy";
    const uint64_t bytes = sizeof(payload);
    unsigned char output[sizeof(payload)];
    uint8_t sha[32] = {0};
    char sha_hex[65] = {0};

    compute_sha256_raw(payload, sizeof(payload), sha);
    compute_sha256((const uint8_t *)"abc", 3, sha_hex);
    CHECK(strcmp(sha_hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);

    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    CHECK(fwrite("xxxx", 1, 4, f) == 4);
    CHECK(fwrite(payload, 1, sizeof(payload), f) == sizeof(payload));
    fclose(f);

    RudyTensorRecord records[1];
    RudyResidencyManager residency;
    RudyTransferJob jobs[1];
    RudyTransferQueue queue;
    RudyFileReadHandle source = { path, 4, 3 };
    RudyMemoryWriteHandle destination = { output, sizeof(output) };
    RudyTransferJob result;
    RudyTensorRecord snap;
    uint64_t job_id = 0;

    memset(output, 0, sizeof(output));
    CHECK(rudy_residency_init(&residency, records, 1, 0, 256, 512));
    CHECK(rudy_residency_register(&residency, 9001, rudy_tensor_hash64(payload, sizeof(payload)), sizeof(payload), RUDY_TIER_DISK));
    CHECK(rudy_residency_set_sha256(&residency, 9001, sha));
    CHECK(rudy_transfer_queue_init(&queue, &residency, jobs, 1, 256));

    CHECK(rudy_transfer_enqueue(&queue, 9001, RUDY_TIER_RAM, 1,
                                &source, &destination,
                                rudy_transfer_copy_file_to_memory,
                                rudy_transfer_verify_memory_sha256,
                                NULL, &job_id));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.job_id == job_id && result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(memcmp(output, payload, sizeof(payload)) == 0);
    CHECK(rudy_residency_snapshot(&residency, 9001, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2 && snap.has_sha256);

    /* Direct adapter rejects short reads and clears partial output. */
    source.offset = 4 + sizeof(payload) - 2;
    memset(output, 0xAA, sizeof(output));
    CHECK(!rudy_transfer_copy_file_to_memory(NULL, 1, &source, &destination, sizeof(payload), never_cancel, NULL));
    CHECK(output[0] == 0);

    rudy_transfer_queue_destroy(&queue);
    CHECK(rudy_residency_unregister(&residency, 9001));
    rudy_residency_destroy(&residency);
    remove(path);

    puts("file->RAM chunk prefetch + SHA-256 verification: PASS");
    return 0;
}

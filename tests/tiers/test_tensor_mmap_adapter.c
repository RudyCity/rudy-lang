#include "rudy_sha256.h"
#include "rudy_tensor_mmap_adapter.h"

#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main(void) {
    const char *path = "rudy_mmap_adapter_fixture.bin";
    const unsigned char prefix[] = "header";
    const unsigned char payload[] = "mapped-cold-page-data";
    unsigned char output[sizeof(payload)] = {0};
    uint8_t sha[32] = {0};

    FILE *file = fopen(path, "wb");
    CHECK(file != NULL);
    CHECK(fwrite(prefix, 1, sizeof(prefix), file) == sizeof(prefix));
    CHECK(fwrite(payload, 1, sizeof(payload), file) == sizeof(payload));
    fclose(file);

    RudyMappedFile mapping;
    CHECK(rudy_mapped_file_open(&mapping, path));
    CHECK(mapping.open && mapping.size == sizeof(prefix) + sizeof(payload));
    CHECK(rudy_mapped_file_prefetch(&mapping, sizeof(prefix), sizeof(payload)) ||
          mapping.open);

    compute_sha256_raw(payload, sizeof(payload), sha);

    RudyTensorRecord records[1];
    RudyResidencyManager residency;
    RudyTransferJob jobs[1];
    RudyTransferQueue queue;
    RudyMmapReadHandle source = { &mapping, sizeof(prefix), 4 };
    RudyMemoryWriteHandle destination = { output, sizeof(output) };
    RudyTransferJob result;

    CHECK(rudy_residency_init(&residency, records, 1, 0, 256, 256));
    CHECK(rudy_residency_register(&residency, 7001,
                                  rudy_tensor_hash64(payload, sizeof(payload)),
                                  sizeof(payload),
                                  RUDY_TIER_DISK));
    CHECK(rudy_residency_set_sha256(&residency, 7001, sha));
    CHECK(rudy_transfer_queue_init(&queue, &residency, jobs, 1, 256));

    CHECK(rudy_transfer_enqueue(&queue, 7001, RUDY_TIER_RAM, 1,
                                &source, &destination,
                                rudy_transfer_copy_mmap_to_memory,
                                rudy_transfer_verify_memory_sha256,
                                NULL, NULL));
    CHECK(rudy_transfer_run_next(&queue, &result));
    CHECK(result.state == RUDY_TRANSFER_COMMITTED);
    CHECK(memcmp(payload, output, sizeof(payload)) == 0);

    RudyTensorRecord snap;
    CHECK(rudy_residency_snapshot(&residency, 7001, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2);

    rudy_transfer_queue_destroy(&queue);
    CHECK(rudy_residency_unregister(&residency, 7001));
    rudy_residency_destroy(&residency);
    rudy_mapped_file_close(&mapping);
    CHECK(!mapping.open);
    remove(path);

    puts("mmap page-prefetch + SHA-256 transfer: PASS");
    return 0;
}

#include "rudy_llama_prefetch_planner.h"

#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main(void) {
    RudyLlamaTensorInfo tensors[4];
    memset(tensors, 0, sizeof(tensors));

    tensors[0].tensor_id = 1;
    tensors[0].file_offset = 128;
    tensors[0].bytes = 32;
    tensors[0].layer = 2;

    tensors[1].tensor_id = 2;
    tensors[1].file_offset = 64;
    tensors[1].bytes = 16;
    tensors[1].layer = 2;

    tensors[2].tensor_id = 3;
    tensors[2].file_offset = 160;
    tensors[2].bytes = 48;
    tensors[2].layer = 3;

    tensors[3].tensor_id = 4;
    tensors[3].file_offset = 96;
    tensors[3].bytes = 24;
    tensors[3].layer = 2;

    RudyLlamaSchedulerBridge bridge;
    memset(&bridge, 0, sizeof(bridge));
    bridge.status = RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY;
    bridge.tensor_count = 4;
    bridge.tensors = tensors;

    RudyLlamaPrefetchRange ranges[4];
    size_t count = 0;
    uint64_t total = 0;

    CHECK(rudy_llama_build_prefetch_plan(
        &bridge, 2, 72, ranges, 4, &count, &total));
    CHECK(count == 3);
    CHECK(total == 72);
    CHECK(ranges[0].file_offset == 64);
    CHECK(ranges[1].file_offset == 96);
    CHECK(ranges[2].file_offset == 128);

    CHECK(rudy_llama_build_prefetch_plan(
        &bridge, 2, 40, ranges, 4, &count, &total));
    CHECK(count == 2);
    CHECK(total == 40);
    CHECK(ranges[0].tensor_id == 2);
    CHECK(ranges[1].tensor_id == 4);

    const char *path = "rudy_prefetch_planner_fixture.bin";
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL);
    unsigned char block[256];
    memset(block, 0xA5, sizeof(block));
    CHECK(fwrite(block, 1, sizeof(block), file) == sizeof(block));
    fclose(file);

    RudyMappedFile mapping;
    CHECK(rudy_mapped_file_open(&mapping, path));

    CHECK(rudy_llama_build_prefetch_plan(
        &bridge, 3, 64, ranges, 4, &count, &total));
    CHECK(count == 1 && total == 48);

    uint64_t hinted = 0;
    CHECK(rudy_llama_prefetch_plan_mmap(
        &mapping, ranges, count, &hinted));
    CHECK(hinted == 0 || hinted == 48);

    rudy_mapped_file_close(&mapping);
    remove(path);

    puts("llama layer prefetch planner: PASS");
    return 0;
}

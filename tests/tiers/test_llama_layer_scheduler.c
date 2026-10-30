#include "rudy_llama_layer_scheduler.h"

#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static void set_tensor(RudyLlamaTensorInfo *tensor,
                       uint64_t id,
                       uint64_t offset,
                       int32_t layer,
                       const char *name) {
    memset(tensor, 0, sizeof(*tensor));
    tensor->tensor_id = id;
    tensor->file_offset = offset;
    tensor->bytes = 16;
    tensor->layer = layer;
    tensor->device_tier = RUDY_TIER_DISK;
    snprintf(tensor->name, sizeof(tensor->name), "%s", name);
}

int main(void) {
    const char *path = "rudy_layer_scheduler_fixture.bin";
    unsigned char bytes[256];
    for (size_t i = 0; i < sizeof(bytes); ++i) {
        bytes[i] = (unsigned char)((i * 7) & 0xFF);
    }

    FILE *file = fopen(path, "wb");
    CHECK(file != NULL);
    CHECK(fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes));
    fclose(file);

    RudyLlamaTensorInfo tensors[6];
    set_tensor(&tensors[0], 10, 32, 0, "blk.0.attn_q.weight");
    set_tensor(&tensors[1], 11, 48, 0, "blk.0.attn_k.weight");
    set_tensor(&tensors[2], 20, 64, 1, "blk.1.attn_q.weight");
    set_tensor(&tensors[3], 21, 80, 1, "blk.1.attn_k.weight");
    set_tensor(&tensors[4], 30, 96, 2, "blk.2.attn_q.weight");
    set_tensor(&tensors[5], 31, 112, 2, "blk.2.attn_k.weight");

    RudyLlamaSchedulerBridge bridge;
    memset(&bridge, 0, sizeof(bridge));
    bridge.status = RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY;
    bridge.tensor_count = 6;
    bridge.tensors = tensors;

    RudyLlamaLayerCache cache;
    CHECK(rudy_llama_layer_cache_init(
        &cache, &bridge, path, 64, 2));

    RudyLlamaLayerScheduler scheduler;
    CHECK(rudy_llama_layer_scheduler_init(
        &scheduler, &cache, 1, 32, 3000));

    size_t prefetched_layers = 0;
    uint64_t cached_bytes = 0;
    CHECK(rudy_llama_layer_scheduler_advance(
        &scheduler, 0, &prefetched_layers, &cached_bytes));
    CHECK(prefetched_layers == 2);
    CHECK(cached_bytes == 64);
    CHECK(cache.allocated_ram_bytes == 64);

    RudyTensorRecord snap;
    CHECK(rudy_residency_snapshot(&cache.residency, 10, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.pin_count == 1);
    CHECK(rudy_residency_snapshot(&cache.residency, 11, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.pin_count == 1);
    CHECK(rudy_residency_snapshot(&cache.residency, 20, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.pin_count == 0);

    /* Active layer cannot be evicted while pinned. */
    size_t evicted = 0;
    uint64_t evicted_bytes = 0;
    CHECK(rudy_llama_layer_cache_evict(
        &cache, 0, &evicted, &evicted_bytes));
    CHECK(evicted == 0 && evicted_bytes == 0);

    /* Advancing releases layer 0, evicts it, pins already-prefetched layer 1,
     * then uses the freed RAM to prefetch layer 2. */
    CHECK(rudy_llama_layer_scheduler_advance(
        &scheduler, 1, &prefetched_layers, &cached_bytes));
    CHECK(cache.allocated_ram_bytes == 64);

    CHECK(rudy_residency_snapshot(&cache.residency, 10, &snap));
    CHECK(snap.tier == RUDY_TIER_DISK && snap.pin_count == 0);
    CHECK(rudy_residency_snapshot(&cache.residency, 20, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.pin_count == 1);
    CHECK(rudy_residency_snapshot(&cache.residency, 30, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.pin_count == 0);

    CHECK(rudy_llama_layer_scheduler_advance(
        &scheduler, 2, &prefetched_layers, &cached_bytes));
    CHECK(cache.allocated_ram_bytes == 32);
    CHECK(rudy_residency_snapshot(&cache.residency, 20, &snap));
    CHECK(snap.tier == RUDY_TIER_DISK && snap.pin_count == 0);
    CHECK(rudy_residency_snapshot(&cache.residency, 30, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.pin_count == 1);

    CHECK(rudy_llama_layer_scheduler_release_active(&scheduler));
    CHECK(rudy_llama_layer_cache_evict(
        &cache, 2, &evicted, &evicted_bytes));
    CHECK(evicted == 2 && evicted_bytes == 32);
    CHECK(cache.allocated_ram_bytes == 0);
    CHECK(scheduler.step_count == 3);

    rudy_llama_layer_cache_destroy(&cache);
    remove(path);

    puts("sequential layer lookahead/pinning/eviction policy: PASS");
    return 0;
}

#include "rudy_llama_layer_cache.h"

#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main(void) {
    const char *path = "rudy_layer_cache_fixture.bin";
    unsigned char file_bytes[256];
    for (size_t i = 0; i < sizeof(file_bytes); ++i) {
        file_bytes[i] = (unsigned char)(i & 0xFF);
    }

    FILE *file = fopen(path, "wb");
    CHECK(file != NULL);
    CHECK(fwrite(file_bytes, 1, sizeof(file_bytes), file) == sizeof(file_bytes));
    fclose(file);

    RudyLlamaTensorInfo tensors[3];
    memset(tensors, 0, sizeof(tensors));

    tensors[0].tensor_id = 1001;
    tensors[0].file_offset = 32;
    tensors[0].bytes = 32;
    tensors[0].layer = 0;
    tensors[0].device_tier = RUDY_TIER_DISK;
    strcpy(tensors[0].name, "blk.0.attn_q.weight");

    tensors[1].tensor_id = 1002;
    tensors[1].file_offset = 64;
    tensors[1].bytes = 32;
    tensors[1].layer = 0;
    tensors[1].device_tier = RUDY_TIER_DISK;
    strcpy(tensors[1].name, "blk.0.attn_k.weight");

    tensors[2].tensor_id = 2001;
    tensors[2].file_offset = 96;
    tensors[2].bytes = 32;
    tensors[2].layer = 1;
    tensors[2].device_tier = RUDY_TIER_DISK;
    strcpy(tensors[2].name, "blk.1.attn_q.weight");

    RudyLlamaSchedulerBridge bridge;
    memset(&bridge, 0, sizeof(bridge));
    bridge.status = RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY;
    bridge.tensor_count = 3;
    bridge.tensors = tensors;

    RudyLlamaLayerCache cache;
    CHECK(rudy_llama_layer_cache_init(&cache, &bridge, path, 64, 2));

    size_t cached_count = 0;
    uint64_t cached_bytes = 0;
    CHECK(rudy_llama_layer_cache_prefetch(
        &cache, 0, 64, 3000, &cached_count, &cached_bytes));
    CHECK(cached_count == 2);
    CHECK(cached_bytes == 64);
    CHECK(cache.allocated_ram_bytes == 64);

    const RudyLlamaCachedTensor *a =
        rudy_llama_layer_cache_find(&cache, 1001);
    const RudyLlamaCachedTensor *b =
        rudy_llama_layer_cache_find(&cache, 1002);
    CHECK(a && b && a->buffer && b->buffer);
    CHECK(memcmp(a->buffer, file_bytes + 32, 32) == 0);
    CHECK(memcmp(b->buffer, file_bytes + 64, 32) == 0);

    RudyTensorRecord snap;
    CHECK(rudy_residency_snapshot(&cache.residency, 1001, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2);
    CHECK(rudy_residency_snapshot(&cache.residency, 1002, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2);

    /* RAM is full, so another layer cannot allocate until eviction. */
    cached_count = 99;
    cached_bytes = 99;
    CHECK(rudy_llama_layer_cache_prefetch(
        &cache, 1, 32, 3000, &cached_count, &cached_bytes));
    CHECK(cached_count == 0);
    CHECK(cached_bytes == 0);
    CHECK(cache.allocated_ram_bytes == 64);

    size_t evicted_count = 0;
    uint64_t evicted_bytes = 0;
    CHECK(rudy_llama_layer_cache_evict(
        &cache, 0, &evicted_count, &evicted_bytes));
    CHECK(evicted_count == 2);
    CHECK(evicted_bytes == 64);
    CHECK(cache.allocated_ram_bytes == 0);
    CHECK(rudy_llama_layer_cache_find(&cache, 1001)->buffer == NULL);
    CHECK(rudy_llama_layer_cache_find(&cache, 1002)->buffer == NULL);

    CHECK(rudy_residency_snapshot(&cache.residency, 1001, &snap));
    CHECK(snap.tier == RUDY_TIER_DISK && snap.generation == 3);
    CHECK(rudy_residency_snapshot(&cache.residency, 1002, &snap));
    CHECK(snap.tier == RUDY_TIER_DISK && snap.generation == 3);

    CHECK(rudy_llama_layer_cache_prefetch(
        &cache, 1, 32, 3000, &cached_count, &cached_bytes));
    CHECK(cached_count == 1);
    CHECK(cached_bytes == 32);
    CHECK(cache.allocated_ram_bytes == 32);

    const RudyLlamaCachedTensor *c =
        rudy_llama_layer_cache_find(&cache, 2001);
    CHECK(c && c->buffer);
    CHECK(memcmp(c->buffer, file_bytes + 96, 32) == 0);
    CHECK(rudy_residency_snapshot(&cache.residency, 2001, &snap));
    CHECK(snap.tier == RUDY_TIER_RAM && snap.generation == 2);

    CHECK(rudy_llama_layer_cache_evict(
        &cache, 1, &evicted_count, &evicted_bytes));
    CHECK(evicted_count == 1);
    CHECK(evicted_bytes == 32);
    CHECK(cache.allocated_ram_bytes == 0);

    rudy_llama_layer_cache_destroy(&cache);
    remove(path);

    puts("bounded GGUF layer mmap->RAM cache + eviction: PASS");
    return 0;
}

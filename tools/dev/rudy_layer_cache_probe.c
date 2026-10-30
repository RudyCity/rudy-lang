#include "rudy_llama_layer_cache.h"
#include "rudy_llama_scheduler_bridge.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static double now_ms(void) {
    LARGE_INTEGER frequency, counter;
    if (!QueryPerformanceFrequency(&frequency) ||
        !QueryPerformanceCounter(&counter) || frequency.QuadPart == 0) {
        return (double)GetTickCount64();
    }
    return (double)counter.QuadPart * 1000.0 /
           (double)frequency.QuadPart;
}
#else
static double now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000.0 +
           (double)ts.tv_nsec / 1000000.0;
}
#endif

static double elapsed_ms(double start, double end) {
    return end >= start ? end - start : 0.0;
}
static int first_transformer_layer(const RudyLlamaSchedulerBridge *bridge) {
    if (!bridge) return -1;
    int first = -1;
    for (size_t i = 0; i < bridge->tensor_count; ++i) {
        const RudyLlamaTensorInfo *tensor =
            rudy_llama_scheduler_tensor(bridge, i);
        if (!tensor || tensor->layer < 0) continue;
        if (first < 0 || tensor->layer < first) first = tensor->layer;
    }
    return first;
}

static uint64_t layer_bytes(const RudyLlamaSchedulerBridge *bridge,
                            int32_t layer,
                            size_t *out_tensors) {
    uint64_t total = 0;
    size_t count = 0;
    if (!bridge) return 0;

    for (size_t i = 0; i < bridge->tensor_count; ++i) {
        const RudyLlamaTensorInfo *tensor =
            rudy_llama_scheduler_tensor(bridge, i);
        if (!tensor || tensor->layer != layer) continue;
        if (total > UINT64_MAX - tensor->bytes) return 0;
        total += tensor->bytes;
        count++;
    }

    if (out_tensors) *out_tensors = count;
    return total;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: rudy_layer_cache_probe <model.gguf> [ram_mib] [workers]\n");
        return 2;
    }

    const char *path = argv[1];
    unsigned long long ram_mib =
        argc >= 3 ? strtoull(argv[2], NULL, 10) : 64ULL;
    int workers = argc >= 4 ? atoi(argv[3]) : 2;

    if (ram_mib == 0 || ram_mib > 65536ULL ||
        workers <= 0 || workers > 64) {
        fprintf(stderr, "invalid ram_mib/workers\n");
        return 2;
    }

    uint64_t ram_bytes = (uint64_t)ram_mib * UINT64_C(1024) * UINT64_C(1024);

    double inventory_start = now_ms();
    RudyLlamaSchedulerBridge *bridge =
        rudy_llama_scheduler_bridge_create_gguf(path, 1);
    double inventory_end = now_ms();

    if (!bridge ||
        bridge->status != RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY ||
        bridge->tensor_count == 0) {
        fprintf(stderr, "inventory failed: status=%s count=%llu\n",
                bridge ? rudy_llama_scheduler_status_name(bridge->status) : "null",
                (unsigned long long)(bridge ? bridge->tensor_count : 0));
        rudy_llama_scheduler_bridge_destroy(bridge);
        return 1;
    }

    int layer = first_transformer_layer(bridge);
    size_t layer_tensor_count = 0;
    uint64_t source_layer_bytes =
        layer_bytes(bridge, layer, &layer_tensor_count);
    if (layer < 0 || layer_tensor_count == 0 || source_layer_bytes == 0) {
        fprintf(stderr, "no transformer layer inventory found\n");
        rudy_llama_scheduler_bridge_destroy(bridge);
        return 1;
    }

    printf("model=%s\n", path);
    printf("inventory_status=%s\n",
           rudy_llama_scheduler_status_name(bridge->status));
    printf("inventory_tensors=%llu\n",
           (unsigned long long)bridge->tensor_count);
    printf("inventory_ms=%.3f\n",
           elapsed_ms(inventory_start, inventory_end));
    printf("probe_layer=%d\n", layer);
    printf("probe_layer_tensors=%llu\n",
           (unsigned long long)layer_tensor_count);
    printf("probe_layer_storage_bytes=%llu\n",
           (unsigned long long)source_layer_bytes);
    printf("ram_budget_bytes=%llu\n",
           (unsigned long long)ram_bytes);

    RudyLlamaLayerCache cache;
    double init_start = now_ms();
    if (!rudy_llama_layer_cache_init(
            &cache, bridge, path, ram_bytes, workers)) {
        fprintf(stderr, "layer cache init failed\n");
        rudy_llama_scheduler_bridge_destroy(bridge);
        return 1;
    }
    double init_end = now_ms();

    size_t cached_tensors = 0;
    uint64_t cached_bytes = 0;
    double prefetch_start = now_ms();
    if (!rudy_llama_layer_cache_prefetch(
            &cache,
            layer,
            ram_bytes,
            30000,
            &cached_tensors,
            &cached_bytes)) {
        fprintf(stderr, "layer prefetch failed\n");
        rudy_llama_layer_cache_destroy(&cache);
        rudy_llama_scheduler_bridge_destroy(bridge);
        return 1;
    }
    double prefetch_end = now_ms();

    if (cached_tensors == 0 || cached_bytes == 0 ||
        cached_bytes > ram_bytes ||
        cache.allocated_ram_bytes != cached_bytes) {
        fprintf(stderr,
                "invalid cache result: tensors=%llu bytes=%llu allocated=%llu\n",
                (unsigned long long)cached_tensors,
                (unsigned long long)cached_bytes,
                (unsigned long long)cache.allocated_ram_bytes);
        rudy_llama_layer_cache_destroy(&cache);
        rudy_llama_scheduler_bridge_destroy(bridge);
        return 1;
    }

    size_t verified_buffers = 0;
    for (size_t i = 0; i < cache.entry_count; ++i) {
        const RudyLlamaCachedTensor *entry = &cache.entries[i];
        if (entry->layer != layer || !entry->buffer) continue;

        if (entry->source.offset >= cache.mapping.size ||
            entry->bytes > cache.mapping.size - entry->source.offset ||
            memcmp(entry->buffer,
                   (const unsigned char *)cache.mapping.address +
                       (size_t)entry->source.offset,
                   (size_t)entry->bytes) != 0) {
            fprintf(stderr, "buffer mismatch for tensor_id=%llu\n",
                    (unsigned long long)entry->tensor_id);
            rudy_llama_layer_cache_destroy(&cache);
            rudy_llama_scheduler_bridge_destroy(bridge);
            return 1;
        }
        verified_buffers++;
    }

    size_t evicted_tensors = 0;
    uint64_t evicted_bytes = 0;
    double evict_start = now_ms();
    if (!rudy_llama_layer_cache_evict(
            &cache,
            layer,
            &evicted_tensors,
            &evicted_bytes)) {
        fprintf(stderr, "layer eviction failed\n");
        rudy_llama_layer_cache_destroy(&cache);
        rudy_llama_scheduler_bridge_destroy(bridge);
        return 1;
    }
    double evict_end = now_ms();

    if (verified_buffers != cached_tensors ||
        evicted_tensors != cached_tensors ||
        evicted_bytes != cached_bytes ||
        cache.allocated_ram_bytes != 0) {
        fprintf(stderr,
                "verification/eviction mismatch: verified=%llu cached=%llu "
                "evicted=%llu bytes=%llu/%llu allocated=%llu\n",
                (unsigned long long)verified_buffers,
                (unsigned long long)cached_tensors,
                (unsigned long long)evicted_tensors,
                (unsigned long long)evicted_bytes,
                (unsigned long long)cached_bytes,
                (unsigned long long)cache.allocated_ram_bytes);
        rudy_llama_layer_cache_destroy(&cache);
        rudy_llama_scheduler_bridge_destroy(bridge);
        return 1;
    }

    printf("cache_init_ms=%.3f\n", elapsed_ms(init_start, init_end));
    printf("cached_tensors=%llu\n",
           (unsigned long long)cached_tensors);
    printf("cached_bytes=%llu\n",
           (unsigned long long)cached_bytes);
    printf("verified_buffers=%llu\n",
           (unsigned long long)verified_buffers);
    double prefetch_ms = elapsed_ms(prefetch_start, prefetch_end);
    double prefetch_mib_s = prefetch_ms > 0.0 ?
        ((double)cached_bytes / (1024.0 * 1024.0)) /
        (prefetch_ms / 1000.0) : 0.0;
    printf("prefetch_ms=%.3f\n", prefetch_ms);
    printf("prefetch_mib_s=%.3f\n", prefetch_mib_s);
    printf("evicted_tensors=%llu\n",
           (unsigned long long)evicted_tensors);
    printf("evicted_bytes=%llu\n",
           (unsigned long long)evicted_bytes);
    printf("evict_ms=%.3f\n", elapsed_ms(evict_start, evict_end));
    printf("result=PASS\n");

    rudy_llama_layer_cache_destroy(&cache);
    rudy_llama_scheduler_bridge_destroy(bridge);
    return 0;
}

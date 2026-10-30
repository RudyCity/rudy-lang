#include "rudy_llama_layer_cache.h"
#include "rudy_sha256.h"

#include <stdlib.h>
#include <string.h>

static RudyLlamaCachedTensor *find_mutable(RudyLlamaLayerCache *cache,
                                           uint64_t tensor_id) {
    if (!cache || tensor_id == 0) return NULL;
    for (size_t i = 0; i < cache->entry_count; ++i) {
        if (cache->entries[i].tensor_id == tensor_id) return &cache->entries[i];
    }
    return NULL;
}

const RudyLlamaCachedTensor *rudy_llama_layer_cache_find(
    const RudyLlamaLayerCache *cache,
    uint64_t tensor_id) {
    if (!cache || tensor_id == 0) return NULL;
    for (size_t i = 0; i < cache->entry_count; ++i) {
        if (cache->entries[i].tensor_id == tensor_id) return &cache->entries[i];
    }
    return NULL;
}

static void release_entry_buffer(RudyLlamaLayerCache *cache,
                                 RudyLlamaCachedTensor *entry) {
    if (!cache || !entry || !entry->buffer) return;
    memset(entry->buffer, 0, (size_t)entry->bytes);
    free(entry->buffer);
    entry->buffer = NULL;
    entry->destination.data = NULL;
    entry->destination.capacity = 0;
    if (entry->bytes <= cache->allocated_ram_bytes) {
        cache->allocated_ram_bytes -= entry->bytes;
    } else {
        cache->allocated_ram_bytes = 0;
    }
}

void rudy_llama_layer_cache_destroy(RudyLlamaLayerCache *cache) {
    if (!cache) return;

    if (cache->workers.runtime) {
        (void)rudy_transfer_worker_pool_wait_idle(&cache->workers, 5000);
        rudy_transfer_worker_pool_destroy(&cache->workers);
    }

    for (size_t i = 0; i < cache->entry_count; ++i) {
        release_entry_buffer(cache, &cache->entries[i]);
    }

    if (cache->queue.lock_initialized) {
        rudy_transfer_queue_destroy(&cache->queue);
    }
    if (cache->residency.lock_initialized) {
        rudy_residency_destroy(&cache->residency);
    }
    if (cache->mapping.open) {
        rudy_mapped_file_close(&cache->mapping);
    }

    free(cache->jobs);
    free(cache->entries);
    free(cache->records);
    memset(cache, 0, sizeof(*cache));
}

int rudy_llama_layer_cache_init(RudyLlamaLayerCache *cache,
                                const RudyLlamaSchedulerBridge *bridge,
                                const char *gguf_path,
                                uint64_t max_ram_bytes,
                                int worker_count) {
    if (!cache || !bridge || !gguf_path || max_ram_bytes == 0 ||
        worker_count <= 0 ||
        bridge->status != RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY ||
        bridge->tensor_count == 0) {
        return 0;
    }

    memset(cache, 0, sizeof(*cache));
    cache->bridge = bridge;
    cache->entry_count = bridge->tensor_count;
    cache->max_ram_bytes = max_ram_bytes;

    if (!rudy_mapped_file_open(&cache->mapping, gguf_path)) {
        rudy_llama_layer_cache_destroy(cache);
        return 0;
    }

    cache->records = (RudyTensorRecord *)calloc(
        cache->entry_count, sizeof(*cache->records));
    cache->entries = (RudyLlamaCachedTensor *)calloc(
        cache->entry_count, sizeof(*cache->entries));
    cache->jobs = (RudyTransferJob *)calloc(
        cache->entry_count, sizeof(*cache->jobs));
    if (!cache->records || !cache->entries || !cache->jobs) {
        rudy_llama_layer_cache_destroy(cache);
        return 0;
    }

    uint64_t disk_bytes = 0;
    for (size_t i = 0; i < bridge->tensor_count; ++i) {
        const RudyLlamaTensorInfo *tensor =
            rudy_llama_scheduler_tensor(bridge, i);
        if (!tensor || tensor->file_offset == 0 || tensor->bytes == 0 ||
            tensor->bytes > (uint64_t)SIZE_MAX ||
            tensor->file_offset >= cache->mapping.size ||
            tensor->bytes > cache->mapping.size - tensor->file_offset ||
            disk_bytes > UINT64_MAX - tensor->bytes) {
            rudy_llama_layer_cache_destroy(cache);
            return 0;
        }
        disk_bytes += tensor->bytes;
    }

    if (!rudy_residency_init(&cache->residency,
                             cache->records,
                             cache->entry_count,
                             0,
                             max_ram_bytes,
                             disk_bytes)) {
        rudy_llama_layer_cache_destroy(cache);
        return 0;
    }

    for (size_t i = 0; i < bridge->tensor_count; ++i) {
        const RudyLlamaTensorInfo *tensor =
            rudy_llama_scheduler_tensor(bridge, i);
        RudyLlamaCachedTensor *entry = &cache->entries[i];

        entry->tensor_id = tensor->tensor_id;
        entry->layer = tensor->layer;
        entry->bytes = tensor->bytes;
        entry->source.mapping = &cache->mapping;
        entry->source.offset = tensor->file_offset;
        entry->source.chunk_bytes = 1024 * 1024;

        if (!rudy_residency_register(&cache->residency,
                                     tensor->tensor_id,
                                     0,
                                     tensor->bytes,
                                     RUDY_TIER_DISK)) {
            rudy_llama_layer_cache_destroy(cache);
            return 0;
        }
    }

    if (!rudy_transfer_queue_init(&cache->queue,
                                  &cache->residency,
                                  cache->jobs,
                                  cache->entry_count,
                                  max_ram_bytes) ||
        !rudy_transfer_worker_pool_init(&cache->workers,
                                        &cache->queue,
                                        worker_count)) {
        rudy_llama_layer_cache_destroy(cache);
        return 0;
    }

    return 1;
}

int rudy_llama_layer_cache_prefetch(RudyLlamaLayerCache *cache,
                                    int32_t layer,
                                    uint64_t layer_budget_bytes,
                                    uint32_t timeout_ms,
                                    size_t *out_cached_tensors,
                                    uint64_t *out_cached_bytes) {
    if (out_cached_tensors) *out_cached_tensors = 0;
    if (out_cached_bytes) *out_cached_bytes = 0;
    if (!cache || !cache->bridge || !cache->mapping.open ||
        layer_budget_bytes == 0) {
        return 0;
    }

    uint64_t available = cache->max_ram_bytes - cache->allocated_ram_bytes;
    uint64_t budget = layer_budget_bytes < available ?
                      layer_budget_bytes : available;
    if (budget == 0) return 1;

    RudyLlamaPrefetchRange *ranges =
        (RudyLlamaPrefetchRange *)calloc(
            cache->entry_count, sizeof(*ranges));
    if (!ranges) return 0;

    size_t range_count = 0;
    uint64_t planned_bytes = 0;
    int planned = rudy_llama_build_prefetch_plan(
        cache->bridge,
        layer,
        budget,
        ranges,
        cache->entry_count,
        &range_count,
        &planned_bytes);
    (void)planned_bytes;
    if (!planned) {
        free(ranges);
        return 0;
    }

    size_t scheduled_count = 0;
    uint64_t scheduled_bytes = 0;

    for (size_t i = 0; i < range_count; ++i) {
        RudyLlamaCachedTensor *entry =
            find_mutable(cache, ranges[i].tensor_id);
        if (!entry || entry->buffer) continue;

        RudyTensorRecord snapshot;
        if (!rudy_residency_snapshot(
                &cache->residency,
                entry->tensor_id,
                &snapshot) ||
            snapshot.tier != RUDY_TIER_DISK) {
            continue;
        }

        entry->buffer = (uint8_t *)malloc((size_t)entry->bytes);
        if (!entry->buffer) continue;
        cache->allocated_ram_bytes += entry->bytes;

        entry->destination.data = entry->buffer;
        entry->destination.capacity = entry->bytes;

        uint8_t digest[32] = {0};
        const uint8_t *source =
            (const uint8_t *)cache->mapping.address +
            (size_t)entry->source.offset;
        compute_sha256_raw(source, (size_t)entry->bytes, digest);
        if (!rudy_residency_set_sha256(
                &cache->residency,
                entry->tensor_id,
                digest) ||
            !rudy_transfer_worker_pool_enqueue(
                &cache->workers,
                entry->tensor_id,
                RUDY_TIER_RAM,
                ranges[i].priority,
                &entry->source,
                &entry->destination,
                rudy_transfer_copy_mmap_to_memory,
                rudy_transfer_verify_memory_sha256,
                NULL,
                NULL)) {
            release_entry_buffer(cache, entry);
            continue;
        }

        scheduled_count++;
        scheduled_bytes += entry->bytes;
    }

    free(ranges);

    if (scheduled_count &&
        !rudy_transfer_worker_pool_wait_idle(
            &cache->workers, timeout_ms)) {
        return 0;
    }

    size_t cached_count = 0;
    uint64_t cached_bytes = 0;
    for (size_t i = 0; i < cache->entry_count; ++i) {
        RudyLlamaCachedTensor *entry = &cache->entries[i];
        if (entry->layer != layer || !entry->buffer) continue;

        RudyTensorRecord snapshot;
        if (rudy_residency_snapshot(
                &cache->residency,
                entry->tensor_id,
                &snapshot) &&
            snapshot.tier == RUDY_TIER_RAM) {
            cached_count++;
            cached_bytes += entry->bytes;
        } else {
            release_entry_buffer(cache, entry);
        }
    }

    (void)scheduled_bytes;
    if (out_cached_tensors) *out_cached_tensors = cached_count;
    if (out_cached_bytes) *out_cached_bytes = cached_bytes;
    return 1;
}

int rudy_llama_layer_cache_evict(RudyLlamaLayerCache *cache,
                                 int32_t layer,
                                 size_t *out_evicted_tensors,
                                 uint64_t *out_evicted_bytes) {
    if (out_evicted_tensors) *out_evicted_tensors = 0;
    if (out_evicted_bytes) *out_evicted_bytes = 0;
    if (!cache) return 0;

    size_t count = 0;
    uint64_t bytes = 0;

    for (size_t i = 0; i < cache->entry_count; ++i) {
        RudyLlamaCachedTensor *entry = &cache->entries[i];
        if (entry->layer != layer || !entry->buffer) continue;

        RudyTensorRecord snapshot;
        if (!rudy_residency_snapshot(
                &cache->residency,
                entry->tensor_id,
                &snapshot) ||
            snapshot.tier != RUDY_TIER_RAM ||
            !rudy_residency_move(
                &cache->residency,
                entry->tensor_id,
                RUDY_TIER_DISK,
                snapshot.generation)) {
            continue;
        }

        bytes += entry->bytes;
        count++;
        release_entry_buffer(cache, entry);
    }

    if (out_evicted_tensors) *out_evicted_tensors = count;
    if (out_evicted_bytes) *out_evicted_bytes = bytes;
    return 1;
}

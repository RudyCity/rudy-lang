#ifndef RUDY_LLAMA_LAYER_CACHE_H
#define RUDY_LLAMA_LAYER_CACHE_H

#include "rudy_llama_prefetch_planner.h"
#include "rudy_tensor_worker_pool.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RudyLlamaCachedTensor {
    uint64_t tensor_id;
    int32_t layer;
    uint64_t bytes;
    uint8_t *buffer;
    RudyMmapReadHandle source;
    RudyMemoryWriteHandle destination;
} RudyLlamaCachedTensor;

typedef struct RudyLlamaLayerCache {
    const RudyLlamaSchedulerBridge *bridge;
    RudyMappedFile mapping;
    RudyResidencyManager residency;
    RudyTensorRecord *records;
    RudyLlamaCachedTensor *entries;
    size_t entry_count;
    RudyTransferJob *jobs;
    RudyTransferQueue queue;
    RudyTransferWorkerPool workers;
    uint64_t max_ram_bytes;
    uint64_t allocated_ram_bytes;
} RudyLlamaLayerCache;

int rudy_llama_layer_cache_init(RudyLlamaLayerCache *cache,
                                const RudyLlamaSchedulerBridge *bridge,
                                const char *gguf_path,
                                uint64_t max_ram_bytes,
                                int worker_count);

void rudy_llama_layer_cache_destroy(RudyLlamaLayerCache *cache);

int rudy_llama_layer_cache_prefetch(RudyLlamaLayerCache *cache,
                                    int32_t layer,
                                    uint64_t layer_budget_bytes,
                                    uint32_t timeout_ms,
                                    size_t *out_cached_tensors,
                                    uint64_t *out_cached_bytes);

int rudy_llama_layer_cache_evict(RudyLlamaLayerCache *cache,
                                 int32_t layer,
                                 size_t *out_evicted_tensors,
                                 uint64_t *out_evicted_bytes);

const RudyLlamaCachedTensor *rudy_llama_layer_cache_find(
    const RudyLlamaLayerCache *cache,
    uint64_t tensor_id);

#ifdef __cplusplus
}
#endif
#endif

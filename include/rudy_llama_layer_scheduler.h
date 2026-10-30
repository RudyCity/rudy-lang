#ifndef RUDY_LLAMA_LAYER_SCHEDULER_H
#define RUDY_LLAMA_LAYER_SCHEDULER_H

#include "rudy_llama_layer_cache.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RudyLlamaLayerScheduler {
    RudyLlamaLayerCache *cache;
    int32_t active_layer;
    int32_t max_layer;
    int lookahead_layers;
    uint64_t per_layer_budget_bytes;
    uint32_t timeout_ms;
    uint64_t step_count;
} RudyLlamaLayerScheduler;

int rudy_llama_layer_scheduler_init(RudyLlamaLayerScheduler *scheduler,
                                    RudyLlamaLayerCache *cache,
                                    int lookahead_layers,
                                    uint64_t per_layer_budget_bytes,
                                    uint32_t timeout_ms);

/* Advance the sequential transformer working set.
 * - unpins the prior active layer
 * - evicts cached layers outside [current, current + lookahead]
 * - prefetches the current layer and bounded future layers
 * - pins RAM-resident tensors in the current layer
 *
 * This policy manages Rudy's independent file-backed cache only. It does not
 * imply that llama.cpp decoder tensors are pinned or replaced. */
int rudy_llama_layer_scheduler_advance(
    RudyLlamaLayerScheduler *scheduler,
    int32_t current_layer,
    size_t *out_prefetched_layers,
    uint64_t *out_cached_bytes);

int rudy_llama_layer_scheduler_release_active(
    RudyLlamaLayerScheduler *scheduler);

#ifdef __cplusplus
}
#endif
#endif

#include "rudy_llama_layer_scheduler.h"

#include <limits.h>
#include <string.h>

static int set_layer_pin(RudyLlamaLayerCache *cache,
                         int32_t layer,
                         int pin) {
    if (!cache || layer < 0) return 0;

    int ok = 1;
    for (size_t i = 0; i < cache->entry_count; ++i) {
        RudyLlamaCachedTensor *entry = &cache->entries[i];
        if (entry->layer != layer || !entry->buffer) continue;

        RudyTensorRecord snapshot;
        if (!rudy_residency_snapshot(
                &cache->residency,
                entry->tensor_id,
                &snapshot) ||
            snapshot.tier != RUDY_TIER_RAM) {
            continue;
        }

        if (pin) {
            if (snapshot.pin_count == 0 &&
                !rudy_residency_pin(
                    &cache->residency, entry->tensor_id)) {
                ok = 0;
            }
        } else {
            while (snapshot.pin_count > 0) {
                if (!rudy_residency_unpin(
                        &cache->residency, entry->tensor_id)) {
                    ok = 0;
                    break;
                }
                snapshot.pin_count--;
            }
        }
    }
    return ok;
}

static int evict_outside_window(RudyLlamaLayerScheduler *scheduler,
                                int32_t current_layer) {
    int64_t end64 = (int64_t)current_layer +
                    (int64_t)scheduler->lookahead_layers;
    int32_t keep_end = end64 > INT32_MAX ?
                       INT32_MAX : (int32_t)end64;

    for (int32_t layer = 0;
         layer <= scheduler->max_layer;
         ++layer) {
        if (layer >= current_layer && layer <= keep_end) continue;
        if (!rudy_llama_layer_cache_evict(
                scheduler->cache, layer, NULL, NULL)) {
            return 0;
        }
    }
    return 1;
}

int rudy_llama_layer_scheduler_init(RudyLlamaLayerScheduler *scheduler,
                                    RudyLlamaLayerCache *cache,
                                    int lookahead_layers,
                                    uint64_t per_layer_budget_bytes,
                                    uint32_t timeout_ms) {
    if (!scheduler || !cache || !cache->bridge ||
        lookahead_layers < 0 ||
        per_layer_budget_bytes == 0 ||
        timeout_ms == 0) {
        return 0;
    }

    memset(scheduler, 0, sizeof(*scheduler));
    scheduler->cache = cache;
    scheduler->active_layer = -1;
    scheduler->max_layer = -1;
    scheduler->lookahead_layers = lookahead_layers;
    scheduler->per_layer_budget_bytes = per_layer_budget_bytes;
    scheduler->timeout_ms = timeout_ms;

    for (size_t i = 0; i < cache->bridge->tensor_count; ++i) {
        const RudyLlamaTensorInfo *tensor =
            rudy_llama_scheduler_tensor(cache->bridge, i);
        if (tensor && tensor->layer > scheduler->max_layer) {
            scheduler->max_layer = tensor->layer;
        }
    }

    return scheduler->max_layer >= 0;
}

int rudy_llama_layer_scheduler_release_active(
    RudyLlamaLayerScheduler *scheduler) {
    if (!scheduler || !scheduler->cache) return 0;
    if (scheduler->active_layer < 0) return 1;

    int ok = set_layer_pin(
        scheduler->cache, scheduler->active_layer, 0);
    scheduler->active_layer = -1;
    return ok;
}

int rudy_llama_layer_scheduler_advance(
    RudyLlamaLayerScheduler *scheduler,
    int32_t current_layer,
    size_t *out_prefetched_layers,
    uint64_t *out_cached_bytes) {
    if (out_prefetched_layers) *out_prefetched_layers = 0;
    if (out_cached_bytes) *out_cached_bytes = 0;

    if (!scheduler || !scheduler->cache ||
        current_layer < 0 ||
        current_layer > scheduler->max_layer) {
        return 0;
    }

    int changed_layer = scheduler->active_layer != current_layer;
    if (changed_layer && scheduler->active_layer >= 0) {
        if (!set_layer_pin(
                scheduler->cache,
                scheduler->active_layer,
                0)) {
            return 0;
        }
        scheduler->active_layer = -1;
    }

    if (!evict_outside_window(scheduler, current_layer)) {
        return 0;
    }

    size_t prefetched_layers = 0;
    uint64_t cached_bytes = 0;

    int64_t end64 = (int64_t)current_layer +
                    (int64_t)scheduler->lookahead_layers;
    int32_t keep_end = end64 > scheduler->max_layer ?
                       scheduler->max_layer : (int32_t)end64;

    for (int32_t layer = current_layer;
         layer <= keep_end;
         ++layer) {
        size_t count = 0;
        uint64_t bytes = 0;
        if (!rudy_llama_layer_cache_prefetch(
                scheduler->cache,
                layer,
                scheduler->per_layer_budget_bytes,
                scheduler->timeout_ms,
                &count,
                &bytes)) {
            return 0;
        }

        if (count > 0) prefetched_layers++;
        cached_bytes += bytes;
    }

    if (changed_layer) {
        if (!set_layer_pin(scheduler->cache, current_layer, 1)) {
            return 0;
        }
        scheduler->active_layer = current_layer;
    }

    scheduler->step_count++;
    if (out_prefetched_layers) {
        *out_prefetched_layers = prefetched_layers;
    }
    if (out_cached_bytes) *out_cached_bytes = cached_bytes;
    return 1;
}

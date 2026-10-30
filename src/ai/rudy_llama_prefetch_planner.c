#include "rudy_llama_prefetch_planner.h"

#include <string.h>

static void sort_ranges_by_offset(RudyLlamaPrefetchRange *ranges,
                                  size_t count) {
    for (size_t i = 1; i < count; ++i) {
        RudyLlamaPrefetchRange key = ranges[i];
        size_t j = i;
        while (j > 0 && ranges[j - 1].file_offset > key.file_offset) {
            ranges[j] = ranges[j - 1];
            --j;
        }
        ranges[j] = key;
    }
}

int rudy_llama_build_prefetch_plan(
    const RudyLlamaSchedulerBridge *bridge,
    int32_t layer,
    uint64_t max_bytes,
    RudyLlamaPrefetchRange *ranges,
    size_t range_capacity,
    size_t *out_count,
    uint64_t *out_total_bytes) {
    if (out_count) *out_count = 0;
    if (out_total_bytes) *out_total_bytes = 0;

    if (!bridge || !ranges || range_capacity == 0 ||
        max_bytes == 0 ||
        (bridge->status != RUDY_LLAMA_SCHEDULER_READY &&
         bridge->status != RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY)) {
        return 0;
    }

    size_t candidates = 0;
    for (size_t i = 0; i < bridge->tensor_count; ++i) {
        const RudyLlamaTensorInfo *tensor =
            rudy_llama_scheduler_tensor(bridge, i);
        if (!tensor || tensor->layer != layer ||
            tensor->file_offset == 0 || tensor->bytes == 0) {
            continue;
        }

        if (candidates >= range_capacity) return 0;
        RudyLlamaPrefetchRange *range = &ranges[candidates++];
        range->tensor_id = tensor->tensor_id;
        range->file_offset = tensor->file_offset;
        range->bytes = tensor->bytes;
        range->layer = tensor->layer;
        range->priority = 100;
    }

    sort_ranges_by_offset(ranges, candidates);

    size_t admitted = 0;
    uint64_t total = 0;
    for (size_t i = 0; i < candidates; ++i) {
        RudyLlamaPrefetchRange candidate = ranges[i];
        if (candidate.bytes > max_bytes - total) continue;
        ranges[admitted++] = candidate;
        total += candidate.bytes;
    }

    if (out_count) *out_count = admitted;
    if (out_total_bytes) *out_total_bytes = total;
    return 1;
}

int rudy_llama_prefetch_plan_mmap(
    RudyMappedFile *mapping,
    const RudyLlamaPrefetchRange *ranges,
    size_t range_count,
    uint64_t *out_hinted_bytes) {
    if (out_hinted_bytes) *out_hinted_bytes = 0;
    if (!mapping || !mapping->open || !ranges || range_count == 0) return 0;

    uint64_t hinted = 0;
    for (size_t i = 0; i < range_count; ++i) {
        const RudyLlamaPrefetchRange *range = &ranges[i];
        if (range->bytes == 0 ||
            range->file_offset >= mapping->size ||
            range->bytes > mapping->size - range->file_offset) {
            return 0;
        }

        if (rudy_mapped_file_prefetch(
                mapping, range->file_offset, range->bytes)) {
            hinted += range->bytes;
        }
    }

    if (out_hinted_bytes) *out_hinted_bytes = hinted;
    return 1;
}

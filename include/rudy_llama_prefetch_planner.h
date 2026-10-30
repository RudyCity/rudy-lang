#ifndef RUDY_LLAMA_PREFETCH_PLANNER_H
#define RUDY_LLAMA_PREFETCH_PLANNER_H

#include "rudy_llama_scheduler_bridge.h"
#include "rudy_tensor_mmap_adapter.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RudyLlamaPrefetchRange {
    uint64_t tensor_id;
    uint64_t file_offset;
    uint64_t bytes;
    int32_t layer;
    int priority;
} RudyLlamaPrefetchRange;

/* Build a whole-tensor prefetch plan for one layer. Ranges are only admitted
 * when they fit entirely inside max_bytes. This is a disk/page-cache plan;
 * it does not update tensor residency metadata. */
int rudy_llama_build_prefetch_plan(
    const RudyLlamaSchedulerBridge *bridge,
    int32_t layer,
    uint64_t max_bytes,
    RudyLlamaPrefetchRange *ranges,
    size_t range_capacity,
    size_t *out_count,
    uint64_t *out_total_bytes);

/* Issue best-effort OS prefetch hints for a validated plan. The return value
 * reports API validity, not whether every OS hint was honored. */
int rudy_llama_prefetch_plan_mmap(
    RudyMappedFile *mapping,
    const RudyLlamaPrefetchRange *ranges,
    size_t range_count,
    uint64_t *out_hinted_bytes);

#ifdef __cplusplus
}
#endif
#endif

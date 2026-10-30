#ifndef RUDY_TENSOR_RESIDENCY_H
#define RUDY_TENSOR_RESIDENCY_H

#include "rudy_tier_budget.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RudyTensorRecord {
    uint64_t tensor_id;
    uint64_t content_hash;
    uint64_t bytes;
    uint64_t generation;
    uint64_t last_touch;
    uint32_t owner_count;
    uint32_t pin_count;
    uint32_t inflight_count;
    RudyTier tier;
    int present;
} RudyTensorRecord;

typedef struct RudyResidencyManager {
    RudyTierBudget budget;
    RudyTensorRecord *records;
    size_t capacity;
    uint64_t clock;
} RudyResidencyManager;

/* FNV-1a is a cheap integrity tag, not a cryptographic checksum. */
uint64_t rudy_tensor_hash64(const void *data, size_t bytes);

int rudy_residency_init(RudyResidencyManager *manager,
                        RudyTensorRecord *storage,
                        size_t capacity,
                        uint64_t vram_limit,
                        uint64_t ram_limit,
                        uint64_t disk_limit);

RudyTensorRecord *rudy_residency_find(RudyResidencyManager *manager, uint64_t tensor_id);

int rudy_residency_register(RudyResidencyManager *manager,
                            uint64_t tensor_id,
                            uint64_t content_hash,
                            uint64_t bytes,
                            RudyTier tier);

int rudy_residency_unregister(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_verify_content(RudyResidencyManager *manager,
                                  uint64_t tensor_id,
                                  const void *data,
                                  size_t bytes);

int rudy_residency_acquire(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_release(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_pin(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_unpin(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_begin_io(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_end_io(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_touch(RudyResidencyManager *manager, uint64_t tensor_id);

/* Accounting transition only; physical tensor bytes are not copied by M2. */
int rudy_residency_move(RudyResidencyManager *manager,
                        uint64_t tensor_id,
                        RudyTier destination,
                        uint64_t expected_generation);

/* Returns the least-recently-used safe victim in the requested tier.
 * Active, pinned, or in-flight tensors are never returned. */
RudyTensorRecord *rudy_residency_pick_evictable(RudyResidencyManager *manager, RudyTier tier);

#ifdef __cplusplus
}
#endif
#endif

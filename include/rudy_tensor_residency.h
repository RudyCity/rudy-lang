#ifndef RUDY_TENSOR_RESIDENCY_H
#define RUDY_TENSOR_RESIDENCY_H

#include "rudy_tier_budget.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_RESIDENCY_MAX_OWNER_TOKENS 8

typedef struct RudyTensorRecord {
    uint64_t tensor_id;
    uint64_t content_hash;
    uint8_t content_sha256[32];
    uint64_t bytes;
    uint64_t generation;
    uint64_t last_touch;
    uint64_t owner_tokens[RUDY_RESIDENCY_MAX_OWNER_TOKENS];
    uint32_t owner_count;
    uint32_t anonymous_owner_count;
    uint32_t pin_count;
    uint32_t inflight_count;
    RudyTier tier;
    int has_sha256;
    int present;
} RudyTensorRecord;

typedef struct RudyResidencyManager {
    RudyTierBudget budget;
    RudyTensorRecord *records;
    size_t capacity;
    uint64_t clock;
    void *lock;
    int lock_initialized;
} RudyResidencyManager;

/* FNV-1a is a cheap runtime integrity tag, not a cryptographic checksum. */
uint64_t rudy_tensor_hash64(const void *data, size_t bytes);

int rudy_residency_init(RudyResidencyManager *manager,
                        RudyTensorRecord *storage,
                        size_t capacity,
                        uint64_t vram_limit,
                        uint64_t ram_limit,
                        uint64_t disk_limit);
void rudy_residency_destroy(RudyResidencyManager *manager);

/* Pointer lookup is intended for single-threaded diagnostics only.
 * Concurrent readers should use rudy_residency_snapshot(). */
RudyTensorRecord *rudy_residency_find(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_snapshot(RudyResidencyManager *manager,
                            uint64_t tensor_id,
                            RudyTensorRecord *out_record);

int rudy_residency_register(RudyResidencyManager *manager,
                            uint64_t tensor_id,
                            uint64_t content_hash,
                            uint64_t bytes,
                            RudyTier tier);

int rudy_residency_unregister(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_set_sha256(RudyResidencyManager *manager,
                                 uint64_t tensor_id,
                                 const uint8_t digest[32]);
int rudy_residency_verify_content(RudyResidencyManager *manager,
                                  uint64_t tensor_id,
                                  const void *data,
                                  size_t bytes);

/* Legacy anonymous ownership. Prefer token ownership for diagnostics. */
int rudy_residency_acquire(RudyResidencyManager *manager, uint64_t tensor_id);
int rudy_residency_release(RudyResidencyManager *manager, uint64_t tensor_id);

int rudy_residency_acquire_owner(RudyResidencyManager *manager,
                                 uint64_t tensor_id,
                                 uint64_t owner_token);
int rudy_residency_release_owner(RudyResidencyManager *manager,
                                 uint64_t tensor_id,
                                 uint64_t owner_token);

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

/* Atomic transfer lifecycle helpers used by M3.
 * begin increments in-flight state; commit ends I/O and changes accounting
 * in one lock-protected operation; abort only ends I/O. */
int rudy_residency_commit_transfer(RudyResidencyManager *manager,
                                   uint64_t tensor_id,
                                   RudyTier destination,
                                   uint64_t expected_generation);
int rudy_residency_abort_transfer(RudyResidencyManager *manager,
                                  uint64_t tensor_id,
                                  uint64_t expected_generation);

/* Returns an internal pointer for single-threaded scheduling. For concurrent
 * callers, snapshot it immediately before releasing external scheduling lock. */
RudyTensorRecord *rudy_residency_pick_evictable(RudyResidencyManager *manager, RudyTier tier);
int rudy_residency_pick_evictable_snapshot(RudyResidencyManager *manager,
                                           RudyTier tier,
                                           RudyTensorRecord *out_record);

#ifdef __cplusplus
}
#endif
#endif

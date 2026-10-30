#include "rudy_tensor_residency.h"
#include <limits.h>
#include <string.h>

static int valid_tier(RudyTier tier) {
    return tier >= RUDY_TIER_VRAM && tier < RUDY_TIER_COUNT;
}

static uint64_t next_tick(RudyResidencyManager *manager) {
    if (manager->clock == UINT64_MAX) {
        uint64_t min_tick = UINT64_MAX;
        for (size_t i = 0; i < manager->capacity; ++i) {
            if (manager->records[i].present && manager->records[i].last_touch < min_tick) {
                min_tick = manager->records[i].last_touch;
            }
        }
        if (min_tick == UINT64_MAX) min_tick = 0;
        for (size_t i = 0; i < manager->capacity; ++i) {
            if (manager->records[i].present) manager->records[i].last_touch -= min_tick;
        }
        manager->clock -= min_tick;
    }
    return ++manager->clock;
}

uint64_t rudy_tensor_hash64(const void *data, size_t bytes) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t hash = UINT64_C(14695981039346656037);
    if (!data && bytes != 0) return 0;
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= (uint64_t)p[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

int rudy_residency_init(RudyResidencyManager *manager,
                        RudyTensorRecord *storage,
                        size_t capacity,
                        uint64_t vram_limit,
                        uint64_t ram_limit,
                        uint64_t disk_limit) {
    if (!manager || !storage || capacity == 0) return 0;
    memset(manager, 0, sizeof(*manager));
    memset(storage, 0, capacity * sizeof(*storage));
    manager->records = storage;
    manager->capacity = capacity;
    rudy_tier_budget_init(&manager->budget, vram_limit, ram_limit, disk_limit);
    return 1;
}

RudyTensorRecord *rudy_residency_find(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!manager || tensor_id == 0) return NULL;
    for (size_t i = 0; i < manager->capacity; ++i) {
        RudyTensorRecord *r = &manager->records[i];
        if (r->present && r->tensor_id == tensor_id) return r;
    }
    return NULL;
}

int rudy_residency_register(RudyResidencyManager *manager,
                            uint64_t tensor_id,
                            uint64_t content_hash,
                            uint64_t bytes,
                            RudyTier tier) {
    if (!manager || tensor_id == 0 || bytes == 0 || !valid_tier(tier)) return 0;
    if (rudy_residency_find(manager, tensor_id)) return 0;

    RudyTensorRecord *slot = NULL;
    for (size_t i = 0; i < manager->capacity; ++i) {
        if (!manager->records[i].present) {
            slot = &manager->records[i];
            break;
        }
    }
    if (!slot || !rudy_tier_reserve(&manager->budget, tier, bytes)) return 0;

    memset(slot, 0, sizeof(*slot));
    slot->tensor_id = tensor_id;
    slot->content_hash = content_hash;
    slot->bytes = bytes;
    slot->tier = tier;
    slot->generation = 1;
    slot->last_touch = next_tick(manager);
    slot->present = 1;
    return 1;
}

int rudy_residency_unregister(RudyResidencyManager *manager, uint64_t tensor_id) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r || r->owner_count || r->pin_count || r->inflight_count) return 0;
    if (!rudy_tier_release(&manager->budget, r->tier, r->bytes)) return 0;
    memset(r, 0, sizeof(*r));
    return 1;
}

int rudy_residency_verify_content(RudyResidencyManager *manager,
                                  uint64_t tensor_id,
                                  const void *data,
                                  size_t bytes) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r || bytes != r->bytes || (!data && bytes != 0)) return 0;
    return rudy_tensor_hash64(data, bytes) == r->content_hash;
}

int rudy_residency_acquire(RudyResidencyManager *manager, uint64_t tensor_id) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r || r->owner_count == UINT32_MAX) return 0;
    r->owner_count++;
    r->last_touch = next_tick(manager);
    return 1;
}

int rudy_residency_release(RudyResidencyManager *manager, uint64_t tensor_id) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r || r->owner_count == 0) return 0;
    r->owner_count--;
    r->last_touch = next_tick(manager);
    return 1;
}

int rudy_residency_pin(RudyResidencyManager *manager, uint64_t tensor_id) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r || r->pin_count == UINT32_MAX) return 0;
    r->pin_count++;
    r->last_touch = next_tick(manager);
    return 1;
}

int rudy_residency_unpin(RudyResidencyManager *manager, uint64_t tensor_id) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r || r->pin_count == 0) return 0;
    r->pin_count--;
    r->last_touch = next_tick(manager);
    return 1;
}

int rudy_residency_begin_io(RudyResidencyManager *manager, uint64_t tensor_id) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r || r->inflight_count == UINT32_MAX) return 0;
    r->inflight_count++;
    r->last_touch = next_tick(manager);
    return 1;
}

int rudy_residency_end_io(RudyResidencyManager *manager, uint64_t tensor_id) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r || r->inflight_count == 0) return 0;
    r->inflight_count--;
    r->last_touch = next_tick(manager);
    return 1;
}

int rudy_residency_touch(RudyResidencyManager *manager, uint64_t tensor_id) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r) return 0;
    r->last_touch = next_tick(manager);
    return 1;
}

int rudy_residency_move(RudyResidencyManager *manager,
                        uint64_t tensor_id,
                        RudyTier destination,
                        uint64_t expected_generation) {
    RudyTensorRecord *r = rudy_residency_find(manager, tensor_id);
    if (!r || !valid_tier(destination) || r->generation != expected_generation) return 0;
    if (r->owner_count || r->pin_count || r->inflight_count) return 0;
    if (destination == r->tier) {
        r->last_touch = next_tick(manager);
        return 1;
    }
    if (manager->budget.used[r->tier] < r->bytes) return 0;
    if (!rudy_tier_reserve(&manager->budget, destination, r->bytes)) return 0;
    if (!rudy_tier_release(&manager->budget, r->tier, r->bytes)) {
        (void)rudy_tier_release(&manager->budget, destination, r->bytes);
        return 0;
    }
    r->tier = destination;
    r->generation++;
    r->last_touch = next_tick(manager);
    return 1;
}

RudyTensorRecord *rudy_residency_pick_evictable(RudyResidencyManager *manager, RudyTier tier) {
    if (!manager || !valid_tier(tier)) return NULL;
    RudyTensorRecord *victim = NULL;
    for (size_t i = 0; i < manager->capacity; ++i) {
        RudyTensorRecord *r = &manager->records[i];
        if (!r->present || r->tier != tier || r->owner_count || r->pin_count || r->inflight_count) continue;
        if (!victim || r->last_touch < victim->last_touch ||
            (r->last_touch == victim->last_touch && r->tensor_id < victim->tensor_id)) {
            victim = r;
        }
    }
    return victim;
}

#include "rudy_tensor_residency.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
typedef CRITICAL_SECTION RudyResidencyMutex;
#else
#include <pthread.h>
typedef pthread_mutex_t RudyResidencyMutex;
#endif

static int valid_tier(RudyTier tier) {
    return tier >= RUDY_TIER_VRAM && tier < RUDY_TIER_COUNT;
}

static int mutex_init(RudyResidencyManager *manager) {
    RudyResidencyMutex *m = (RudyResidencyMutex *)malloc(sizeof(*m));
    if (!m) return 0;
#ifdef _WIN32
    InitializeCriticalSection(m);
#else
    if (pthread_mutex_init(m, NULL) != 0) {
        free(m);
        return 0;
    }
#endif
    manager->lock = m;
    manager->lock_initialized = 1;
    return 1;
}

static void mutex_destroy(RudyResidencyManager *manager) {
    if (!manager || !manager->lock_initialized || !manager->lock) return;
    RudyResidencyMutex *m = (RudyResidencyMutex *)manager->lock;
#ifdef _WIN32
    DeleteCriticalSection(m);
#else
    pthread_mutex_destroy(m);
#endif
    free(m);
    manager->lock = NULL;
    manager->lock_initialized = 0;
}

static int lock_manager(RudyResidencyManager *manager) {
    if (!manager || !manager->lock_initialized || !manager->lock) return 0;
#ifdef _WIN32
    EnterCriticalSection((RudyResidencyMutex *)manager->lock);
    return 1;
#else
    return pthread_mutex_lock((RudyResidencyMutex *)manager->lock) == 0;
#endif
}

static void unlock_manager(RudyResidencyManager *manager) {
    if (!manager || !manager->lock_initialized || !manager->lock) return;
#ifdef _WIN32
    LeaveCriticalSection((RudyResidencyMutex *)manager->lock);
#else
    pthread_mutex_unlock((RudyResidencyMutex *)manager->lock);
#endif
}

static RudyTensorRecord *find_unlocked(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!manager || tensor_id == 0) return NULL;
    for (size_t i = 0; i < manager->capacity; ++i) {
        RudyTensorRecord *r = &manager->records[i];
        if (r->present && r->tensor_id == tensor_id) return r;
    }
    return NULL;
}

static uint64_t next_tick_unlocked(RudyResidencyManager *manager) {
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

static int move_unlocked(RudyResidencyManager *manager,
                         RudyTensorRecord *r,
                         RudyTier destination,
                         uint64_t expected_generation,
                         int allow_inflight) {
    if (!r || !valid_tier(destination) || r->generation != expected_generation) return 0;
    if (r->owner_count || r->pin_count || (!allow_inflight && r->inflight_count)) return 0;
    if (allow_inflight && r->inflight_count == 0) return 0;
    if (destination == r->tier) {
        r->last_touch = next_tick_unlocked(manager);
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
    r->last_touch = next_tick_unlocked(manager);
    return 1;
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
    if (!mutex_init(manager)) {
        memset(manager, 0, sizeof(*manager));
        return 0;
    }
    return 1;
}

void rudy_residency_destroy(RudyResidencyManager *manager) {
    if (!manager) return;
    mutex_destroy(manager);
}

RudyTensorRecord *rudy_residency_find(RudyResidencyManager *manager, uint64_t tensor_id) {
    return find_unlocked(manager, tensor_id);
}

int rudy_residency_snapshot(RudyResidencyManager *manager,
                            uint64_t tensor_id,
                            RudyTensorRecord *out_record) {
    if (!out_record || !lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r) {
        unlock_manager(manager);
        return 0;
    }
    *out_record = *r;
    unlock_manager(manager);
    return 1;
}

int rudy_residency_register(RudyResidencyManager *manager,
                            uint64_t tensor_id,
                            uint64_t content_hash,
                            uint64_t bytes,
                            RudyTier tier) {
    if (!manager || tensor_id == 0 || bytes == 0 || !valid_tier(tier) || !lock_manager(manager)) return 0;
    if (find_unlocked(manager, tensor_id)) {
        unlock_manager(manager);
        return 0;
    }

    RudyTensorRecord *slot = NULL;
    for (size_t i = 0; i < manager->capacity; ++i) {
        if (!manager->records[i].present) {
            slot = &manager->records[i];
            break;
        }
    }
    if (!slot || !rudy_tier_reserve(&manager->budget, tier, bytes)) {
        unlock_manager(manager);
        return 0;
    }

    memset(slot, 0, sizeof(*slot));
    slot->tensor_id = tensor_id;
    slot->content_hash = content_hash;
    slot->bytes = bytes;
    slot->tier = tier;
    slot->generation = 1;
    slot->last_touch = next_tick_unlocked(manager);
    slot->present = 1;
    unlock_manager(manager);
    return 1;
}

int rudy_residency_set_sha256(RudyResidencyManager *manager,
                                 uint64_t tensor_id,
                                 const uint8_t digest[32]) {
    if (!digest || !lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->owner_count || r->pin_count || r->inflight_count) {
        unlock_manager(manager);
        return 0;
    }
    if (r->has_sha256) {
        int same = memcmp(r->content_sha256, digest, 32) == 0;
        unlock_manager(manager);
        return same;
    }
    memcpy(r->content_sha256, digest, 32);
    r->has_sha256 = 1;
    unlock_manager(manager);
    return 1;
}

int rudy_residency_unregister(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->owner_count || r->pin_count || r->inflight_count ||
        !rudy_tier_release(&manager->budget, r->tier, r->bytes)) {
        unlock_manager(manager);
        return 0;
    }
    memset(r, 0, sizeof(*r));
    unlock_manager(manager);
    return 1;
}

int rudy_residency_verify_content(RudyResidencyManager *manager,
                                  uint64_t tensor_id,
                                  const void *data,
                                  size_t bytes) {
    RudyTensorRecord snapshot;
    if (!data || !rudy_residency_snapshot(manager, tensor_id, &snapshot) || bytes != snapshot.bytes) return 0;
    return rudy_tensor_hash64(data, bytes) == snapshot.content_hash;
}

int rudy_residency_acquire(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->owner_count == UINT32_MAX || r->anonymous_owner_count == UINT32_MAX) {
        unlock_manager(manager);
        return 0;
    }
    r->owner_count++;
    r->anonymous_owner_count++;
    r->last_touch = next_tick_unlocked(manager);
    unlock_manager(manager);
    return 1;
}

int rudy_residency_release(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->anonymous_owner_count == 0 || r->owner_count == 0) {
        unlock_manager(manager);
        return 0;
    }
    r->anonymous_owner_count--;
    r->owner_count--;
    r->last_touch = next_tick_unlocked(manager);
    unlock_manager(manager);
    return 1;
}

int rudy_residency_acquire_owner(RudyResidencyManager *manager,
                                 uint64_t tensor_id,
                                 uint64_t owner_token) {
    if (owner_token == 0 || !lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->owner_count == UINT32_MAX) {
        unlock_manager(manager);
        return 0;
    }
    size_t free_slot = RUDY_RESIDENCY_MAX_OWNER_TOKENS;
    for (size_t i = 0; i < RUDY_RESIDENCY_MAX_OWNER_TOKENS; ++i) {
        if (r->owner_tokens[i] == owner_token) {
            unlock_manager(manager);
            return 0;
        }
        if (r->owner_tokens[i] == 0 && free_slot == RUDY_RESIDENCY_MAX_OWNER_TOKENS) free_slot = i;
    }
    if (free_slot == RUDY_RESIDENCY_MAX_OWNER_TOKENS) {
        unlock_manager(manager);
        return 0;
    }
    r->owner_tokens[free_slot] = owner_token;
    r->owner_count++;
    r->last_touch = next_tick_unlocked(manager);
    unlock_manager(manager);
    return 1;
}

int rudy_residency_release_owner(RudyResidencyManager *manager,
                                 uint64_t tensor_id,
                                 uint64_t owner_token) {
    if (owner_token == 0 || !lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->owner_count == 0) {
        unlock_manager(manager);
        return 0;
    }
    for (size_t i = 0; i < RUDY_RESIDENCY_MAX_OWNER_TOKENS; ++i) {
        if (r->owner_tokens[i] == owner_token) {
            r->owner_tokens[i] = 0;
            r->owner_count--;
            r->last_touch = next_tick_unlocked(manager);
            unlock_manager(manager);
            return 1;
        }
    }
    unlock_manager(manager);
    return 0;
}

int rudy_residency_pin(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->pin_count == UINT32_MAX) {
        unlock_manager(manager);
        return 0;
    }
    r->pin_count++;
    r->last_touch = next_tick_unlocked(manager);
    unlock_manager(manager);
    return 1;
}

int rudy_residency_unpin(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->pin_count == 0) {
        unlock_manager(manager);
        return 0;
    }
    r->pin_count--;
    r->last_touch = next_tick_unlocked(manager);
    unlock_manager(manager);
    return 1;
}

int rudy_residency_begin_io(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->inflight_count == UINT32_MAX || r->owner_count || r->pin_count) {
        unlock_manager(manager);
        return 0;
    }
    r->inflight_count++;
    r->last_touch = next_tick_unlocked(manager);
    unlock_manager(manager);
    return 1;
}

int rudy_residency_end_io(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->inflight_count == 0) {
        unlock_manager(manager);
        return 0;
    }
    r->inflight_count--;
    r->last_touch = next_tick_unlocked(manager);
    unlock_manager(manager);
    return 1;
}

int rudy_residency_touch(RudyResidencyManager *manager, uint64_t tensor_id) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r) {
        unlock_manager(manager);
        return 0;
    }
    r->last_touch = next_tick_unlocked(manager);
    unlock_manager(manager);
    return 1;
}

int rudy_residency_move(RudyResidencyManager *manager,
                        uint64_t tensor_id,
                        RudyTier destination,
                        uint64_t expected_generation) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    int ok = move_unlocked(manager, r, destination, expected_generation, 0);
    unlock_manager(manager);
    return ok;
}

int rudy_residency_commit_transfer(RudyResidencyManager *manager,
                                   uint64_t tensor_id,
                                   RudyTier destination,
                                   uint64_t expected_generation) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->inflight_count == 0) {
        unlock_manager(manager);
        return 0;
    }
    int ok = move_unlocked(manager, r, destination, expected_generation, 1);
    if (ok) r->inflight_count--;
    unlock_manager(manager);
    return ok;
}

int rudy_residency_abort_transfer(RudyResidencyManager *manager,
                                  uint64_t tensor_id,
                                  uint64_t expected_generation) {
    if (!lock_manager(manager)) return 0;
    RudyTensorRecord *r = find_unlocked(manager, tensor_id);
    if (!r || r->generation != expected_generation || r->inflight_count == 0) {
        unlock_manager(manager);
        return 0;
    }
    r->inflight_count--;
    r->last_touch = next_tick_unlocked(manager);
    unlock_manager(manager);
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

int rudy_residency_pick_evictable_snapshot(RudyResidencyManager *manager,
                                           RudyTier tier,
                                           RudyTensorRecord *out_record) {
    if (!out_record || !valid_tier(tier) || !lock_manager(manager)) return 0;
    RudyTensorRecord *victim = NULL;
    for (size_t i = 0; i < manager->capacity; ++i) {
        RudyTensorRecord *r = &manager->records[i];
        if (!r->present || r->tier != tier || r->owner_count || r->pin_count || r->inflight_count) continue;
        if (!victim || r->last_touch < victim->last_touch ||
            (r->last_touch == victim->last_touch && r->tensor_id < victim->tensor_id)) {
            victim = r;
        }
    }
    if (!victim) {
        unlock_manager(manager);
        return 0;
    }
    *out_record = *victim;
    unlock_manager(manager);
    return 1;
}

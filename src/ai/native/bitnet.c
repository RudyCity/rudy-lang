#include "rudy/ai/native/bitnet.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Helper to compute Euclidean norm of float array */
static float vector_norm(const float* vec, uint64_t n) {
    if (!vec || n == 0) return 0.0f;
    double sum = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        double v = (double)vec[i];
        sum += v * v;
    }
    return (float)sqrt(sum);
}

bool rudy_bitnet_scratchpad_init(RudyBitNetScratchpad* scratch) {
    if (!scratch) return false;
    memset(scratch, 0, sizeof(*scratch));
    return true;
}

/* Process-wide aggregate KV memory tracking & admission control (P1-N6 / P1-R3) */
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static SRWLOCK g_kv_quota_lock = SRWLOCK_INIT;
static void kv_quota_lock_acquire(void) {
    AcquireSRWLockExclusive(&g_kv_quota_lock);
}
static void kv_quota_lock_release(void) {
    ReleaseSRWLockExclusive(&g_kv_quota_lock);
}

static uint64_t get_current_thread_id(void) {
    return (uint64_t)GetCurrentThreadId();
}
#else
#include <pthread.h>
static pthread_mutex_t g_kv_quota_lock = PTHREAD_MUTEX_INITIALIZER;
static void kv_quota_lock_acquire(void) {
    pthread_mutex_lock(&g_kv_quota_lock);
}
static void kv_quota_lock_release(void) {
    pthread_mutex_unlock(&g_kv_quota_lock);
}

static uint64_t get_current_thread_id(void) {
    return (uint64_t)pthread_self();
}
#endif

/* ========================================================================= */
/* KV Cache Live Object Registry & Per-Cache Operation Guard (P0-R1 / R4.2)  */
/* ========================================================================= */
typedef enum RudyKVLifeState {
    RUDY_KV_STATE_UNREGISTERED = 0,
    RUDY_KV_STATE_ACTIVE = 1,
    RUDY_KV_STATE_CLOSING = 2
} RudyKVLifeState;

typedef struct RudyBitNetKVCacheRecord {
    RudyBitNetKVCache* kv;
    uint64_t allocated_bytes;
    uint64_t owner_thread_id;
    uint32_t reentrancy_depth;
    uint32_t state;
    bool in_use;
    bool is_heap_allocated;
    uint64_t generation;
} RudyBitNetKVCacheRecord;

#define RUDY_BITNET_INITIAL_KV_REGISTRY_CAPACITY 512

static RudyBitNetKVCacheRecord g_kv_static_records[RUDY_BITNET_INITIAL_KV_REGISTRY_CAPACITY];
static RudyBitNetKVCacheRecord* g_kv_records = g_kv_static_records;
static size_t g_kv_registry_capacity = RUDY_BITNET_INITIAL_KV_REGISTRY_CAPACITY;
static size_t g_kv_registry_count = 0;
static uint64_t g_kv_generation_seq = 1;

static RudyBitNetKVCacheRecord* kv_registry_find_locked(const RudyBitNetKVCache* kv) {
    if (!kv) return NULL;
    for (size_t i = 0; i < g_kv_registry_count; ++i) {
        if (g_kv_records[i].kv == kv) {
            return &g_kv_records[i];
        }
    }
    return NULL;
}

static bool kv_registry_insert_locked(RudyBitNetKVCache* kv, uint64_t allocated_bytes, bool is_heap_allocated) {
    for (size_t i = 0; i < g_kv_registry_count; ++i) {
        if (g_kv_records[i].kv == kv) {
            g_kv_records[i].allocated_bytes = allocated_bytes;
            g_kv_records[i].owner_thread_id = 0;
            g_kv_records[i].reentrancy_depth = 0;
            g_kv_records[i].state = RUDY_KV_STATE_ACTIVE;
            g_kv_records[i].in_use = false;
            g_kv_records[i].is_heap_allocated = is_heap_allocated;
            g_kv_records[i].generation = ++g_kv_generation_seq;
            return true;
        }
    }
    if (g_kv_registry_count >= g_kv_registry_capacity) {
        size_t new_cap = g_kv_registry_capacity * 2;
        RudyBitNetKVCacheRecord* new_arr = NULL;
        if (g_kv_records == g_kv_static_records) {
            new_arr = (RudyBitNetKVCacheRecord*)malloc(new_cap * sizeof(RudyBitNetKVCacheRecord));
            if (!new_arr) return false;
            memcpy(new_arr, g_kv_static_records, g_kv_registry_count * sizeof(RudyBitNetKVCacheRecord));
        } else {
            new_arr = (RudyBitNetKVCacheRecord*)realloc(g_kv_records, new_cap * sizeof(RudyBitNetKVCacheRecord));
            if (!new_arr) return false;
        }
        g_kv_records = new_arr;
        g_kv_registry_capacity = new_cap;
    }
    g_kv_records[g_kv_registry_count].kv = kv;
    g_kv_records[g_kv_registry_count].allocated_bytes = allocated_bytes;
    g_kv_records[g_kv_registry_count].owner_thread_id = 0;
    g_kv_records[g_kv_registry_count].reentrancy_depth = 0;
    g_kv_records[g_kv_registry_count].state = RUDY_KV_STATE_ACTIVE;
    g_kv_records[g_kv_registry_count].in_use = false;
    g_kv_records[g_kv_registry_count].is_heap_allocated = is_heap_allocated;
    g_kv_records[g_kv_registry_count].generation = ++g_kv_generation_seq;
    g_kv_registry_count++;
    return true;
}

static bool kv_registry_remove_locked(const RudyBitNetKVCache* kv, uint64_t* out_allocated) {
    for (size_t i = 0; i < g_kv_registry_count; ++i) {
        if (g_kv_records[i].kv == kv) {
            if (out_allocated) {
                *out_allocated = g_kv_records[i].allocated_bytes;
            }
            g_kv_records[i] = g_kv_records[g_kv_registry_count - 1];
            memset(&g_kv_records[g_kv_registry_count - 1], 0, sizeof(RudyBitNetKVCacheRecord));
            g_kv_registry_count--;
            return true;
        }
    }
    return false;
}

bool rudy_bitnet_kv_cache_is_live(const RudyBitNetKVCache* kv) {
    if (!kv) return false;
    kv_quota_lock_acquire();
    RudyBitNetKVCacheRecord* rec = kv_registry_find_locked(kv);
    bool live = (rec != NULL && rec->state == RUDY_KV_STATE_ACTIVE);
    kv_quota_lock_release();
    return live;
}

static bool kv_cache_begin_op(RudyBitNetKVCache* kv, bool allow_reentrant) {
    if (!kv) return true;
    kv_quota_lock_acquire();
    RudyBitNetKVCacheRecord* rec = kv_registry_find_locked(kv);
    if (!rec || rec->state != RUDY_KV_STATE_ACTIVE) {
        kv_quota_lock_release();
        return false;
    }
    uint64_t tid = get_current_thread_id();
    if (rec->in_use) {
        if (rec->owner_thread_id == tid && allow_reentrant) {
            rec->reentrancy_depth++;
            kv_quota_lock_release();
            return true;
        }
        kv_quota_lock_release();
        return false;
    }
    rec->in_use = true;
    rec->owner_thread_id = tid;
    rec->reentrancy_depth = 1;
    kv_quota_lock_release();
    return true;
}

static void kv_cache_end_op(RudyBitNetKVCache* kv) {
    if (!kv) return;
    kv_quota_lock_acquire();
    RudyBitNetKVCacheRecord* rec = kv_registry_find_locked(kv);
    if (rec && rec->in_use) {
        uint64_t tid = get_current_thread_id();
        if (rec->owner_thread_id == tid) {
            if (rec->reentrancy_depth > 0) {
                rec->reentrancy_depth--;
            }
            if (rec->reentrancy_depth == 0) {
                rec->in_use = false;
                rec->owner_thread_id = 0;
            }
        }
    }
    kv_quota_lock_release();
}

/* ========================================================================= */
/* Model Live Object Registry & Borrow Gate (P0-R1 / R4.2)                  */
/* ========================================================================= */
typedef enum RudyModelLifeState {
    RUDY_MODEL_STATE_UNREGISTERED = 0,
    RUDY_MODEL_STATE_CREATED = 1,
    RUDY_MODEL_STATE_ACTIVE = 2,
    RUDY_MODEL_STATE_CLOSING = 3
} RudyModelLifeState;

typedef struct RudyBitNetModelRecord {
    RudyBitNetModel* model;
    uint32_t active_borrowers;
    uint32_t state;
    bool is_heap_allocated;
    uint64_t generation;
} RudyBitNetModelRecord;

#define RUDY_BITNET_INITIAL_MODEL_REGISTRY_CAPACITY 64

static RudyBitNetModelRecord g_model_static_records[RUDY_BITNET_INITIAL_MODEL_REGISTRY_CAPACITY];
static RudyBitNetModelRecord* g_model_records = g_model_static_records;
static size_t g_model_registry_capacity = RUDY_BITNET_INITIAL_MODEL_REGISTRY_CAPACITY;
static size_t g_model_registry_count = 0;
static uint64_t g_model_generation_seq = 1;

static RudyBitNetModelRecord* model_registry_find_locked(const RudyBitNetModel* model) {
    if (!model) return NULL;
    for (size_t i = 0; i < g_model_registry_count; ++i) {
        if (g_model_records[i].model == model) {
            return &g_model_records[i];
        }
    }
    return NULL;
}

static bool model_registry_insert_locked(RudyBitNetModel* model, bool is_heap_allocated, RudyModelLifeState state) {
    for (size_t i = 0; i < g_model_registry_count; ++i) {
        if (g_model_records[i].model == model) {
            g_model_records[i].active_borrowers = 0;
            g_model_records[i].state = (uint32_t)state;
            g_model_records[i].is_heap_allocated = is_heap_allocated;
            g_model_records[i].generation = ++g_model_generation_seq;
            return true;
        }
    }
    if (g_model_registry_count >= g_model_registry_capacity) {
        size_t new_cap = g_model_registry_capacity * 2;
        RudyBitNetModelRecord* new_arr = NULL;
        if (g_model_records == g_model_static_records) {
            new_arr = (RudyBitNetModelRecord*)malloc(new_cap * sizeof(RudyBitNetModelRecord));
            if (!new_arr) return false;
            memcpy(new_arr, g_model_static_records, g_model_registry_count * sizeof(RudyBitNetModelRecord));
        } else {
            new_arr = (RudyBitNetModelRecord*)realloc(g_model_records, new_cap * sizeof(RudyBitNetModelRecord));
            if (!new_arr) return false;
        }
        g_model_records = new_arr;
        g_model_registry_capacity = new_cap;
    }
    g_model_records[g_model_registry_count].model = model;
    g_model_records[g_model_registry_count].active_borrowers = 0;
    g_model_records[g_model_registry_count].state = (uint32_t)state;
    g_model_records[g_model_registry_count].is_heap_allocated = is_heap_allocated;
    g_model_records[g_model_registry_count].generation = ++g_model_generation_seq;
    g_model_registry_count++;
    return true;
}

static bool model_registry_remove_locked(const RudyBitNetModel* model) {
    for (size_t i = 0; i < g_model_registry_count; ++i) {
        if (g_model_records[i].model == model) {
            g_model_records[i] = g_model_records[g_model_registry_count - 1];
            memset(&g_model_records[g_model_registry_count - 1], 0, sizeof(RudyBitNetModelRecord));
            g_model_registry_count--;
            return true;
        }
    }
    return false;
}

bool rudy_bitnet_model_is_live(const RudyBitNetModel* model) {
    if (!model) return false;
    kv_quota_lock_acquire();
    RudyBitNetModelRecord* rec = model_registry_find_locked(model);
    bool live = (rec != NULL && rec->state == RUDY_MODEL_STATE_ACTIVE);
    kv_quota_lock_release();
    return live;
}

static bool model_begin_borrow(const RudyBitNetModel* model) {
    if (!model) return false;
    kv_quota_lock_acquire();
    RudyBitNetModelRecord* rec = model_registry_find_locked(model);
    if (!rec || rec->state != RUDY_MODEL_STATE_ACTIVE) {
        kv_quota_lock_release();
        return false;
    }
    rec->active_borrowers++;
    kv_quota_lock_release();
    return true;
}

static void model_end_borrow(const RudyBitNetModel* model) {
    if (!model) return;
    kv_quota_lock_acquire();
    RudyBitNetModelRecord* rec = model_registry_find_locked(model);
    if (rec && rec->active_borrowers > 0) {
        rec->active_borrowers--;
    }
    kv_quota_lock_release();
}

bool rudy_bitnet_model_borrow(const RudyBitNetModel* model) {
    return model_begin_borrow(model);
}

void rudy_bitnet_model_unborrow(const RudyBitNetModel* model) {
    model_end_borrow(model);
}

bool rudy_bitnet_kv_cache_acquire(RudyBitNetKVCache* kv) {
    return kv_cache_begin_op(kv, true);
}

void rudy_bitnet_kv_cache_release(RudyBitNetKVCache* kv) {
    kv_cache_end_op(kv);
}

static uint64_t g_process_kv_allocated_bytes = 0;
static uint64_t g_process_kv_max_quota_bytes = RUDY_BITNET_KV_DEFAULT_PROCESS_QUOTA_BYTES;
static uint64_t g_process_kv_active_caches = 0;

uint64_t rudy_bitnet_get_process_kv_allocated_bytes(void) {
    kv_quota_lock_acquire();
    uint64_t val = g_process_kv_allocated_bytes;
    kv_quota_lock_release();
    return val;
}

bool rudy_bitnet_set_process_kv_quota_bytes(uint64_t quota_bytes) {
    kv_quota_lock_acquire();
    uint64_t target_quota = (quota_bytes == 0) ? RUDY_BITNET_KV_DEFAULT_PROCESS_QUOTA_BYTES : quota_bytes;
    if (target_quota < g_process_kv_allocated_bytes) {
        // Refuse to lower quota below currently active allocations (P1-R3)
        kv_quota_lock_release();
        return false;
    }
    g_process_kv_max_quota_bytes = target_quota;
    kv_quota_lock_release();
    return true;
}

uint64_t rudy_bitnet_get_process_kv_quota_bytes(void) {
    kv_quota_lock_acquire();
    uint64_t val = g_process_kv_max_quota_bytes;
    kv_quota_lock_release();
    return val;
}

uint64_t rudy_bitnet_get_process_kv_active_cache_count(void) {
    kv_quota_lock_acquire();
    uint64_t val = g_process_kv_active_caches;
    kv_quota_lock_release();
    return val;
}

bool rudy_bitnet_reset_process_kv_accounting(void) {
    kv_quota_lock_acquire();
    // Safety guard: prevent reset while live caches exist (avoids counter desync/corruption)
    if (g_process_kv_active_caches > 0 || g_process_kv_allocated_bytes > 0 || g_kv_registry_count > 0) {
        kv_quota_lock_release();
        return false;
    }
    g_process_kv_allocated_bytes = 0;
    g_process_kv_max_quota_bytes = RUDY_BITNET_KV_DEFAULT_PROCESS_QUOTA_BYTES;
    g_process_kv_active_caches = 0;
    kv_quota_lock_release();
    return true;
}

bool rudy_bitnet_kv_cache_zero_checked(RudyBitNetKVCache* kv) {
    if (!kv) return false;
    kv_quota_lock_acquire();
    RudyBitNetKVCacheRecord* rec = kv_registry_find_locked(kv);
    if (rec) {
        if (rec->in_use) {
            // Cache is actively being used by another thread; refuse concurrent zero to prevent corruption & TOCTOU (P0-02)
            kv_quota_lock_release();
            return false;
        }
        rec->state = RUDY_KV_STATE_CLOSING;
        uint64_t allocated = rec->allocated_bytes;
        kv_registry_remove_locked(kv, NULL);
        if (g_process_kv_allocated_bytes >= allocated) {
            g_process_kv_allocated_bytes -= allocated;
        } else {
            g_process_kv_allocated_bytes = 0;
        }
        if (g_process_kv_active_caches > 0) {
            g_process_kv_active_caches -= 1;
        }
        kv_quota_lock_release();

        float* k = kv->k_data;
        float* v = kv->v_data;
        if (k) free(k);
        if (v) free(v);
        memset(kv, 0, sizeof(*kv));
        return true;
    }
    kv_quota_lock_release();

    // Not registered: safe zeroing of uninitialized or raw stack memory
    memset(kv, 0, sizeof(*kv));
    return true;
}

void rudy_bitnet_kv_cache_zero(RudyBitNetKVCache* kv) {
    rudy_bitnet_kv_cache_zero_checked(kv);
}

static bool kv_cache_init_internal(RudyBitNetKVCache* kv, uint64_t max_seq_len, uint64_t max_budget_bytes, bool is_heap) {
    if (!kv || max_seq_len == 0 || max_seq_len > RUDY_BITNET_CONTEXT_LENGTH) {
        return false;
    }

    uint64_t budget = max_budget_bytes > 0 ? max_budget_bytes : RUDY_BITNET_KV_MAX_BUDGET_BYTES;
    uint64_t required_bytes = max_seq_len * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    if (required_bytes > budget) {
        return false; // Exceeds caller or session memory budget cap
    }

    // Atomic process-wide aggregate admission control check & reservation (P1-N6 / P1-R3)
    float* old_k = NULL;
    float* old_v = NULL;
    kv_quota_lock_acquire();
    RudyBitNetKVCacheRecord* existing = kv_registry_find_locked(kv);
    if (existing) {
        if (existing->in_use) {
            // Cannot clobber or re-init a cache actively in use (P0-02 / P1-R2)
            kv_quota_lock_release();
            return false;
        }
        // Safely detach prior allocation atomically under lock to conserve quota and eliminate TOCTOU
        uint64_t prior_allocated = existing->allocated_bytes;
        if (g_process_kv_allocated_bytes >= prior_allocated) {
            g_process_kv_allocated_bytes -= prior_allocated;
        } else {
            g_process_kv_allocated_bytes = 0;
        }
        if (g_process_kv_active_caches > 0) {
            g_process_kv_active_caches -= 1;
        }
        kv_registry_remove_locked(kv, NULL);
        old_k = kv->k_data;
        old_v = kv->v_data;
        kv->k_data = NULL;
        kv->v_data = NULL;
        kv->is_allocated = false;
    }

    // 1. Integer overflow defense
    if (required_bytes > UINT64_MAX - g_process_kv_allocated_bytes) {
        kv_quota_lock_release();
        if (old_k) free(old_k);
        if (old_v) free(old_v);
        return false;
    }
    // 2. Aggregate process quota check (safe default bounded quota)
    if (g_process_kv_max_quota_bytes > 0 &&
        g_process_kv_allocated_bytes + required_bytes > g_process_kv_max_quota_bytes) {
        kv_quota_lock_release();
        if (old_k) free(old_k);
        if (old_v) free(old_v);
        return false; // Exceeds process-wide aggregate KV memory quota
    }
    // 3. Active caches count overflow check
    if (g_process_kv_active_caches == UINT64_MAX) {
        kv_quota_lock_release();
        if (old_k) free(old_k);
        if (old_v) free(old_v);
        return false;
    }
    // Atomically reserve quota before allocating heap memory
    g_process_kv_allocated_bytes += required_bytes;
    g_process_kv_active_caches += 1;
    kv_quota_lock_release();

    if (old_k) free(old_k);
    if (old_v) free(old_v);

    uint64_t kv_dim = (uint64_t)RUDY_BITNET_KV_HEAD_COUNT * RUDY_BITNET_HEAD_DIM; // 640
    uint64_t total_elements = (uint64_t)RUDY_BITNET_LAYER_COUNT * max_seq_len * kv_dim;

    float* k_data = (float*)calloc(total_elements, sizeof(float));
    float* v_data = (float*)calloc(total_elements, sizeof(float));
    if (!k_data || !v_data) {
        // Rollback quota reservation on heap allocation failure
        kv_quota_lock_acquire();
        if (g_process_kv_allocated_bytes >= required_bytes) {
            g_process_kv_allocated_bytes -= required_bytes;
        } else {
            g_process_kv_allocated_bytes = 0;
        }
        if (g_process_kv_active_caches > 0) {
            g_process_kv_active_caches -= 1;
        }
        kv_quota_lock_release();

        if (k_data) free(k_data);
        if (v_data) free(v_data);
        memset(kv, 0, sizeof(*kv));
        return false;
    }

    // Register into live cache registry
    kv_quota_lock_acquire();
    if (!kv_registry_insert_locked(kv, required_bytes, is_heap)) {
        if (g_process_kv_allocated_bytes >= required_bytes) {
            g_process_kv_allocated_bytes -= required_bytes;
        } else {
            g_process_kv_allocated_bytes = 0;
        }
        if (g_process_kv_active_caches > 0) {
            g_process_kv_active_caches -= 1;
        }
        kv_quota_lock_release();

        free(k_data);
        free(v_data);
        memset(kv, 0, sizeof(*kv));
        return false;
    }
    kv_quota_lock_release();

    kv->k_data = k_data;
    kv->v_data = v_data;
    kv->max_seq_len = max_seq_len;
    kv->current_len = 0;
    kv->allocated_bytes = required_bytes;
    kv->max_budget_bytes = budget;
    kv->is_allocated = true;
    return true;
}

bool rudy_bitnet_kv_cache_init_budget(RudyBitNetKVCache* kv, uint64_t max_seq_len, uint64_t max_budget_bytes) {
    return kv_cache_init_internal(kv, max_seq_len, max_budget_bytes, false);
}

bool rudy_bitnet_kv_cache_init(RudyBitNetKVCache* kv, uint64_t max_seq_len) {
    return kv_cache_init_internal(kv, max_seq_len, RUDY_BITNET_KV_MAX_BUDGET_BYTES, false);
}

bool rudy_bitnet_kv_cache_reinit_budget(RudyBitNetKVCache* kv, uint64_t max_seq_len, uint64_t max_budget_bytes) {
    if (!kv) return false;
    kv_quota_lock_acquire();
    RudyBitNetKVCacheRecord* rec = kv_registry_find_locked(kv);
    if (rec && rec->in_use) {
        // Cache is actively in use; cannot reinit (P1-R2)
        kv_quota_lock_release();
        return false;
    }
    bool is_heap = rec ? rec->is_heap_allocated : false;
    kv_quota_lock_release();

    if (!rudy_bitnet_kv_cache_free_checked(kv)) {
        if (rec) return false;
    }
    return kv_cache_init_internal(kv, max_seq_len, max_budget_bytes, is_heap);
}

bool rudy_bitnet_kv_cache_reinit(RudyBitNetKVCache* kv, uint64_t max_seq_len) {
    return rudy_bitnet_kv_cache_reinit_budget(kv, max_seq_len, RUDY_BITNET_KV_MAX_BUDGET_BYTES);
}

RudyBitNetKVCache* rudy_bitnet_kv_cache_create_budget(uint64_t max_seq_len, uint64_t max_budget_bytes) {
    RudyBitNetKVCache* kv = (RudyBitNetKVCache*)calloc(1, sizeof(RudyBitNetKVCache));
    if (!kv) return NULL;
    if (!kv_cache_init_internal(kv, max_seq_len, max_budget_bytes, true)) {
        free(kv);
        return NULL;
    }
    return kv;
}

RudyBitNetKVCache* rudy_bitnet_kv_cache_create(uint64_t max_seq_len) {
    return rudy_bitnet_kv_cache_create_budget(max_seq_len, RUDY_BITNET_KV_MAX_BUDGET_BYTES);
}

bool rudy_bitnet_kv_cache_destroy_checked(RudyBitNetKVCache* kv) {
    if (!kv) return false;
    kv_quota_lock_acquire();
    RudyBitNetKVCacheRecord* rec = kv_registry_find_locked(kv);
    if (!rec) {
        // Not registered: safe no-op, never call free(kv) on arbitrary or uninitialized pointers
        kv_quota_lock_release();
        return false;
    }
    if (rec->in_use) {
        // Cache is actively being used by another thread; refuse concurrent destroy to prevent use-after-free (P0-01)
        kv_quota_lock_release();
        return false;
    }
    bool is_heap = rec->is_heap_allocated;
    rec->state = RUDY_KV_STATE_CLOSING;
    uint64_t allocated = rec->allocated_bytes;
    kv_registry_remove_locked(kv, NULL);
    if (g_process_kv_allocated_bytes >= allocated) {
        g_process_kv_allocated_bytes -= allocated;
    } else {
        g_process_kv_allocated_bytes = 0;
    }
    if (g_process_kv_active_caches > 0) {
        g_process_kv_active_caches -= 1;
    }
    kv_quota_lock_release();

    float* k = kv->k_data;
    float* v = kv->v_data;
    if (k) free(k);
    if (v) free(v);

    if (is_heap) {
        free(kv);
    } else {
        // Stack or static storage: never free stack memory (P0-01)
        memset(kv, 0, sizeof(*kv));
    }
    return true;
}

void rudy_bitnet_kv_cache_destroy(RudyBitNetKVCache* kv) {
    rudy_bitnet_kv_cache_destroy_checked(kv);
}

bool rudy_bitnet_kv_cache_reset(RudyBitNetKVCache* kv) {
    if (!kv) return false;
    if (!kv_cache_begin_op(kv, true)) {
        return false;
    }
    if (!kv->is_allocated || !kv->k_data || !kv->v_data) {
        kv_cache_end_op(kv);
        return false;
    }
    uint64_t total_elements = (uint64_t)RUDY_BITNET_LAYER_COUNT * kv->max_seq_len * 640;
    memset(kv->k_data, 0, total_elements * sizeof(float));
    memset(kv->v_data, 0, total_elements * sizeof(float));
    kv->current_len = 0;
    kv_cache_end_op(kv);
    return true;
}

void rudy_bitnet_kv_cache_clear(RudyBitNetKVCache* kv) {
    rudy_bitnet_kv_cache_reset(kv);
}

bool rudy_bitnet_kv_cache_truncate(RudyBitNetKVCache* kv, uint64_t new_len) {
    if (!kv) return false;
    if (!kv_cache_begin_op(kv, true)) {
        return false;
    }
    if (!kv->is_allocated || !kv->k_data || !kv->v_data) {
        kv_cache_end_op(kv);
        return false;
    }
    if (new_len > kv->current_len) {
        kv_cache_end_op(kv);
        return false; // Cannot truncate beyond currently committed length
    }
    if (new_len == kv->current_len) {
        kv_cache_end_op(kv);
        return true;
    }
    // Zero out invalidated slots across all 30 layers
    for (uint32_t l = 0; l < RUDY_BITNET_LAYER_COUNT; ++l) {
        uint64_t start_offset = ((uint64_t)l * kv->max_seq_len + new_len) * 640;
        uint64_t count = (kv->current_len - new_len) * 640;
        memset(kv->k_data + start_offset, 0, count * sizeof(float));
        memset(kv->v_data + start_offset, 0, count * sizeof(float));
    }
    kv->current_len = new_len;
    kv_cache_end_op(kv);
    return true;
}

static void kv_cache_rollback_token(RudyBitNetKVCache* kv, uint64_t pos) {
    if (!kv || !kv->is_allocated || !kv->k_data || !kv->v_data) return;
    if (pos >= kv->max_seq_len) return;
    for (uint32_t l = 0; l < RUDY_BITNET_LAYER_COUNT; ++l) {
        uint64_t offset = ((uint64_t)l * kv->max_seq_len + pos) * 640;
        memset(kv->k_data + offset, 0, 640 * sizeof(float));
        memset(kv->v_data + offset, 0, 640 * sizeof(float));
    }
}

bool rudy_bitnet_kv_cache_free_checked(RudyBitNetKVCache* kv) {
    if (!kv) return false;

    uint64_t allocated = 0;
    kv_quota_lock_acquire();
    RudyBitNetKVCacheRecord* rec = kv_registry_find_locked(kv);
    if (!rec) {
        // Not a registered live cache!
        // Idempotent safe no-op: never dereference uninitialized or garbage k_data/v_data (P0-R1)
        kv_quota_lock_release();
        return false;
    }

    if (rec->in_use) {
        // Cache is actively being used by another thread; refuse concurrent free to prevent crash (P1-R2)
        kv_quota_lock_release();
        return false;
    }

    rec->state = RUDY_KV_STATE_CLOSING;
    allocated = rec->allocated_bytes;
    kv_registry_remove_locked(kv, NULL);

    if (g_process_kv_allocated_bytes >= allocated) {
        g_process_kv_allocated_bytes -= allocated;
    } else {
        g_process_kv_allocated_bytes = 0;
    }
    if (g_process_kv_active_caches > 0) {
        g_process_kv_active_caches -= 1;
    }
    kv_quota_lock_release();

    float* k = kv->k_data;
    float* v = kv->v_data;
    kv->k_data = NULL;
    kv->v_data = NULL;
    kv->max_seq_len = 0;
    kv->current_len = 0;
    kv->allocated_bytes = 0;
    kv->max_budget_bytes = 0;
    kv->is_allocated = false;

    if (k) free(k);
    if (v) free(v);
    return true;
}

void rudy_bitnet_kv_cache_free(RudyBitNetKVCache* kv) {
    rudy_bitnet_kv_cache_free_checked(kv);
}

void rudy_bitnet_model_init(RudyBitNetModel* model) {
    if (!model) return;
    kv_quota_lock_acquire();
    RudyBitNetModelRecord* rec = model_registry_find_locked(model);
    if (rec) {
        if (rec->active_borrowers > 0) {
            // Cannot re-init / wipe model actively in use by inference threads (fail closed)
            kv_quota_lock_release();
            return;
        }
        bool was_active = (rec->state == RUDY_MODEL_STATE_ACTIVE);
        rec->state = RUDY_MODEL_STATE_CLOSING;
        model_registry_remove_locked(model);
        kv_quota_lock_release();
        if (was_active) {
            rudy_native_model_unbind(&model->base);
        }
    } else {
        kv_quota_lock_release();
    }
    memset(model, 0, sizeof(*model));
}

RudyBitNetModel* rudy_bitnet_model_create(void) {
    RudyBitNetModel* m = (RudyBitNetModel*)calloc(1, sizeof(RudyBitNetModel));
    if (!m) return NULL;
    kv_quota_lock_acquire();
    model_registry_insert_locked(m, true, RUDY_MODEL_STATE_CREATED);
    kv_quota_lock_release();
    return m;
}

bool rudy_bitnet_model_destroy_checked(RudyBitNetModel* model) {
    if (!model) return false;
    kv_quota_lock_acquire();
    RudyBitNetModelRecord* rec = model_registry_find_locked(model);
    if (!rec) {
        // Never registered: do NOT call free() on uninitialized or alien pointer (P0-03)
        kv_quota_lock_release();
        return false;
    }
    if (rec->active_borrowers > 0) {
        // Model in use by inference thread! Refuse destroy (fail closed)
        kv_quota_lock_release();
        return false;
    }
    bool is_heap = rec->is_heap_allocated;
    bool was_active = (rec->state == RUDY_MODEL_STATE_ACTIVE);
    rec->state = RUDY_MODEL_STATE_CLOSING;
    model_registry_remove_locked(model);
    kv_quota_lock_release();

    if (was_active) {
        rudy_native_model_unbind(&model->base);
    }
    if (is_heap) {
        free(model);
    } else {
        memset(model, 0, sizeof(*model));
    }
    return true;
}

void rudy_bitnet_model_destroy(RudyBitNetModel* model) {
    rudy_bitnet_model_destroy_checked(model);
}

bool rudy_bitnet_model_reload(const char* path, RudyBitNetModel* model) {
    if (!path || !path[0] || !model) return false;
    kv_quota_lock_acquire();
    RudyBitNetModelRecord* rec = model_registry_find_locked(model);
    if (rec && rec->active_borrowers > 0) {
        // Borrowed model cannot be reloaded (fail closed)
        kv_quota_lock_release();
        return false;
    }
    kv_quota_lock_release();
    return rudy_bitnet_model_load(path, model);
}

static void model_load_cleanup_partial(RudyBitNetModel* model) {
    if (!model) return;
    rudy_native_model_unbind(&model->base);
    memset(model, 0, sizeof(*model));
}

bool rudy_bitnet_model_load(const char* path, RudyBitNetModel* model) {
    if (!path || !path[0] || !model) return false;

    kv_quota_lock_acquire();
    RudyBitNetModelRecord* rec = model_registry_find_locked(model);
    bool is_heap = false;
    if (rec) {
        if (rec->active_borrowers > 0) {
            // Cannot reload while borrowed by inference threads (fail closed)
            kv_quota_lock_release();
            return false;
        }
        is_heap = rec->is_heap_allocated;
        bool was_active = (rec->state == RUDY_MODEL_STATE_ACTIVE);
        rec->state = RUDY_MODEL_STATE_CLOSING;
        model_registry_remove_locked(model);
        kv_quota_lock_release();
        if (was_active) {
            rudy_native_model_unbind(&model->base);
        }
    } else {
        kv_quota_lock_release();
    }
    memset(model, 0, sizeof(*model));

    // 1. Bind base model (token_embd, tied output LM head, output_norm)
    if (!rudy_native_model_bind(path, &model->base)) {
        return false; // Fail closed
    }

    const RudyNativeTensorRegistry* reg = &model->base.registry;

    // Strict schema invariants: GGUF architecture metadata (P1-N4)
    if (strcmp(reg->architecture, "bitnet-b1.58") != 0) {
        model_load_cleanup_partial(model);
        return false;
    }
    if (reg->block_count != RUDY_BITNET_LAYER_COUNT) {
        model_load_cleanup_partial(model);
        return false;
    }
    if (reg->context_length != RUDY_BITNET_CONTEXT_LENGTH) {
        model_load_cleanup_partial(model);
        return false;
    }
    if (reg->embedding_length != RUDY_BITNET_EMBEDDING_DIM) {
        model_load_cleanup_partial(model);
        return false;
    }
    if (model->base.embedding_dim != RUDY_BITNET_EMBEDDING_DIM ||
        model->base.vocab_size != RUDY_BITNET_VOCAB_SIZE) {
        model_load_cleanup_partial(model);
        return false;
    }
    if (reg->feed_forward_length != RUDY_BITNET_FFN_DIM) {
        model_load_cleanup_partial(model);
        return false;
    }
    if (reg->head_count != RUDY_BITNET_HEAD_COUNT ||
        reg->head_count_kv != RUDY_BITNET_KV_HEAD_COUNT) {
        model_load_cleanup_partial(model);
        return false;
    }
    // Mandatory RoPE & RMS metadata policy (P1-R4)
    if (reg->rope_dimension_count != RUDY_BITNET_HEAD_DIM) {
        model_load_cleanup_partial(model);
        return false;
    }
    if (reg->rope_freq_base <= 0.0f || fabsf(reg->rope_freq_base - RUDY_BITNET_ROPE_FREQ_BASE) > 1.0f) {
        model_load_cleanup_partial(model);
        return false;
    }
    if (reg->layer_norm_rms_epsilon <= 0.0f || fabsf(reg->layer_norm_rms_epsilon - RUDY_BITNET_RMS_EPS) > 1e-6f) {
        model_load_cleanup_partial(model);
        return false;
    }

    // Token embedding: strictly rank-2, F16, exact byte footprint
    if (!model->base.token_embd_view.is_valid ||
        !model->base.token_embd_view.data_ptr ||
        model->base.token_embd_view.desc->n_dims != 2 ||
        model->base.token_embd_view.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
        model->base.token_embd_view.desc->dims[1] != RUDY_BITNET_VOCAB_SIZE ||
        model->base.token_embd_view.desc->quant_type != RUDY_NATIVE_QUANT_F16 ||
        model->base.token_embd_view.byte_length < (size_t)RUDY_BITNET_EMBEDDING_DIM * RUDY_BITNET_VOCAB_SIZE * sizeof(uint16_t)) {
        model_load_cleanup_partial(model);
        return false;
    }

    // Tied LM Head invariant: must be tied token_embd, standalone output.weight must NOT exist
    if (!model->base.has_tied_lm_head || rudy_native_registry_find(reg, "output.weight") != NULL) {
        model_load_cleanup_partial(model);
        return false;
    }

    // Final output norm: strictly rank-1, F32, exact byte footprint
    if (!model->base.output_norm_view.is_valid ||
        !model->base.output_norm_view.data_ptr ||
        model->base.output_norm_view.desc->n_dims != 1 ||
        model->base.output_norm_view.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
        model->base.output_norm_view.desc->quant_type != RUDY_NATIVE_QUANT_F32 ||
        model->base.output_norm_view.byte_length < (size_t)RUDY_BITNET_EMBEDDING_DIM * sizeof(float)) {
        model_load_cleanup_partial(model);
        return false;
    }

    const void* mmap_base = model->base.mapped_file.address;
    size_t mmap_size = (size_t)model->base.mapped_file.size;

    // 2. Bind all 30 transformer layers (11 tensors per layer with exact rank and byte length checks)
    for (uint32_t l = 0; l < RUDY_BITNET_LAYER_COUNT; ++l) {
        RudyBitNetLayerWeights* layer = &model->layers[l];
        layer->layer_idx = l;
        char name[128];

        // 1. attn_norm (F32, rank 1, [2560])
        snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->attn_norm) ||
            layer->attn_norm.desc->n_dims != 1 ||
            layer->attn_norm.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->attn_norm.desc->quant_type != RUDY_NATIVE_QUANT_F32 ||
            layer->attn_norm.byte_length < (size_t)RUDY_BITNET_EMBEDDING_DIM * sizeof(float)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 2. attn_q (I2_S, rank 2, [2560, 2560])
        snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
        uint64_t q_span = (uint64_t)RUDY_BITNET_EMBEDDING_DIM * ((RUDY_BITNET_EMBEDDING_DIM + 127) / 128 * 32) + sizeof(float);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->attn_q) ||
            layer->attn_q.desc->n_dims != 2 ||
            layer->attn_q.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->attn_q.desc->dims[1] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->attn_q.desc->quant_type != RUDY_NATIVE_QUANT_I2_S ||
            (uint64_t)layer->attn_q.byte_length < q_span) {
            model_load_cleanup_partial(model);
            return false;
        }
        if (!rudy_native_scalar_i2_s_get_scale_checked(
                layer->attn_q.data_ptr, layer->attn_q.byte_length,
                RUDY_BITNET_EMBEDDING_DIM, RUDY_BITNET_EMBEDDING_DIM, &layer->scale_q)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 3. attn_k (I2_S, rank 2, [2560, 640])
        snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
        uint64_t k_span = (uint64_t)640 * ((RUDY_BITNET_EMBEDDING_DIM + 127) / 128 * 32) + sizeof(float);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->attn_k) ||
            layer->attn_k.desc->n_dims != 2 ||
            layer->attn_k.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->attn_k.desc->dims[1] != 640 ||
            layer->attn_k.desc->quant_type != RUDY_NATIVE_QUANT_I2_S ||
            (uint64_t)layer->attn_k.byte_length < k_span) {
            model_load_cleanup_partial(model);
            return false;
        }
        if (!rudy_native_scalar_i2_s_get_scale_checked(
                layer->attn_k.data_ptr, layer->attn_k.byte_length,
                640, RUDY_BITNET_EMBEDDING_DIM, &layer->scale_k)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 4. attn_v (I2_S, rank 2, [2560, 640])
        snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->attn_v) ||
            layer->attn_v.desc->n_dims != 2 ||
            layer->attn_v.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->attn_v.desc->dims[1] != 640 ||
            layer->attn_v.desc->quant_type != RUDY_NATIVE_QUANT_I2_S ||
            (uint64_t)layer->attn_v.byte_length < k_span) {
            model_load_cleanup_partial(model);
            return false;
        }
        if (!rudy_native_scalar_i2_s_get_scale_checked(
                layer->attn_v.data_ptr, layer->attn_v.byte_length,
                640, RUDY_BITNET_EMBEDDING_DIM, &layer->scale_v)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 5. attn_sub_norm (F32, rank 1, [2560])
        snprintf(name, sizeof(name), "blk.%u.attn_sub_norm.weight", l);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->attn_sub_norm) ||
            layer->attn_sub_norm.desc->n_dims != 1 ||
            layer->attn_sub_norm.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->attn_sub_norm.desc->quant_type != RUDY_NATIVE_QUANT_F32 ||
            layer->attn_sub_norm.byte_length < (size_t)RUDY_BITNET_EMBEDDING_DIM * sizeof(float)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 6. attn_output (I2_S, rank 2, [2560, 2560])
        snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->attn_output) ||
            layer->attn_output.desc->n_dims != 2 ||
            layer->attn_output.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->attn_output.desc->dims[1] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->attn_output.desc->quant_type != RUDY_NATIVE_QUANT_I2_S ||
            (uint64_t)layer->attn_output.byte_length < q_span) {
            model_load_cleanup_partial(model);
            return false;
        }
        if (!rudy_native_scalar_i2_s_get_scale_checked(
                layer->attn_output.data_ptr, layer->attn_output.byte_length,
                RUDY_BITNET_EMBEDDING_DIM, RUDY_BITNET_EMBEDDING_DIM, &layer->scale_output)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 7. ffn_norm (F32, rank 1, [2560])
        snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->ffn_norm) ||
            layer->ffn_norm.desc->n_dims != 1 ||
            layer->ffn_norm.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->ffn_norm.desc->quant_type != RUDY_NATIVE_QUANT_F32 ||
            layer->ffn_norm.byte_length < (size_t)RUDY_BITNET_EMBEDDING_DIM * sizeof(float)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 8. ffn_gate (I2_S, rank 2, [2560, 6912])
        snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
        uint64_t gate_span = (uint64_t)RUDY_BITNET_FFN_DIM * ((RUDY_BITNET_EMBEDDING_DIM + 127) / 128 * 32) + sizeof(float);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->ffn_gate) ||
            layer->ffn_gate.desc->n_dims != 2 ||
            layer->ffn_gate.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->ffn_gate.desc->dims[1] != RUDY_BITNET_FFN_DIM ||
            layer->ffn_gate.desc->quant_type != RUDY_NATIVE_QUANT_I2_S ||
            (uint64_t)layer->ffn_gate.byte_length < gate_span) {
            model_load_cleanup_partial(model);
            return false;
        }
        if (!rudy_native_scalar_i2_s_get_scale_checked(
                layer->ffn_gate.data_ptr, layer->ffn_gate.byte_length,
                RUDY_BITNET_FFN_DIM, RUDY_BITNET_EMBEDDING_DIM, &layer->scale_gate)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 9. ffn_up (I2_S, rank 2, [2560, 6912])
        snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->ffn_up) ||
            layer->ffn_up.desc->n_dims != 2 ||
            layer->ffn_up.desc->dims[0] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->ffn_up.desc->dims[1] != RUDY_BITNET_FFN_DIM ||
            layer->ffn_up.desc->quant_type != RUDY_NATIVE_QUANT_I2_S ||
            (uint64_t)layer->ffn_up.byte_length < gate_span) {
            model_load_cleanup_partial(model);
            return false;
        }
        if (!rudy_native_scalar_i2_s_get_scale_checked(
                layer->ffn_up.data_ptr, layer->ffn_up.byte_length,
                RUDY_BITNET_FFN_DIM, RUDY_BITNET_EMBEDDING_DIM, &layer->scale_up)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 10. ffn_sub_norm (F32, rank 1, [6912])
        snprintf(name, sizeof(name), "blk.%u.ffn_sub_norm.weight", l);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->ffn_sub_norm) ||
            layer->ffn_sub_norm.desc->n_dims != 1 ||
            layer->ffn_sub_norm.desc->dims[0] != RUDY_BITNET_FFN_DIM ||
            layer->ffn_sub_norm.desc->quant_type != RUDY_NATIVE_QUANT_F32 ||
            layer->ffn_sub_norm.byte_length < (size_t)RUDY_BITNET_FFN_DIM * sizeof(float)) {
            model_load_cleanup_partial(model);
            return false;
        }

        // 11. ffn_down (I2_S, rank 2, [6912, 2560])
        snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
        uint64_t down_span = (uint64_t)RUDY_BITNET_EMBEDDING_DIM * ((RUDY_BITNET_FFN_DIM + 127) / 128 * 32) + sizeof(float);
        if (!rudy_native_tensor_view_create(reg, mmap_base, mmap_size, name, &layer->ffn_down) ||
            layer->ffn_down.desc->n_dims != 2 ||
            layer->ffn_down.desc->dims[0] != RUDY_BITNET_FFN_DIM ||
            layer->ffn_down.desc->dims[1] != RUDY_BITNET_EMBEDDING_DIM ||
            layer->ffn_down.desc->quant_type != RUDY_NATIVE_QUANT_I2_S ||
            (uint64_t)layer->ffn_down.byte_length < down_span) {
            model_load_cleanup_partial(model);
            return false;
        }
        if (!rudy_native_scalar_i2_s_get_scale_checked(
                layer->ffn_down.data_ptr, layer->ffn_down.byte_length,
                RUDY_BITNET_EMBEDDING_DIM, RUDY_BITNET_FFN_DIM, &layer->scale_down)) {
            model_load_cleanup_partial(model);
            return false;
        }

        layer->is_valid = true;
    }

    model->is_fully_bound = true;
    model->base.capability_status = RUDY_NATIVE_CAP_FORWARD_READY;

    // Register model in live models registry (P0-R1 / R4.2)
    kv_quota_lock_acquire();
    model_registry_insert_locked(model, is_heap, RUDY_MODEL_STATE_ACTIVE);
    kv_quota_lock_release();

    return true;
}

bool rudy_bitnet_model_free_checked(RudyBitNetModel* model) {
    if (!model) return false;
    kv_quota_lock_acquire();
    RudyBitNetModelRecord* rec = model_registry_find_locked(model);
    if (!rec || rec->state != RUDY_MODEL_STATE_ACTIVE) {
        // Never registered / not live: safe fail-closed no-op (P0-03)
        // NEVER inspect model->base.mapped_file.address on uninitialized/poison memory!
        kv_quota_lock_release();
        return false;
    }
    if (rec->active_borrowers > 0) {
        // Model is actively in use by inference thread(s); refuse concurrent free
        kv_quota_lock_release();
        return false;
    }
    rec->state = RUDY_MODEL_STATE_CLOSING;
    model_registry_remove_locked(model);
    kv_quota_lock_release();

    rudy_native_model_unbind(&model->base);
    memset(model, 0, sizeof(*model));
    return true;
}

void rudy_bitnet_model_free(RudyBitNetModel* model) {
    rudy_bitnet_model_free_checked(model);
}

bool rudy_bitnet_bitlinear_checked(const RudyNativeTensorView* weight_view,
                                   float weight_scale,
                                   const float* input,
                                   size_t input_capacity,
                                   float* output,
                                   size_t output_capacity,
                                   uint64_t m_rows,
                                   uint64_t k_cols,
                                   RudyBitLinearMode mode,
                                   int8_t* q_act_scratch,
                                   size_t q_act_capacity) {
    if (!weight_view || !weight_view->is_valid || !weight_view->data_ptr || !weight_view->desc ||
        !input || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    if (input_capacity < (size_t)k_cols || output_capacity < (size_t)m_rows) {
        return false;
    }

    if (mode != RUDY_BITLINEAR_F32 && mode != RUDY_BITLINEAR_I8_S) {
        return false;
    }

    // Rank and dimension validation
    if (weight_view->desc->n_dims != 2) {
        return false;
    }
    // GGUF stores 2D tensors as dims[0] = columns (k_cols), dims[1] = rows (m_rows)
    if (weight_view->desc->dims[0] != k_cols || weight_view->desc->dims[1] != m_rows) {
        return false;
    }
    if (weight_view->desc->quant_type != RUDY_NATIVE_QUANT_I2_S) {
        return false;
    }

    // Overflow-safe packed span and row arithmetic
    if (k_cols > UINT64_MAX - 127) return false;
    uint64_t blocks_per_row = (k_cols + 127) / 128;
    if (blocks_per_row > UINT64_MAX / 32) return false;
    uint64_t row_bytes = blocks_per_row * 32;
    if (m_rows > UINT64_MAX / row_bytes) return false;
    uint64_t packed_bytes = m_rows * row_bytes;
    if (packed_bytes > UINT64_MAX - sizeof(float)) return false;
    uint64_t expected_total_bytes = packed_bytes + sizeof(float);

    if ((uint64_t)weight_view->byte_length < expected_total_bytes) {
        return false;
    }

    // Scale validation (parameter and global scale tail)
    if (!isfinite(weight_scale) || weight_scale <= 0.0f) {
        return false;
    }

    float tail_scale = 0.0f;
    memcpy(&tail_scale, (const uint8_t*)weight_view->data_ptr + packed_bytes, sizeof(float));
    if (!isfinite(tail_scale) || tail_scale <= 0.0f) {
        return false;
    }
    if (fabsf(weight_scale - tail_scale) > 1e-4f * tail_scale) {
        return false;
    }

    if (mode == RUDY_BITLINEAR_F32) {
        // Exact scalar float dot product
        return rudy_native_scalar_matvec_i2_s_scale(
            weight_view->data_ptr, input, NULL, output, m_rows, k_cols, weight_scale);
    }

    // mode == RUDY_BITLINEAR_I8_S: scale-aware 8-bit activation quantization (zero heap allocation)
    int8_t* q_act = q_act_scratch;
    bool allocated = false;
    if (!q_act) {
        q_act = (int8_t*)malloc(k_cols * sizeof(int8_t));
        if (!q_act) return false;
        allocated = true;
    } else if (q_act_capacity < (size_t)k_cols) {
        return false;
    }

    float act_scale = 0.0f;
    int32_t act_sum = 0;
    if (!rudy_native_scalar_quantize_row_i8_s(input, q_act, k_cols, &act_scale, &act_sum)) {
        if (allocated) free(q_act);
        return false;
    }

    if (act_scale <= 0.0f) {
        for (uint64_t r = 0; r < m_rows; ++r) {
            output[r] = 0.0f;
        }
        if (allocated) free(q_act);
        return true;
    }

    const uint8_t* base = (const uint8_t*)weight_view->data_ptr;
    float inv_act_scale = 1.0f / act_scale;
    static const int8_t k_map2bit_i8[4] = { -1, 0, 1, 0 };

    for (uint64_t r = 0; r < m_rows; ++r) {
        const uint8_t* p = base + r * row_bytes;
        int64_t int_dot = 0;
        uint64_t done = 0;

        while (done < k_cols) {
            uint64_t rem = k_cols - done;
            uint64_t cols0 = rem > 32 ? 32 : rem;
            uint64_t cols1 = rem > 64 ? 32 : (rem > 32 ? rem - 32 : 0);
            uint64_t cols2 = rem > 96 ? 32 : (rem > 64 ? rem - 64 : 0);
            uint64_t cols3 = rem > 128 ? 32 : (rem > 96 ? rem - 96 : 0);

            for (uint64_t gp = 0; gp < 32; ++gp) {
                uint8_t byte = p[(done / 4) + gp];
                int v0 = (int)k_map2bit_i8[(byte >> 6) & 0x03];
                int v1 = (int)k_map2bit_i8[(byte >> 4) & 0x03];
                int v2 = (int)k_map2bit_i8[(byte >> 2) & 0x03];
                int v3 = (int)k_map2bit_i8[(byte >> 0) & 0x03];

                if (gp < cols0) int_dot += (int64_t)v0 * (int64_t)q_act[done + 0 * 32 + gp];
                if (gp < cols1) int_dot += (int64_t)v1 * (int64_t)q_act[done + 1 * 32 + gp];
                if (gp < cols2) int_dot += (int64_t)v2 * (int64_t)q_act[done + 2 * 32 + gp];
                if (gp < cols3) int_dot += (int64_t)v3 * (int64_t)q_act[done + 3 * 32 + gp];
            }
            done += 128;
        }

        output[r] = (float)int_dot * inv_act_scale * weight_scale;
    }

    if (allocated) free(q_act);
    return true;
}

bool rudy_bitnet_forward_layer(const RudyBitNetModel* model,
                               uint32_t layer_idx,
                               const float* x_in,
                               float* x_out,
                               uint64_t pos,
                               RudyBitNetKVCache* kv,
                               RudyBitNetScratchpad* scratch,
                               RudyBitLinearMode mode,
                               RudyBitNetLayerDiagnostics* diag) {
    if (!model || !model->is_fully_bound || layer_idx >= RUDY_BITNET_LAYER_COUNT ||
        !x_in || !x_out || !scratch) {
        return false;
    }
    if (mode != RUDY_BITLINEAR_F32 && mode != RUDY_BITLINEAR_I8_S) {
        return false;
    }

    if (!model_begin_borrow(model)) {
        return false;
    }

    const RudyBitNetLayerWeights* layer = &model->layers[layer_idx];
    if (!layer->is_valid) {
        model_end_borrow(model);
        return false;
    }

    // KV Cache sequence & per-cache reentrant operation guard (P1-N3 / P1-R2)
    if (kv) {
        if (!kv_cache_begin_op(kv, true)) {
            model_end_borrow(model);
            return false;
        }
        if (!kv->is_allocated || !kv->k_data || !kv->v_data || kv->max_seq_len == 0) {
            kv_cache_end_op(kv);
            model_end_borrow(model);
            return false;
        }
        if (pos >= kv->max_seq_len) {
            kv_cache_end_op(kv);
            model_end_borrow(model);
            return false;
        }
        // Strict sequential entry invariant: pos must match current_len exactly
        // Rejects both skipped positions (pos > current_len) and stale overwrites (pos < current_len)
        if (pos != kv->current_len) {
            kv_cache_end_op(kv);
            model_end_borrow(model);
            return false;
        }
    } else {
        // kv == NULL fallback only valid for single-token pos 0
        if (pos != 0) {
            model_end_borrow(model);
            return false;
        }
    }

    bool success = false;
    do {
        // 1. Attention Pre-Norm
        if (!rudy_native_scalar_rmsnorm(x_in,
                                        (const float*)layer->attn_norm.data_ptr,
                                        scratch->norm_attn,
                                        RUDY_BITNET_EMBEDDING_DIM,
                                        RUDY_BITNET_RMS_EPS)) {
            break;
        }

        // 2. Q, K, V Projections via Checked BitLinear with explicit buffer capacities
        if (!rudy_bitnet_bitlinear_checked(&layer->attn_q, layer->scale_q, scratch->norm_attn,
                                           RUDY_BITNET_EMBEDDING_DIM, scratch->q, RUDY_BITNET_EMBEDDING_DIM,
                                           RUDY_BITNET_EMBEDDING_DIM, RUDY_BITNET_EMBEDDING_DIM,
                                           mode, scratch->q_act_2560, RUDY_BITNET_EMBEDDING_DIM)) {
            break;
        }
        if (!rudy_bitnet_bitlinear_checked(&layer->attn_k, layer->scale_k, scratch->norm_attn,
                                           RUDY_BITNET_EMBEDDING_DIM, scratch->k, 640,
                                           640, RUDY_BITNET_EMBEDDING_DIM,
                                           mode, scratch->q_act_2560, RUDY_BITNET_EMBEDDING_DIM)) {
            break;
        }
        if (!rudy_bitnet_bitlinear_checked(&layer->attn_v, layer->scale_v, scratch->norm_attn,
                                           RUDY_BITNET_EMBEDDING_DIM, scratch->v, 640,
                                           640, RUDY_BITNET_EMBEDDING_DIM,
                                           mode, scratch->q_act_2560, RUDY_BITNET_EMBEDDING_DIM)) {
            break;
        }

        // 3. NeoX RoPE on Q and K
        if (!rudy_native_scalar_rope(scratch->q, scratch->k, pos,
                                     RUDY_BITNET_HEAD_COUNT,
                                     RUDY_BITNET_KV_HEAD_COUNT,
                                     RUDY_BITNET_HEAD_DIM,
                                     RUDY_BITNET_ROPE_FREQ_BASE)) {
            break;
        }

        // 4. KV Cache Update & GQA Scaled Dot-Product Attention
        if (kv && kv->is_allocated) {
            uint64_t kv_offset = ((uint64_t)layer_idx * kv->max_seq_len + pos) * 640;
            memcpy(kv->k_data + kv_offset, scratch->k, 640 * sizeof(float));
            memcpy(kv->v_data + kv_offset, scratch->v, 640 * sizeof(float));

            const float* layer_k = kv->k_data + (uint64_t)layer_idx * kv->max_seq_len * 640;
            const float* layer_v = kv->v_data + (uint64_t)layer_idx * kv->max_seq_len * 640;

            if (!rudy_native_scalar_gqa_causal_attention_scratch(scratch->q,
                                                                 layer_k,
                                                                 layer_v,
                                                                 scratch->attn_ctx,
                                                                 RUDY_BITNET_HEAD_COUNT,
                                                                 RUDY_BITNET_KV_HEAD_COUNT,
                                                                 RUDY_BITNET_HEAD_DIM,
                                                                 kv->max_seq_len,
                                                                 pos,
                                                                 scratch->attn_scores,
                                                                 RUDY_BITNET_CONTEXT_LENGTH)) {
                break;
            }
        } else {
            // At pos 0, attention score softmax of single token is identically 1.0.
            // Grouped Query Attention (4:1): replicate each of 5 KV heads 4 times into 20 Q heads.
            for (uint64_t h_q = 0; h_q < RUDY_BITNET_HEAD_COUNT; ++h_q) {
                uint64_t h_kv = h_q / (RUDY_BITNET_HEAD_COUNT / RUDY_BITNET_KV_HEAD_COUNT);
                memcpy(scratch->attn_ctx + h_q * RUDY_BITNET_HEAD_DIM,
                       scratch->v + h_kv * RUDY_BITNET_HEAD_DIM,
                       RUDY_BITNET_HEAD_DIM * sizeof(float));
            }
        }

        // 5. Attention Sub-Norm
        if (!rudy_native_scalar_rmsnorm(scratch->attn_ctx,
                                        (const float*)layer->attn_sub_norm.data_ptr,
                                        scratch->sub_norm_attn,
                                        RUDY_BITNET_EMBEDDING_DIM,
                                        RUDY_BITNET_RMS_EPS)) {
            break;
        }

        // 6. Attention Output Projection
        if (!rudy_bitnet_bitlinear_checked(&layer->attn_output, layer->scale_output, scratch->sub_norm_attn,
                                           RUDY_BITNET_EMBEDDING_DIM, scratch->attn_out, RUDY_BITNET_EMBEDDING_DIM,
                                           RUDY_BITNET_EMBEDDING_DIM, RUDY_BITNET_EMBEDDING_DIM,
                                           mode, scratch->q_act_2560, RUDY_BITNET_EMBEDDING_DIM)) {
            break;
        }

        // 7. Attention Residual Addition: ffn_inp = x_in + attn_out
        if (!rudy_native_scalar_residual_add(x_in, scratch->attn_out,
                                             scratch->ffn_inp,
                                             RUDY_BITNET_EMBEDDING_DIM, 1.0f)) {
            break;
        }

        // 8. FFN Pre-Norm
        if (!rudy_native_scalar_rmsnorm(scratch->ffn_inp,
                                        (const float*)layer->ffn_norm.data_ptr,
                                        scratch->norm_ffn,
                                        RUDY_BITNET_EMBEDDING_DIM,
                                        RUDY_BITNET_RMS_EPS)) {
            break;
        }

        // 9. FFN Gate & Up Projections
        if (!rudy_bitnet_bitlinear_checked(&layer->ffn_gate, layer->scale_gate, scratch->norm_ffn,
                                           RUDY_BITNET_EMBEDDING_DIM, scratch->gate, RUDY_BITNET_FFN_DIM,
                                           RUDY_BITNET_FFN_DIM, RUDY_BITNET_EMBEDDING_DIM,
                                           mode, scratch->q_act_2560, RUDY_BITNET_EMBEDDING_DIM)) {
            break;
        }
        if (!rudy_bitnet_bitlinear_checked(&layer->ffn_up, layer->scale_up, scratch->norm_ffn,
                                           RUDY_BITNET_EMBEDDING_DIM, scratch->up, RUDY_BITNET_FFN_DIM,
                                           RUDY_BITNET_FFN_DIM, RUDY_BITNET_EMBEDDING_DIM,
                                           mode, scratch->q_act_2560, RUDY_BITNET_EMBEDDING_DIM)) {
            break;
        }

        // 10. ReLU² Gating: ffn_act = (max(0, gate))^2 * up
        if (!rudy_native_scalar_ffn_relu2_gate(scratch->gate, scratch->up,
                                               scratch->ffn_act,
                                               RUDY_BITNET_FFN_DIM)) {
            break;
        }

        // 11. FFN Sub-Norm
        if (!rudy_native_scalar_rmsnorm(scratch->ffn_act,
                                        (const float*)layer->ffn_sub_norm.data_ptr,
                                        scratch->sub_norm_ffn,
                                        RUDY_BITNET_FFN_DIM,
                                        RUDY_BITNET_RMS_EPS)) {
            break;
        }

        // 12. FFN Down Projection
        if (!rudy_bitnet_bitlinear_checked(&layer->ffn_down, layer->scale_down, scratch->sub_norm_ffn,
                                           RUDY_BITNET_FFN_DIM, scratch->ffn_out, RUDY_BITNET_EMBEDDING_DIM,
                                           RUDY_BITNET_EMBEDDING_DIM, RUDY_BITNET_FFN_DIM,
                                           mode, scratch->q_act_6912, RUDY_BITNET_FFN_DIM)) {
            break;
        }

        // 13. FFN Residual Addition: x_out = ffn_inp + ffn_out
        if (!rudy_native_scalar_residual_add(scratch->ffn_inp, scratch->ffn_out,
                                             x_out,
                                             RUDY_BITNET_EMBEDDING_DIM, 1.0f)) {
            break;
        }

        // Optional Diagnostics
        if (diag) {
            diag->norm_attn_norm     = vector_norm(scratch->norm_attn, RUDY_BITNET_EMBEDDING_DIM);
            diag->q_norm             = vector_norm(scratch->q, RUDY_BITNET_EMBEDDING_DIM);
            diag->k_norm             = vector_norm(scratch->k, 640);
            diag->v_norm             = vector_norm(scratch->v, 640);
            diag->attn_ctx_norm      = vector_norm(scratch->attn_ctx, RUDY_BITNET_EMBEDDING_DIM);
            diag->sub_norm_attn_norm = vector_norm(scratch->sub_norm_attn, RUDY_BITNET_EMBEDDING_DIM);
            diag->attn_out_norm      = vector_norm(scratch->attn_out, RUDY_BITNET_EMBEDDING_DIM);
            diag->ffn_inp_norm       = vector_norm(scratch->ffn_inp, RUDY_BITNET_EMBEDDING_DIM);
            diag->norm_ffn_norm      = vector_norm(scratch->norm_ffn, RUDY_BITNET_EMBEDDING_DIM);
            diag->gate_norm          = vector_norm(scratch->gate, RUDY_BITNET_FFN_DIM);
            diag->up_norm            = vector_norm(scratch->up, RUDY_BITNET_FFN_DIM);
            diag->ffn_act_norm       = vector_norm(scratch->ffn_act, RUDY_BITNET_FFN_DIM);
            diag->sub_norm_ffn_norm  = vector_norm(scratch->sub_norm_ffn, RUDY_BITNET_FFN_DIM);
            diag->ffn_out_norm       = vector_norm(scratch->ffn_out, RUDY_BITNET_EMBEDDING_DIM);
            diag->l_out_norm         = vector_norm(x_out, RUDY_BITNET_EMBEDDING_DIM);
        }

        success = true;
    } while(0);

    if (kv) {
        kv_cache_end_op(kv);
    }
    model_end_borrow(model);
    return success;
}

bool rudy_bitnet_forward_token(const RudyBitNetModel* model,
                               uint64_t token_id,
                               uint64_t pos,
                               RudyBitNetKVCache* kv,
                               RudyBitNetScratchpad* scratch,
                               float* out_logits,
                               RudyBitLinearMode mode) {
    if (!model || !model->is_fully_bound || !scratch) return false;
    if (token_id >= RUDY_BITNET_VOCAB_SIZE) return false;
    if (mode != RUDY_BITLINEAR_F32 && mode != RUDY_BITLINEAR_I8_S) return false;

    if (!model_begin_borrow(model)) {
        return false;
    }

    // Strict sequential position and KV integrity contract (P1-R2)
    if (kv) {
        if (!kv_cache_begin_op(kv, true)) {
            model_end_borrow(model);
            return false;
        }
        if (!kv->is_allocated || !kv->k_data || !kv->v_data || kv->max_seq_len == 0) {
            kv_cache_end_op(kv);
            model_end_borrow(model);
            return false;
        }
        if (pos != kv->current_len) {
            kv_cache_end_op(kv);
            model_end_borrow(model);
            return false; // Strict sequential contract: reject skipped positions or accidental overwrites
        }
        if (pos >= kv->max_seq_len) {
            kv_cache_end_op(kv);
            model_end_borrow(model);
            return false; // Exceeds allocated context capacity
        }
    } else if (pos != 0) {
        model_end_borrow(model);
        return false;
    }

    // 1. Lookup embedding for token_id
    if (!rudy_native_lookup_embedding(&model->base, token_id, scratch->hidden_in, RUDY_BITNET_EMBEDDING_DIM)) {
        if (kv) kv_cache_end_op(kv);
        model_end_borrow(model);
        return false;
    }

    // 2. Sequentially pass through all 30 transformer layers
    float* cur = scratch->hidden_in;
    float* next = scratch->ping_pong;

    for (uint32_t l = 0; l < RUDY_BITNET_LAYER_COUNT; ++l) {
        if (!rudy_bitnet_forward_layer(model, l, cur, next, pos, kv, scratch, mode, NULL)) {
            // Transaction failure safety: zero out partial K/V for this token so cache stays uncorrupted
            if (kv) {
                kv_cache_rollback_token(kv, pos);
                kv_cache_end_op(kv);
            }
            model_end_borrow(model);
            return false;
        }
        // Ping-pong buffers
        float* tmp = cur;
        cur = next;
        next = tmp;
    }

    // 3. Final Model Output RMSNorm
    if (!rudy_native_scalar_rmsnorm(cur,
                                    (const float*)model->base.output_norm_view.data_ptr,
                                    scratch->final_norm,
                                    RUDY_BITNET_EMBEDDING_DIM,
                                    RUDY_BITNET_RMS_EPS)) {
        if (kv) {
            kv_cache_rollback_token(kv, pos);
            kv_cache_end_op(kv);
        }
        model_end_borrow(model);
        return false;
    }

    // 4. Tied LM Head Vocabulary Projection
    if (out_logits) {
        if (!rudy_native_scalar_tied_lm_head_logits(&model->base,
                                                    scratch->final_norm,
                                                    out_logits,
                                                    RUDY_BITNET_VOCAB_SIZE)) {
            if (kv) {
                kv_cache_rollback_token(kv, pos);
                kv_cache_end_op(kv);
            }
            model_end_borrow(model);
            return false;
        }
    }

    // 5. Atomic commit: update KV sequence length only upon 100% complete token success
    if (kv) {
        kv->current_len = pos + 1;
        kv_cache_end_op(kv);
    }
    model_end_borrow(model);
    return true;
}

bool rudy_bitnet_forward_prefill(const RudyBitNetModel* model,
                                 const int32_t* tokens,
                                 uint64_t n_tokens,
                                 RudyBitNetKVCache* kv,
                                 RudyBitNetScratchpad* scratch,
                                 float* out_logits,
                                 RudyBitLinearMode mode) {
    if (!model || !model->is_fully_bound || !tokens || n_tokens == 0 || !scratch) {
        return false;
    }
    if (mode != RUDY_BITLINEAR_F32 && mode != RUDY_BITLINEAR_I8_S) {
        return false;
    }

    if (!model_begin_borrow(model)) {
        return false;
    }

    // Cache initial state guard: prefill must start with a clean cache at pos 0
    if (kv) {
        if (!kv_cache_begin_op(kv, true)) {
            model_end_borrow(model);
            return false;
        }
        if (!kv->is_allocated || !kv->k_data || !kv->v_data || kv->max_seq_len == 0) {
            kv_cache_end_op(kv);
            model_end_borrow(model);
            return false;
        }
        if (kv->current_len != 0) {
            kv_cache_end_op(kv);
            model_end_borrow(model);
            return false; // Reject non-empty KV cache to prevent silent corruption/overwrite
        }
        if (n_tokens > kv->max_seq_len) {
            kv_cache_end_op(kv);
            model_end_borrow(model);
            return false;
        }
    }

    // Pre-validate all prompt token IDs before mutating any state
    for (uint64_t t = 0; t < n_tokens; ++t) {
        int32_t tok = tokens[t];
        if (tok < 0 || (uint64_t)tok >= RUDY_BITNET_VOCAB_SIZE) {
            if (kv) kv_cache_end_op(kv);
            model_end_borrow(model);
            return false;
        }
    }

    // Process tokens sequentially
    for (uint64_t t = 0; t < n_tokens; ++t) {
        uint64_t tok = (uint64_t)tokens[t];
        float* step_logits = (t == n_tokens - 1) ? out_logits : NULL;
        if (!rudy_bitnet_forward_token(model, tok, t, kv, scratch, step_logits, mode)) {
            // Aborted prefill: transaction rollback - wipe cache clean so no stale partial state remains
            if (kv) {
                rudy_bitnet_kv_cache_reset(kv);
                kv_cache_end_op(kv);
            }
            model_end_borrow(model);
            return false;
        }
    }

    if (kv) {
        kv_cache_end_op(kv);
    }
    model_end_borrow(model);
    return true;
}

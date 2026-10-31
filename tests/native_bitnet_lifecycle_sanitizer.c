/*
 * Focused native BitNet lifecycle sanitizer harness.
 * Run on Linux/WSL: bash scripts/verify-bitnet-lifecycle-sanitizers.sh all
 */
#define _POSIX_C_SOURCE 200809L
#include "rudy/ai/native/bitnet.h"
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { THREADS = 4, ITERATIONS = 64 };

/* Linux-only deterministic fault injection: the native registries use malloc
 * when expanding beyond static entries. GCC -Wl,--wrap=malloc reaches exactly
 * those calls, while heap-created model/cache structs use calloc. */
static int fail_next_registry_malloc = 0;
void* __real_malloc(size_t size);
void* __wrap_malloc(size_t size) {
    if (fail_next_registry_malloc) {
        fail_next_registry_malloc = 0;
        return NULL;
    }
    return __real_malloc(size);
}

typedef struct {
    pthread_barrier_t* gate;
    int index;
    int failures;
} WorkerArgs;

static void* multi_cache_worker(void* opaque) {
    WorkerArgs* a = (WorkerArgs*)opaque;
    for (int i = 0; i < ITERATIONS; ++i) {
        RudyBitNetKVCache kv = {0};
        int start = pthread_barrier_wait(a->gate);
        assert(start == 0 || start == PTHREAD_BARRIER_SERIAL_THREAD);
        if (rudy_bitnet_kv_cache_init(&kv, 16)) {
            assert(rudy_bitnet_kv_cache_is_live(&kv));
            assert(rudy_bitnet_kv_cache_reset(&kv));
            assert(rudy_bitnet_kv_cache_free_checked(&kv));
        } else {
            ++a->failures;
        }
        int rc = pthread_barrier_wait(a->gate);
        assert(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
    }
    return NULL;
}

static void test_basic_lifetime(void) {
    assert(rudy_bitnet_reset_process_kv_accounting());
    RudyBitNetKVCache* heap = rudy_bitnet_kv_cache_create(16);
    assert(heap && rudy_bitnet_kv_cache_is_live(heap));
    assert(rudy_bitnet_kv_cache_free_checked(heap));
    assert(rudy_bitnet_kv_cache_destroy_checked(heap));

    heap = rudy_bitnet_kv_cache_create(16);
    assert(heap);
    assert(rudy_bitnet_kv_cache_zero_checked(heap));
    assert(rudy_bitnet_kv_cache_destroy_checked(heap));

    for (int i = 0; i < 64; ++i) {
        RudyBitNetKVCache stack = {0};
        assert(rudy_bitnet_kv_cache_init(&stack, 8));
        assert(rudy_bitnet_kv_cache_reinit(&stack, 16));
        assert(rudy_bitnet_kv_cache_destroy_checked(&stack));
    }
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
}


static void test_registry_growth_allocation_failure(void) {
    /* 64 model records fit in the initial static model registry. */
    RudyBitNetModel* models[65];
    for (int i=0; i<64; ++i) {
        models[i] = rudy_bitnet_model_create();
        assert(models[i]);
    }
    fail_next_registry_malloc = 1;
    assert(!rudy_bitnet_model_create());
    assert(fail_next_registry_malloc == 0);
    models[64] = rudy_bitnet_model_create();
    assert(models[64]);
    for (int i=64; i>=0; --i) {
        assert(rudy_bitnet_model_destroy_checked(models[i]));
    }

    /* 512 first-use KV records fit without growing the static cache registry.
     * Inject failure on item 513 and verify no reservation/quota was leaked. */
    RudyBitNetKVCache* caches = calloc(513, sizeof(RudyBitNetKVCache));
    assert(caches);
    for (int i=0; i<512; ++i) {
        assert(rudy_bitnet_kv_cache_init(&caches[i], 1));
    }
    const uint64_t bytes = 512ULL * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == bytes);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 512);
    fail_next_registry_malloc = 1;
    assert(!rudy_bitnet_kv_cache_init(&caches[512], 1));
    assert(fail_next_registry_malloc == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == bytes);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 512);
    assert(rudy_bitnet_kv_cache_init(&caches[512], 1));
    for (int i=512; i>=0; --i) {
        assert(rudy_bitnet_kv_cache_free_checked(&caches[i]));
    }
    free(caches);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_reset_process_kv_accounting());
    puts("REGISTRY GROWTH OOM ROLLBACK: PASS");
}

static void test_fail_closed_model(void) {
    enum { MODELS = 96 };
    RudyBitNetModel* models[MODELS];
    for (int i = 0; i < MODELS; ++i) {
        models[i] = rudy_bitnet_model_create();
        assert(models[i]);
    }
    for (int i = 0; i < MODELS; ++i) {
        assert(rudy_bitnet_model_destroy_checked(models[i]));
    }
    RudyBitNetModel* poison = malloc(sizeof(RudyBitNetModel));
    assert(poison);
    memset(poison, 0xcc, sizeof(*poison));
    assert(!rudy_bitnet_model_free_checked(poison));
    assert(!rudy_bitnet_model_destroy_checked(poison));
    assert(!rudy_bitnet_model_borrow(poison));
    free(poison);
}


typedef struct {
    pthread_barrier_t begin;
    pthread_barrier_t finish;
    RudyBitNetKVCache* cache;
    int rounds;
    int free_failures; int init_failures;
} SharedRace;

static void* shared_cache_free_worker(void* arg) {
    SharedRace* r = (SharedRace*)arg;
    for (int i=0; i<r->rounds; ++i) {
        int x = pthread_barrier_wait(&r->begin);
        assert(x == 0 || x == PTHREAD_BARRIER_SERIAL_THREAD);
        if (!rudy_bitnet_kv_cache_free_checked(r->cache)) ++r->free_failures;
        x = pthread_barrier_wait(&r->finish);
        assert(x == 0 || x == PTHREAD_BARRIER_SERIAL_THREAD);
    }
    return NULL;
}

static void* shared_cache_init_worker(void* arg) {
    SharedRace* r = (SharedRace*)arg;
    for (int i=0; i<r->rounds; ++i) {
        int x = pthread_barrier_wait(&r->begin);
        assert(x == 0 || x == PTHREAD_BARRIER_SERIAL_THREAD);
        if (!rudy_bitnet_kv_cache_init(r->cache, 16)) ++r->init_failures;
        x = pthread_barrier_wait(&r->finish);
        assert(x == 0 || x == PTHREAD_BARRIER_SERIAL_THREAD);
    }
    return NULL;
}

static void test_shared_cache_teardown_init_race(void) {
    RudyBitNetKVCache cache = {0};
    assert(rudy_bitnet_kv_cache_init(&cache, 16));
    SharedRace r = {0};
    r.cache = &cache;
    r.rounds = 128;
    assert(pthread_barrier_init(&r.begin, NULL, 3) == 0);
    assert(pthread_barrier_init(&r.finish, NULL, 3) == 0);
    pthread_t a, b;
    assert(pthread_create(&a, NULL, shared_cache_free_worker, &r) == 0);
    assert(pthread_create(&b, NULL, shared_cache_init_worker, &r) == 0);
    for (int i=0; i<r.rounds; ++i) {
        int x=pthread_barrier_wait(&r.begin);
        assert(x==0 || x==PTHREAD_BARRIER_SERIAL_THREAD);
        x=pthread_barrier_wait(&r.finish);
        assert(x==0 || x==PTHREAD_BARRIER_SERIAL_THREAD);
        bool live = rudy_bitnet_kv_cache_is_live(&cache);
        assert(rudy_bitnet_get_process_kv_active_cache_count() == (live ? 1 : 0));
        assert(rudy_bitnet_get_process_kv_allocated_bytes() ==
               (live ? 16 * RUDY_BITNET_KV_BYTES_PER_TOKEN : 0));
        if (!live) assert(rudy_bitnet_kv_cache_init(&cache, 16));
    }
    assert(pthread_join(a, NULL) == 0);
    assert(pthread_join(b, NULL) == 0);
    assert(pthread_barrier_destroy(&r.begin) == 0);
    assert(pthread_barrier_destroy(&r.finish) == 0);
    assert(rudy_bitnet_kv_cache_free_checked(&cache));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
}


typedef struct {
    pthread_barrier_t gate;
    const RudyBitNetModel* model;
} ModelGuardRace;

static void* model_guard_worker(void* opaque) {
    ModelGuardRace* r = (ModelGuardRace*)opaque;
    assert(rudy_bitnet_model_borrow(r->model));
    int rc = pthread_barrier_wait(&r->gate);
    assert(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
    rc = pthread_barrier_wait(&r->gate);
    assert(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
    rudy_bitnet_model_unborrow(r->model);
    return NULL;
}

static void test_actual_gguf_model_borrow(void) {
    const char* file = "models/ggml-model-i2_s.gguf";
    FILE* check = fopen(file, "rb");
    if (!check) {
        puts("REAL GGUF: SKIPPED (model file unavailable)");
        return;
    }
    fclose(check);
    RudyBitNetModel* model = rudy_bitnet_model_create();
    assert(model);
    assert(rudy_bitnet_model_load(file, model));
    assert(rudy_bitnet_model_is_live(model));
    ModelGuardRace race = {0};
    race.model = model;
    assert(pthread_barrier_init(&race.gate, NULL, 2) == 0);
    pthread_t thread;
    assert(pthread_create(&thread, NULL, model_guard_worker, &race) == 0);
    int rc = pthread_barrier_wait(&race.gate);
    assert(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
    assert(!rudy_bitnet_model_destroy_checked(model));
    assert(!rudy_bitnet_model_free_checked(model));
    assert(!rudy_bitnet_model_reload(file, model));
    rc = pthread_barrier_wait(&race.gate);
    assert(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
    assert(pthread_join(thread, NULL) == 0);
    assert(pthread_barrier_destroy(&race.gate) == 0);
    assert(rudy_bitnet_model_free_checked(model));
    assert(rudy_bitnet_model_destroy_checked(model));

    // Simulate a caller-owned stack model; repeated load and free must
    // preserve mapping ownership without invalid registry records.
    RudyBitNetModel stack_model = {0};
    assert(rudy_bitnet_model_load(file, &stack_model));
    assert(rudy_bitnet_model_reload(file, &stack_model));
    assert(rudy_bitnet_model_free_checked(&stack_model));
    puts("REAL GGUF MODEL OWNERSHIP: PASS");
}

int main(void) {
    test_basic_lifetime();
    test_registry_growth_allocation_failure();
    test_fail_closed_model();
    test_shared_cache_teardown_init_race();
    test_actual_gguf_model_borrow();

    pthread_barrier_t barrier;
    assert(pthread_barrier_init(&barrier, NULL, THREADS) == 0);
    pthread_t th[THREADS];
    WorkerArgs args[THREADS];
    assert(rudy_bitnet_set_process_kv_quota_bytes(16 * 1024 * 1024));
    for (int i = 0; i < THREADS; ++i) {
        args[i].gate = &barrier;
        args[i].index = i;
        args[i].failures = 0;
        assert(pthread_create(&th[i], NULL, multi_cache_worker, &args[i]) == 0);
    }
    for (int i = 0; i < THREADS; ++i) {
        assert(pthread_join(th[i], NULL) == 0);
    }
    assert(pthread_barrier_destroy(&barrier) == 0);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_reset_process_kv_accounting());
    puts("R4.3 SANITIZER LIFECYCLE HARNESS: PASS");
    return 0;
}

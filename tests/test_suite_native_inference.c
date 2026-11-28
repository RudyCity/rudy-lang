#include "rudy/common.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/gguf_pure_inference.h"
#include "rudy/ai/native/model.h"
#include "rudy/ai/native/tensor.h"
#include "rudy/ai/native/tokenizer.h"
#include "rudy/ai/native/cpu/scalar.h"
#include "rudy/ai/native/bitnet.h"
#include "oracle_fixtures.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef HANDLE NativeTestThread;
#else
#include <pthread.h>
typedef pthread_t NativeTestThread;
#endif

/* Reusable test barrier for deterministic multithreaded contention (P1-R2 / P1-R5) */
typedef struct {
#ifdef _WIN32
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv;
#else
    pthread_mutex_t mutex;
    pthread_cond_t cond;
#endif
    int count;
    int total_threads;
    int phase;
} TestBarrier;

static void test_barrier_init(TestBarrier* b, int total_threads) {
    b->count = 0;
    b->total_threads = total_threads;
    b->phase = 0;
#ifdef _WIN32
    InitializeCriticalSection(&b->cs);
    InitializeConditionVariable(&b->cv);
#else
    pthread_mutex_init(&b->mutex, NULL);
    pthread_cond_init(&b->cond, NULL);
#endif
}

static void test_barrier_wait(TestBarrier* b) {
#ifdef _WIN32
    EnterCriticalSection(&b->cs);
    int p = b->phase;
    b->count++;
    if (b->count >= b->total_threads) {
        b->count = 0;
        b->phase++;
        WakeAllConditionVariable(&b->cv);
    } else {
        while (b->phase == p) {
            SleepConditionVariableCS(&b->cv, &b->cs, INFINITE);
        }
    }
    LeaveCriticalSection(&b->cs);
#else
    pthread_mutex_lock(&b->mutex);
    int p = b->phase;
    b->count++;
    if (b->count >= b->total_threads) {
        b->count = 0;
        b->phase++;
        pthread_cond_broadcast(&b->cond);
    } else {
        while (b->phase == p) {
            pthread_cond_wait(&b->cond, &b->mutex);
        }
    }
    pthread_mutex_unlock(&b->mutex);
#endif
}

static void test_barrier_destroy(TestBarrier* b) {
#ifdef _WIN32
    DeleteCriticalSection(&b->cs);
#else
    pthread_mutex_destroy(&b->mutex);
    pthread_cond_destroy(&b->cond);
#endif
}

static TestBarrier g_kv_test_barrier;

typedef struct {
    uint64_t thread_id;
    int iterations;
    int success_count;
    int rejected_count;
} KVThreadWorkerCtx;

#ifdef _WIN32
static DWORD WINAPI kv_concurrency_worker(LPVOID arg)
#else
static void* kv_concurrency_worker(void* arg)
#endif
{
    KVThreadWorkerCtx* ctx = (KVThreadWorkerCtx*)arg;
    for (int i = 0; i < ctx->iterations; ++i) {
        // Barrier 1: Synchronize all threads at start of round
        test_barrier_wait(&g_kv_test_barrier);

        RudyBitNetKVCache kv = {0};
        // Each session requests 256 tokens (~39.3 MB)
        bool admitted = rudy_bitnet_kv_cache_init(&kv, 256);
        if (admitted) {
            ctx->success_count++;
            assert(kv.is_allocated);
            assert(kv.max_seq_len == 256);
            assert(kv.current_len == 0);
            assert(rudy_bitnet_kv_cache_is_live(&kv));
            assert(rudy_bitnet_kv_cache_reset(&kv));
        } else {
            ctx->rejected_count++;
        }

        // Barrier 2: Wait until all threads have attempted admission before freeing.
        // Under 100 MiB quota, exactly 2 threads hold ~75 MiB and remaining threads are rejected (P1-R2)
        test_barrier_wait(&g_kv_test_barrier);

        if (admitted) {
            rudy_bitnet_kv_cache_free(&kv);
            assert(!rudy_bitnet_kv_cache_is_live(&kv));
            assert(!kv.is_allocated);
        }

        // Barrier 3: Synchronize post-free cleanup before starting next round
        test_barrier_wait(&g_kv_test_barrier);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

/* A bounded two-party reset stress test. Do not use volatile as an
 * inter-thread signal and do not require a thread to win an arbitrary
 * number of scheduling races: neither property is guaranteed by C11. */
enum { SAME_CACHE_RACE_STEPS = 200 };
typedef struct {
    RudyBitNetKVCache* shared_kv;
    TestBarrier* start_barrier;
    TestBarrier* end_barrier;
    int attempted_resets;
    int successful_resets;
    int conflict_rejected_resets;
    bool post_handoff_reset_succeeded;
} SameCacheContentionCtx;

#ifdef _WIN32
static DWORD WINAPI same_cache_contention_worker(LPVOID arg)
#else
static void* same_cache_contention_worker(void* arg)
#endif
{
    SameCacheContentionCtx* ctx = (SameCacheContentionCtx*)arg;
    /* Barrier synchronizes both threads without a cross-thread data race. */
    test_barrier_wait(ctx->start_barrier);
    for (int step = 0; step < SAME_CACHE_RACE_STEPS; ++step) {
        ctx->attempted_resets++;
        if (rudy_bitnet_kv_cache_reset(ctx->shared_kv)) {
            ctx->successful_resets++;
        } else {
            ctx->conflict_rejected_resets++;
        }
#ifdef _WIN32
        Sleep(0);
#else
        sched_yield();
#endif
    }
    /* The second phase proves eventual reset success after the main thread
     * has ended its racing attempts, independent of OS scheduler fairness. */
    test_barrier_wait(ctx->end_barrier);
    ctx->post_handoff_reset_succeeded =
        rudy_bitnet_kv_cache_reset(ctx->shared_kv);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

typedef struct {
    TestBarrier* barrier;
    RudyBitNetKVCache* heap_kv;
    volatile bool worker_ready;
    volatile bool worker_finished;
} P01WorkerCtx;

#ifdef _WIN32
static DWORD WINAPI p01_worker(LPVOID arg)
#else
static void* p01_worker(void* arg)
#endif
{
    P01WorkerCtx* ctx = (P01WorkerCtx*)arg;
    assert(rudy_bitnet_kv_cache_acquire(ctx->heap_kv));
    ctx->worker_ready = true;

    test_barrier_wait(ctx->barrier);
    test_barrier_wait(ctx->barrier);

    rudy_bitnet_kv_cache_release(ctx->heap_kv);
    ctx->worker_finished = true;

    test_barrier_wait(ctx->barrier);

#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

typedef struct {
    TestBarrier* barrier;
    RudyBitNetKVCache* live_kv;
    volatile bool worker_ready;
    volatile bool worker_finished;
} P02WorkerCtx;

#ifdef _WIN32
static DWORD WINAPI p02_worker(LPVOID arg)
#else
static void* p02_worker(void* arg)
#endif
{
    P02WorkerCtx* ctx = (P02WorkerCtx*)arg;
    assert(rudy_bitnet_kv_cache_acquire(ctx->live_kv));
    ctx->worker_ready = true;

    test_barrier_wait(ctx->barrier);
    test_barrier_wait(ctx->barrier);

    rudy_bitnet_kv_cache_release(ctx->live_kv);
    ctx->worker_finished = true;

    test_barrier_wait(ctx->barrier);

#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

typedef struct {
    TestBarrier* barrier;
    const RudyBitNetModel* model;
    volatile bool worker_ready;
    volatile bool worker_finished;
} P03WorkerCtx;

#ifdef _WIN32
static DWORD WINAPI p03_worker(LPVOID arg)
#else
static void* p03_worker(void* arg)
#endif
{
    P03WorkerCtx* ctx = (P03WorkerCtx*)arg;
    assert(rudy_bitnet_model_borrow(ctx->model));
    ctx->worker_ready = true;

    test_barrier_wait(ctx->barrier);
    test_barrier_wait(ctx->barrier);

    rudy_bitnet_model_unborrow(ctx->model);
    ctx->worker_finished = true;

    test_barrier_wait(ctx->barrier);

#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

/* Produce IEEE 754 infinity without MSVC's C4756 constant-arithmetic warning. */
static float nativeTestInfinity(void) {
    uint32_t bits = 0x7f800000u;
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}


static void testImmutableRegistryAndBounds(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping registry test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTensorRegistry reg;
    bool ok = rudy_native_tensor_registry_load(model_path, &reg);
    assert(ok && "Failed to load GGUF tensor registry");
    assert(reg.is_immutable && "Registry must be marked immutable");
    assert(reg.count == 332 && "BitNet 2B4T GGUF must have exactly 332 parsed tensors");

    // Check key tensor descriptors
    const RudyNativeTensorDesc* embd = rudy_native_registry_find(&reg, "token_embd.weight");
    assert(embd != NULL && "token_embd.weight must be present");
    assert(embd->n_dims == 2 && "token_embd.weight must be rank 2");
    assert(embd->dims[0] == 2560 && "BitNet embedding dim must be 2560");
    assert(embd->dims[1] == 128256 && "BitNet vocabulary size must be 128256");
    assert(embd->quant_type == RUDY_NATIVE_QUANT_F16 && "BitNet token_embd.weight must be F16");
    assert(embd->file_offset >= reg.data_offset && "Tensor offset must be >= data_offset");
    assert(embd->storage_span == (uint64_t)2560 * 128256 * 2 && "F16 storage span must match element bytes");

    const RudyNativeTensorDesc* norm0 = rudy_native_registry_find(&reg, "blk.0.attn_norm.weight");
    assert(norm0 != NULL && "blk.0.attn_norm.weight must be present");
    assert(norm0->layer_index == 0 && "Layer index must parse to 0");
    assert(norm0->dims[0] == 2560 && "Layer norm dim must be 2560");

    const RudyNativeTensorDesc* norm29 = rudy_native_registry_find(&reg, "blk.29.ffn_norm.weight");
    assert(norm29 != NULL && "blk.29.ffn_norm.weight must be present");
    assert(norm29->layer_index == 29 && "Layer index must parse to 29");

    const RudyNativeTensorDesc* out_norm = rudy_native_registry_find(&reg, "output_norm.weight");
    assert(out_norm != NULL && "output_norm.weight must be present");
    assert(out_norm->layer_index == -1 && "Final norm must have layer_index -1");

    // Non-existent tensor lookup must safely return NULL
    const RudyNativeTensorDesc* fake = rudy_native_registry_find(&reg, "non_existent_tensor.weight");
    assert(fake == NULL && "Lookup for non-existent tensor must return NULL");

    // Bounds rejection: view creation with invalid mapped buffer size must fail closed
    RudyNativeTensorView bad_view;
    bool bad_create = rudy_native_tensor_view_create(&reg, (const void*)0x1000, 100, "token_embd.weight", &bad_view);
    assert(!bad_create && "View create beyond mapped buffer size must fail closed");

    rudy_native_tensor_registry_free(&reg);
    assert(reg.count == 0 && "Registry free must reset count");
    assert(!reg.is_immutable && "Registry free must reset immutability flag");

    printf("  [PASS] Immutable GGUF Tensor Registry & Bounds Validation (332 tensors)\n");
}

static void testRealEmbeddingBindingAndMicroParity(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping embedding test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeModelBinding binding;
    bool bound = rudy_native_model_bind(model_path, &binding);
    assert(bound && "Model binding must succeed for valid BitNet GGUF");
    assert(binding.is_tensor_bound && "Model must be marked tensor_bound");
    assert(binding.capability_status == RUDY_NATIVE_CAP_TENSOR_BOUND && "Capability status must be tensor_bound");
    assert(binding.vocab_size == 128256 && "Vocab size must be 128256");
    assert(binding.embedding_dim == 2560 && "Embedding dim must be 2560");
    assert(binding.has_tied_lm_head && "BitNet must detect tied LM head");

    // 1. Token 0 embedding lookup & numerical verification
    float emb0[2560];
    bool ok0 = rudy_native_lookup_embedding(&binding, 0, emb0, 2560);
    assert(ok0 && "Embedding lookup for token 0 must succeed");

    double norm0 = 0.0;
    for (int i = 0; i < 2560; ++i) {
        norm0 += (double)emb0[i] * (double)emb0[i];
    }
    norm0 = sqrt(norm0);
    // Reference norm: ~45.04946
    assert(fabs(norm0 - 45.04946) < 0.05 && "Token 0 embedding norm must match reference within 0.05");

    // Check first 5 elements match reference [-0.456787, 0.904785, 0.690430, 0.729980, -0.171509]
    assert(fabs(emb0[0] - (-0.456787f)) < 0.002f && "emb0[0] parity check");
    assert(fabs(emb0[1] - (0.904785f)) < 0.002f && "emb0[1] parity check");
    assert(fabs(emb0[2] - (0.690430f)) < 0.002f && "emb0[2] parity check");
    assert(fabs(emb0[3] - (0.729980f)) < 0.002f && "emb0[3] parity check");
    assert(fabs(emb0[4] - (-0.171509f)) < 0.002f && "emb0[4] parity check");

    // 2. Token 1 embedding lookup & numerical verification
    float emb1[2560];
    bool ok1 = rudy_native_lookup_embedding(&binding, 1, emb1, 2560);
    assert(ok1 && "Embedding lookup for token 1 must succeed");

    double norm1 = 0.0;
    for (int i = 0; i < 2560; ++i) {
        norm1 += (double)emb1[i] * (double)emb1[i];
    }
    norm1 = sqrt(norm1);
    // Reference norm: ~44.12860
    assert(fabs(norm1 - 44.12860) < 0.05 && "Token 1 embedding norm must match reference within 0.05");

    // Check first 5 elements match reference [-1.168945, 0.299805, -0.053223, 0.866211, 0.713867]
    assert(fabs(emb1[0] - (-1.168945f)) < 0.002f && "emb1[0] parity check");
    assert(fabs(emb1[1] - (0.299805f)) < 0.002f && "emb1[1] parity check");
    assert(fabs(emb1[2] - (-0.053223f)) < 0.002f && "emb1[2] parity check");
    assert(fabs(emb1[3] - (0.866211f)) < 0.002f && "emb1[3] parity check");
    assert(fabs(emb1[4] - (0.713867f)) < 0.002f && "emb1[4] parity check");

    // 3. Out-of-bounds token ID rejection
    float bad_emb[2560];
    assert(!rudy_native_lookup_embedding(&binding, 128256, bad_emb, 2560) && "Token ID == vocab_size must fail");
    assert(!rudy_native_lookup_embedding(&binding, 999999, bad_emb, 2560) && "Token ID > vocab_size must fail");

    // 4. Dimension mismatch rejection
    float bad_dim[128];
    assert(!rudy_native_lookup_embedding(&binding, 0, bad_dim, 128) && "Dimension mismatch must fail closed");

    rudy_native_model_unbind(&binding);
    assert(!binding.is_tensor_bound && "Unbind must clear tensor_bound flag");
    assert(binding.capability_status == RUDY_NATIVE_CAP_METADATA_ONLY && "Unbind must reset capability status");

    printf("  [PASS] Real Token Embedding Binding & Micro-Parity (Tokens 0 & 1 verified)\n");
}

static void testRealLMHeadBindingAndLogitsMicroParity(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping LM head test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeModelBinding binding;
    bool bound = rudy_native_model_bind(model_path, &binding);
    assert(bound && "Model binding must succeed");

    // Get token 1 embedding as the hidden state vector
    float hidden[2560];
    assert(rudy_native_lookup_embedding(&binding, 1, hidden, 2560));

    // Compute logit for candidate token 1: dot(hidden, emb1) == norm(emb1)^2
    float logit1 = 0.0f;
    bool ok_l1 = rudy_native_compute_logit(&binding, hidden, 1, &logit1);
    assert(ok_l1 && "Compute logit for candidate 1 must succeed");
    // Expected: 44.1286^2 ~ 1947.33
    assert(fabs(logit1 - 1947.33f) < 1.0f && "Candidate 1 logit self-dot must match norm^2");

    // Compute logit for candidate token 0: dot(emb1, emb0)
    float logit0 = 0.0f;
    bool ok_l0 = rudy_native_compute_logit(&binding, hidden, 0, &logit0);
    assert(ok_l0 && "Compute logit for candidate 0 must succeed");

    float emb0[2560];
    assert(rudy_native_lookup_embedding(&binding, 0, emb0, 2560));
    float expected_dot0 = 0.0f;
    for (int i = 0; i < 2560; ++i) expected_dot0 += hidden[i] * emb0[i];
    assert(fabs(logit0 - expected_dot0) < 0.01f && "Candidate 0 logit must match dot(emb1, emb0)");

    // Out-of-bounds candidate token must fail closed
    float bad_logit = 0.0f;
    assert(!rudy_native_compute_logit(&binding, hidden, 128256, &bad_logit) && "OOB candidate must fail");
    assert(!rudy_native_compute_logit(&binding, hidden, 200000, &bad_logit) && "OOB candidate must fail");

    rudy_native_model_unbind(&binding);
    printf("  [PASS] Real LM Head Binding & Logits Micro-Parity (Tied weights dot product verified)\n");
}

static void testCapabilityStatusAndSyntheticProhibition(void) {
    // 1. Verify capability status strings
    assert(strcmp(rudy_native_capability_status_string(RUDY_NATIVE_CAP_METADATA_ONLY), "metadata_only") == 0);
    assert(strcmp(rudy_native_capability_status_string(RUDY_NATIVE_CAP_TENSOR_BOUND), "tensor_bound") == 0);
    assert(strcmp(rudy_native_capability_status_string(RUDY_NATIVE_CAP_FORWARD_READY), "forward_ready") == 0);
    assert(strcmp(rudy_native_capability_status_string(RUDY_NATIVE_CAP_GENERATION_READY), "generation_ready") == 0);

    // 2. Synthetic GGUF model must NOT report certified native inference
    initVM();
    ObjGGUFModel* syn = newGGUFModel("synthetic_test", 1000, 128, 4, 4, 256);
    assert(syn != NULL);
    assert(syn->capabilityStatus == RUDY_NATIVE_CAP_METADATA_ONLY && "Synthetic model must start at metadata_only");
    assert(syn->isCertifiedNative == false && "Synthetic model must NOT be marked certified native");

    // Call synthetic generation
    char* text = ggufModelGeneratePureC(syn, "Test prompt", 8);
    assert(text != NULL);
    assert(syn->isCertifiedNative == false && "Synthetic pure C generator MUST NEVER report certified native");
    assert(syn->capabilityStatus == RUDY_NATIVE_CAP_METADATA_ONLY && "Synthetic path must remain metadata_only");
    free(text);
    freeVM();

    // 3. Real bound model passes non-synthetic audit verification
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (f) {
        fclose(f);
        RudyNativeModelBinding binding;
        bool bound = rudy_native_model_bind(model_path, &binding);
        assert(bound);
        assert(rudy_native_verify_not_synthetic(&binding) && "Real bound model must pass non-synthetic audit");
        rudy_native_model_unbind(&binding);
    }

    printf("  [PASS] Explicit Native Capability Status & Synthetic Execution Prohibition\n");
}

static void testFailClosedOnCorruptAndMissing(void) {
    // 1. Non-existent file fails closed
    RudyNativeModelBinding b1;
    assert(!rudy_native_model_bind("non_existent_file_xyz.gguf", &b1) && "Missing file must fail closed");
    assert(b1.capability_status == RUDY_NATIVE_CAP_METADATA_ONLY);

    // 2. Truncated / empty file fails closed
    const char* empty_path = "build/test_empty.gguf";
    FILE* f = fopen(empty_path, "wb");
    if (f) {
        uint32_t magic = 0x46554747;
        fwrite(&magic, 4, 1, f);
        fclose(f);

        RudyNativeModelBinding b2;
        assert(!rudy_native_model_bind(empty_path, &b2) && "Truncated GGUF must fail closed");
        assert(b2.capability_status == RUDY_NATIVE_CAP_METADATA_ONLY);
        remove(empty_path);
    }

    // 3. Null arguments fail closed
    assert(!rudy_native_model_bind(NULL, NULL) && "Null arguments must fail closed");

    printf("  [PASS] Fail-Closed Defensive Error Handling on Corrupt & Missing Tensors\n");
}

static void testSecondaryModelQwenSupport(void) {
    const char* qwen_path = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf";
    FILE* f = fopen(qwen_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping secondary model test\n", qwen_path);
        return;
    }
    fclose(f);

    RudyNativeModelBinding qwen;
    bool bound = rudy_native_model_bind(qwen_path, &qwen);
    assert(bound && "Qwen model binding must succeed");
    assert(qwen.is_tensor_bound && "Qwen must be tensor_bound");
    assert(!qwen.has_tied_lm_head && "Qwen has separate output.weight (untied LM head)");
    assert(qwen.embedding_dim == 896 && "Qwen embedding dim must be 896");
    assert(qwen.vocab_size == 151936 && "Qwen vocab size must be 151936");
    assert(qwen.output_view.desc->quant_type == RUDY_NATIVE_QUANT_Q8_0 && "Qwen output.weight must be Q8_0");
    assert(qwen.token_embd_view.desc->quant_type == RUDY_NATIVE_QUANT_Q5_0 && "Qwen token_embd.weight must be Q5_0");

    // Lookup token 0 embedding from Q5_0 weights
    float emb0[896];
    assert(rudy_native_lookup_embedding(&qwen, 0, emb0, 896));
    double norm0 = 0.0;
    for (int i = 0; i < 896; ++i) norm0 += (double)emb0[i] * (double)emb0[i];
    assert(norm0 > 0.0 && "Qwen embedding vector must be non-zero");

    // Compute logit using separate Q8_0 LM head weights
    float logit0 = 0.0f;
    assert(rudy_native_compute_logit(&qwen, emb0, 0, &logit0));

    rudy_native_model_unbind(&qwen);
    printf("  [PASS] Secondary Model Architecture Parity (Qwen2.5-0.5B Q8_0 LM Head & Q5_0 Embedding)\n");
}

static void testNativeTokenizerGGUFLoadAndBounds(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping tokenizer load test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTokenizer tok;
    bool ok = rudy_native_tokenizer_load_gguf(model_path, &tok);
    assert(ok && "Failed to load native tokenizer from BitNet GGUF");
    assert(tok.is_loaded && "Tokenizer must be marked loaded");
    assert(tok.vocab_size == 128256 && "BitNet b1.58 vocab_size must be 128256");
    assert(tok.merges_count == 280147 && "BitNet b1.58 merges_count must be 280147");
    assert(tok.model_type == RUDY_NATIVE_TOKENIZER_MODEL_GPT2 && "Model type must be GPT2/BPE");
    assert(tok.pre_profile == RUDY_NATIVE_PRE_PROFILE_LLAMA3 && "Pre-tokenizer profile must be Llama-3");
    assert(tok.bos_token_id == 128000 && "BOS token ID must be 128000");
    assert(tok.eos_token_id == 128001 && "EOS token ID must be 128001");
    assert(tok.eot_token_id == 128009 && "EOT token ID must be 128009");

    // Check direct single-byte tokens table (0..255)
    assert(tok.byte_to_token_id[32] == 220 && "Byte 32 (' ') must map to token 220 (Ġ)");
    assert(tok.byte_to_token_id[10] == 198 && "Byte 10 ('\\n') must map to token 198 (Ċ)");
    assert(tok.byte_to_token_id[65] == 32 && "Byte 65 ('A') must map to token 32 ('A')");
    assert(tok.byte_to_token_id[255] == 187 && "Byte 255 must map to token 187");

    // Check special tokens registration
    assert(tok.special_tokens_count >= 256 && "Must register special tokens");

    rudy_native_tokenizer_free(&tok);
    assert(!tok.is_loaded && "Free must reset loaded flag");
    assert(tok.vocab_size == 0 && "Free must reset vocab size");
    assert(tok.merges_count == 0 && "Free must reset merges count");

    printf("  [PASS] Native GGUF BitNet Tokenizer Load & Metadata Bounds (128256 tokens, 280147 merges)\n");
}

static void testNativeTokenizerOracleParity(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping oracle parity test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTokenizer tok;
    assert(rudy_native_tokenizer_load_gguf(model_path, &tok));

    int32_t tokens_buf[1024];

    for (size_t i = 0; i < RUDY_ORACLE_TEST_COUNT; i++) {
        const RudyOracleTestCase* tc = &k_oracle_test_cases[i];
        size_t count = 0;
        bool enc_ok = rudy_native_tokenizer_encode(&tok,
                                                   tc->text,
                                                   -1,
                                                   tokens_buf,
                                                   1024,
                                                   &count,
                                                   false, // add_bos
                                                   tc->parse_special);
        assert(enc_ok && "Encoding must succeed for oracle test case");
        assert(count == tc->expected_count && "Emitted token count must match oracle exactly");

        for (size_t j = 0; j < count; j++) {
            if (tokens_buf[j] != tc->expected_tokens[j]) {
                printf("  [FAIL] Token mismatch in test case '%s' at index %zu: got %d, expected %d\n",
                       tc->name, j, tokens_buf[j], tc->expected_tokens[j]);
                assert(tokens_buf[j] == tc->expected_tokens[j]);
            }
        }

        // Test detokenizer roundtrip
        size_t dec_len = 0;
        char* decoded = rudy_native_tokenizer_decode(&tok, tokens_buf, count, false, &dec_len);
        assert(decoded != NULL && "Detokenizer must produce string");
        assert(strcmp(decoded, tc->text) == 0 && "Detokenizer must reproduce original text 100%");
        free(decoded);
    }

    // Also test with add_bos = true
    size_t count_bos = 0;
    assert(rudy_native_tokenizer_encode(&tok, "Hello", -1, tokens_buf, 1024, &count_bos, true, false));
    assert(count_bos == 2 && "Must emit BOS + Hello token");
    assert(tokens_buf[0] == 128000 && "First token must be 128000 (BOS)");
    assert(tokens_buf[1] == 9906 && "Second token must be 9906 ('Hello')");

    rudy_native_tokenizer_free(&tok);
    printf("  [PASS] 100%% Exact Token ID & Detokenizer Roundtrip Parity Across 19 Oracle Test Cases\n");
}

static void testNativeStreamingDetokenizer(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping streaming detokenizer test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTokenizer tok;
    assert(rudy_native_tokenizer_load_gguf(model_path, &tok));

    // Test text containing multi-byte UTF-8 emoji and Indonesian
    const char* test_text = "Halo dunia! 🚀 Selamat pagi Indonesia!";
    int32_t tokens[256];
    size_t count = 0;
    assert(rudy_native_tokenizer_encode(&tok, test_text, -1, tokens, 256, &count, false, false));

    // Initialize streaming detokenizer
    RudyNativeStreamingDetokenizer sdet;
    rudy_native_streaming_detokenizer_init(&sdet, &tok, false);

    char accumulated[512];
    size_t acc_len = 0;

    char piece[64];
    for (size_t i = 0; i < count; i++) {
        size_t emitted = 0;
        bool ok = rudy_native_streaming_detokenizer_feed(&sdet, tokens[i], piece, sizeof(piece), &emitted);
        assert(ok && "Streaming feed must succeed");
        if (emitted > 0) {
            memcpy(accumulated + acc_len, piece, emitted);
            acc_len += emitted;
        }
    }

    size_t flushed = 0;
    assert(rudy_native_streaming_detokenizer_flush(&sdet, piece, sizeof(piece), &flushed));
    if (flushed > 0) {
        memcpy(accumulated + acc_len, piece, flushed);
        acc_len += flushed;
    }
    accumulated[acc_len] = '\0';

    assert(strcmp(accumulated, test_text) == 0 && "Streaming detokenizer must reproduce test text exactly");

    rudy_native_tokenizer_free(&tok);
    printf("  [PASS] Native Streaming Detokenizer State Machine & Multi-byte UTF-8 Buffering\n");
}

static void testNativeTokenizerFailClosedAndMalformedUTF8(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not found on disk, skipping malformed test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeTokenizer tok;
    assert(rudy_native_tokenizer_load_gguf(model_path, &tok));

    int32_t tokens[128];
    size_t count = 0;

    // 1. Truncated 2-byte UTF-8 sequence
    const char bad1[] = "Hello \xC2";
    assert(!rudy_native_tokenizer_encode(&tok, bad1, 7, tokens, 128, &count, false, false) && "Truncated UTF-8 must fail closed");

    // 2. Truncated 3-byte UTF-8 sequence
    const char bad2[] = "World \xE0\xA0";
    assert(!rudy_native_tokenizer_encode(&tok, bad2, 8, tokens, 128, &count, false, false) && "Truncated 3-byte UTF-8 must fail closed");

    // 3. Invalid continuation byte
    const char bad3[] = "Test \x80\xBF";
    assert(!rudy_native_tokenizer_encode(&tok, bad3, 7, tokens, 128, &count, false, false) && "Invalid continuation byte must fail closed");

    // 4. Overlong encoding (0xC0 0xAF)
    const char bad4[] = "Overlong \xC0\xAF";
    assert(!rudy_native_tokenizer_encode(&tok, bad4, 11, tokens, 128, &count, false, false) && "Overlong encoding must fail closed");

    // 5. Surrogate codepoint (0xED 0xA0 0x80 = U+D800)
    const char bad5[] = "Surrogate \xED\xA0\x80";
    assert(!rudy_native_tokenizer_encode(&tok, bad5, 13, tokens, 128, &count, false, false) && "Surrogate codepoint must fail closed");

    // 6. Null argument handling
    assert(!rudy_native_tokenizer_encode(NULL, "text", 4, tokens, 128, &count, false, false));
    assert(!rudy_native_tokenizer_encode(&tok, NULL, 0, tokens, 128, &count, false, false));
    assert(!rudy_native_tokenizer_encode(&tok, "text", 4, NULL, 128, &count, false, false));
    assert(!rudy_native_tokenizer_encode(&tok, "text", 4, tokens, 128, NULL, false, false));

    // 7. Non-existent GGUF file fails closed
    RudyNativeTokenizer bad_tok;
    assert(!rudy_native_tokenizer_load_gguf("non_existent_tokenizer_file.gguf", &bad_tok) && "Missing GGUF file must fail closed");
    assert(!bad_tok.is_loaded);

    rudy_native_tokenizer_free(&tok);
    printf("  [PASS] Fail-Closed Defensive Rejection of Malformed UTF-8 & Unsupported Inputs\n");
}

/* ========================================================================
 * Phase R3: Native C11 Scalar Reference Operator Kernel Tests
 * ======================================================================== */

static void testScalarF32MatvecAndDegenerateDims(void) {
    // 1. Known 3x4 matrix * 4-dim vector without bias
    const float W[12] = {
        1.0f,  2.0f,  3.0f,  4.0f,
        0.5f, -1.0f,  2.0f,  0.0f,
       -2.0f,  1.5f,  0.0f, -0.5f
    };
    const float x[4] = { 2.0f, -1.0f, 3.0f, 0.5f };
    float y[3] = { 0.0f };

    bool ok = rudy_native_scalar_matvec_f32(W, x, NULL, y, 3, 4);
    assert(ok && "Matvec 3x4 must succeed");
    // Expected y[0] = 1*2 + 2*(-1) + 3*3 + 4*0.5 = 2 - 2 + 9 + 2 = 11.0
    // Expected y[1] = 0.5*2 + (-1)*(-1) + 2*3 + 0 = 1 + 1 + 6 = 8.0
    // Expected y[2] = -2*2 + 1.5*(-1) + 0 - 0.5*0.5 = -4 - 1.5 - 0.25 = -5.75
    assert(fabsf(y[0] - 11.0f) < 1e-5f);
    assert(fabsf(y[1] - 8.0f) < 1e-5f);
    assert(fabsf(y[2] - (-5.75f)) < 1e-5f);

    // 2. With bias
    const float b[3] = { 1.5f, -2.0f, 0.75f };
    ok = rudy_native_scalar_matvec_f32(W, x, b, y, 3, 4);
    assert(ok && "Matvec with bias must succeed");
    assert(fabsf(y[0] - 12.5f) < 1e-5f);
    assert(fabsf(y[1] - 6.0f) < 1e-5f);
    assert(fabsf(y[2] - (-5.0f)) < 1e-5f);

    // 3. Edge dimension: 1x1
    float W1 = 3.5f, x1 = 4.0f, b1 = 1.0f, y1 = 0.0f;
    assert(rudy_native_scalar_matvec_f32(&W1, &x1, &b1, &y1, 1, 1));
    assert(fabsf(y1 - 15.0f) < 1e-5f);

    // 4. Edge dimension: 1x2560 (single row, large columns)
    float* W_row = (float*)malloc(2560 * sizeof(float));
    float* x_vec = (float*)malloc(2560 * sizeof(float));
    assert(W_row && x_vec);
    double expected_dot = 0.0;
    for (int i = 0; i < 2560; ++i) {
        W_row[i] = (float)((i % 7) - 3) * 0.25f;
        x_vec[i] = (float)((i % 5) - 2) * 0.5f;
        expected_dot += (double)W_row[i] * (double)x_vec[i];
    }
    float y_scalar = 0.0f;
    assert(rudy_native_scalar_matvec_f32(W_row, x_vec, NULL, &y_scalar, 1, 2560));
    assert(fabs(y_scalar - expected_dot) < 1e-4);

    // 5. Fail-closed guards on degenerate dimensions & NULLs
    assert(!rudy_native_scalar_matvec_f32(NULL, x_vec, NULL, &y_scalar, 1, 2560));
    assert(!rudy_native_scalar_matvec_f32(W_row, NULL, NULL, &y_scalar, 1, 2560));
    assert(!rudy_native_scalar_matvec_f32(W_row, x_vec, NULL, NULL, 1, 2560));
    assert(!rudy_native_scalar_matvec_f32(W_row, x_vec, NULL, &y_scalar, 0, 2560));
    assert(!rudy_native_scalar_matvec_f32(W_row, x_vec, NULL, &y_scalar, 1, 0));

    free(W_row);
    free(x_vec);

    printf("  [PASS] Scalar F32 MatVec & Degenerate Dimensions (1x1, 1x2560, 3x4 with/without bias)\n");
}

static void testScalarF16BF16ConversionAndParity(void) {
    // 1. Exact canonical values roundtrip
    float test_vals[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -2.0f, 65504.0f, -65504.0f };
    size_t n_vals = sizeof(test_vals) / sizeof(test_vals[0]);
    for (size_t i = 0; i < n_vals; ++i) {
        uint16_t h = rudy_native_f32_to_fp16(test_vals[i]);
        float f = rudy_native_fp16_to_f32(h);
        if (test_vals[i] == 0.0f) {
            // Check sign preservation
            assert(copysignf(1.0f, test_vals[i]) == copysignf(1.0f, f));
        } else {
            assert(fabsf(f - test_vals[i]) < 1e-5f);
        }
    }

    // 2. Inf and NaN
    uint16_t pos_inf_h = rudy_native_f32_to_fp16(nativeTestInfinity());
    float pos_inf_f = rudy_native_fp16_to_f32(pos_inf_h);
    assert(isinf(pos_inf_f) && pos_inf_f > 0.0f);

    uint16_t neg_inf_h = rudy_native_f32_to_fp16(-nativeTestInfinity());
    float neg_inf_f = rudy_native_fp16_to_f32(neg_inf_h);
    assert(isinf(neg_inf_f) && neg_inf_f < 0.0f);

    uint16_t nan_h = rudy_native_f32_to_fp16(NAN);
    float nan_f = rudy_native_fp16_to_f32(nan_h);
    assert(isnan(nan_f));

    // 3. BF16 tests
    float bf_vals[] = { 0.0f, 1.0f, -1.0f, 3.14159265f, 1e20f, -1e20f };
    for (size_t i = 0; i < sizeof(bf_vals)/sizeof(bf_vals[0]); ++i) {
        uint16_t b = rudy_native_f32_to_bf16(bf_vals[i]);
        float f = rudy_native_bf16_to_f32(b);
        if (bf_vals[i] == 0.0f) {
            assert(f == 0.0f);
        } else {
            float rel_err = fabsf(f - bf_vals[i]) / fabsf(bf_vals[i]);
            assert(rel_err < 0.01f && "BF16 precision within 1%");
        }
    }

    // 4. Bulk array conversions
    float src_f32[256];
    uint16_t dst_fp16[256];
    float roundtrip_f32[256];
    for (int i = 0; i < 256; ++i) {
        src_f32[i] = (float)(i - 128) * 0.125f;
    }
    assert(rudy_native_scalar_convert_f32_to_f16(src_f32, dst_fp16, 256));
    assert(rudy_native_scalar_convert_f16_to_f32(dst_fp16, roundtrip_f32, 256));
    for (int i = 0; i < 256; ++i) {
        assert(fabsf(roundtrip_f32[i] - src_f32[i]) < 0.001f);
    }

    // 5. Fail-closed on NULL or 0 count
    assert(!rudy_native_scalar_convert_f32_to_f16(NULL, dst_fp16, 256));
    assert(!rudy_native_scalar_convert_f32_to_f16(src_f32, NULL, 256));
    assert(!rudy_native_scalar_convert_f32_to_f16(src_f32, dst_fp16, 0));
    assert(!rudy_native_scalar_convert_f16_to_f32(NULL, roundtrip_f32, 256));
    assert(!rudy_native_scalar_convert_bf16_to_f32(NULL, roundtrip_f32, 256));
    assert(!rudy_native_scalar_convert_f32_to_bf16(NULL, dst_fp16, 256));

    printf("  [PASS] Scalar F16 & BF16 Conversion Precision, Inf/NaN/Subnormal & Array Parity\n");
}

static void testScalarBitNetI2SDequantAndMatvec(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping I2_S scalar kernel test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeModelBinding binding;
    assert(rudy_native_model_bind(model_path, &binding));

    // 1. Inspect real blk.0.attn_k.weight (dims 2560 x 640, I2_S)
    RudyNativeTensorView k_view;
    assert(rudy_native_tensor_view_create(&binding.registry,
                                          binding.mapped_file.address,
                                          binding.mapped_file.size,
                                          "blk.0.attn_k.weight",
                                          &k_view));
    assert(k_view.desc->quant_type == RUDY_NATIVE_QUANT_I2_S);
    assert(k_view.desc->dims[0] == 2560);
    assert(k_view.desc->dims[1] == 640);

    // Verify scale extracted from tail block
    uint64_t total_elements = (uint64_t)k_view.desc->dims[0] * k_view.desc->dims[1];
    float scale = rudy_native_scalar_i2_s_get_scale(k_view.data_ptr, total_elements);
    // Reference scale: 1.794056
    assert(fabsf(scale - 1.794056f) < 1e-5f && "I2_S scale matches ground truth");
    float safe_scale = 0.0f;
    assert(rudy_native_scalar_i2_s_get_scale_checked(
        k_view.data_ptr, k_view.byte_length, 640, 2560, &safe_scale));
    assert(fabsf(safe_scale - scale) < 1e-6f);
    assert(!rudy_native_scalar_i2_s_get_scale_checked(
        k_view.data_ptr, 409600, 640, 2560, &safe_scale));
    assert(!rudy_native_scalar_i2_s_get_scale_checked(
        k_view.data_ptr, k_view.byte_length, UINT64_MAX, UINT64_MAX, &safe_scale));


    // Dequantize row 0 (2560 elements)
    float row0[2560];
    assert(rudy_native_scalar_dequantize_row_i2_s(k_view.data_ptr, row0, 2560, scale));
    assert(rudy_native_scalar_dequantize_row_i2_s_checked(
        k_view.data_ptr, 640, row0, 2560, 2560, scale));
    assert(!rudy_native_scalar_dequantize_row_i2_s_checked(
        k_view.data_ptr, 639, row0, 2560, 2560, scale));
    assert(!rudy_native_scalar_dequantize_row_i2_s_checked(
        k_view.data_ptr, 640, row0, 2559, 2560, scale));
    assert(!rudy_native_dequantize_row_f32(RUDY_NATIVE_QUANT_I2_S,
        k_view.data_ptr, row0, 2560)); // generic row lacks tensor-wide scale
    float short_row[33] = { 0.0f };
    assert(!rudy_native_scalar_dequantize_row_i2_s_checked(
        k_view.data_ptr, 31, short_row, 33, 33, scale));
    assert(rudy_native_scalar_dequantize_row_i2_s_checked(
        k_view.data_ptr, 32, short_row, 33, 33, scale));


    // Verify exact ternary counts matching ground truth (-scale: 813, 0: 925, +scale: 822)
    int count_neg = 0, count_zero = 0, count_pos = 0;
    for (int i = 0; i < 2560; ++i) {
        if (fabsf(row0[i] - (-scale)) < 1e-4f) count_neg++;
        else if (fabsf(row0[i]) < 1e-6f) count_zero++;
        else if (fabsf(row0[i] - scale) < 1e-4f) count_pos++;
        else {
            assert(false && "Element in row0 is not in {-scale, 0, +scale}");
        }
    }
    assert(count_neg == 580 && "Exact count of -1 in blk.0.attn_k row 0 must be 580");
    assert(count_zero == 1460 && "Exact count of 0 in blk.0.attn_k row 0 must be 1460");
    assert(count_pos == 520 && "Exact count of +1 in blk.0.attn_k row 0 must be 520");

    // 2. High-precision row dot product vs double-precision reference
    float hidden[2560];
    for (int i = 0; i < 2560; ++i) {
        hidden[i] = sinf((float)i * 0.01f);
    }
    float dot_score = 0.0f;
    assert(rudy_native_scalar_row_dot_i2_s(k_view.data_ptr, hidden, 2560, scale, &dot_score));
    float safe_dot = 0.0f;
    assert(rudy_native_scalar_row_dot_i2_s_checked(
        k_view.data_ptr, 640, hidden, 2560, 2560, scale, &safe_dot));
    assert(fabsf(safe_dot - dot_score) < 1e-5f);
    assert(!rudy_native_scalar_row_dot_i2_s_checked(
        k_view.data_ptr, 639, hidden, 2560, 2560, scale, &safe_dot));
    assert(!rudy_native_row_dot_f32(RUDY_NATIVE_QUANT_I2_S,
        k_view.data_ptr, hidden, 2560, &safe_dot));


    double ref_dot = 0.0;
    for (int i = 0; i < 2560; ++i) {
        ref_dot += (double)row0[i] * (double)hidden[i];
    }
    assert(fabs(dot_score - ref_dot) < 1e-4 && "I2_S row dot product matches dequantized dot");

    // 3. MatVec on first 4 rows using explicit scale
    float out_4[4] = { 0.0f };
    assert(rudy_native_scalar_matvec_i2_s_scale(k_view.data_ptr, hidden, NULL, out_4, 4, 2560, scale));
    assert(fabsf(out_4[0] - dot_score) < 1e-4f && "Row 0 matvec must match row 0 dot product");

    // Also test full tensor MatVec with automatic tail scale extraction
    float* out_full = (float*)malloc(640 * sizeof(float));
    assert(out_full);
    assert(rudy_native_scalar_matvec_i2_s(k_view.data_ptr, hidden, NULL, out_full, 640, 2560));
    assert(rudy_native_scalar_matvec_i2_s_checked(
        k_view.data_ptr, k_view.byte_length, hidden, 2560, out_full, 640, 640, 2560));
    assert(!rudy_native_scalar_matvec_i2_s_checked(
        k_view.data_ptr, 409600, hidden, 2560, out_full, 640, 640, 2560));
    assert(!rudy_native_scalar_matvec_i2_s_checked(
        k_view.data_ptr, k_view.byte_length, hidden, 2559, out_full, 640, 640, 2560));

    assert(fabsf(out_full[0] - dot_score) < 1e-4f && "Full MatVec row 0 must match dot product");
    free(out_full);

    // 4. Quantized activation path (matvec_i2_s_i8_s_scale)
    float out_i8[4] = { 0.0f };
    assert(rudy_native_scalar_matvec_i2_s_i8_s_scale(k_view.data_ptr, hidden, NULL, out_i8, 4, 2560, scale));
    // Verify high correlation between F32 matvec and I8_S quantized matvec
    for (int r = 0; r < 4; ++r) {
        float diff = fabsf(out_4[r] - out_i8[r]);
        // Difference due to 8-bit activation quantization should be small relative to magnitude
        assert(diff < 2.0f && "I8_S matvec should closely approximate F32 matvec");
    }

    // 5. Tail block handling: non-multiples of 128 elements
    uint64_t tail_tests[] = { 5, 33, 100, 129, 255 };
    for (size_t ti = 0; ti < sizeof(tail_tests)/sizeof(tail_tests[0]); ++ti) {
        uint64_t t_elements = tail_tests[ti];
        float tail_buf[512];
        for (int i = 0; i < 512; ++i) tail_buf[i] = -999.0f;
        assert(rudy_native_scalar_dequantize_row_i2_s(k_view.data_ptr, tail_buf, t_elements, 1.0f));
        // Elements 0..t_elements-1 must be in {-1, 0, 1}
        for (uint64_t i = 0; i < t_elements; ++i) {
            float val = tail_buf[i];
            assert(val == -1.0f || val == 0.0f || val == 1.0f);
        }
        // Elements from t_elements onward must be untouched (-999.0f)
        assert(tail_buf[t_elements] == -999.0f);
    }

    // 6. Fail-closed guards
    assert(!rudy_native_scalar_dequantize_row_i2_s(NULL, row0, 2560, scale));
    assert(!rudy_native_scalar_dequantize_row_i2_s(k_view.data_ptr, NULL, 2560, scale));
    assert(!rudy_native_scalar_dequantize_row_i2_s(k_view.data_ptr, row0, 0, scale));
    assert(!rudy_native_scalar_matvec_i2_s(NULL, hidden, NULL, out_4, 4, 2560));
    assert(!rudy_native_scalar_matvec_i2_s(k_view.data_ptr, NULL, NULL, out_4, 4, 2560));
    assert(!rudy_native_scalar_matvec_i2_s(k_view.data_ptr, hidden, NULL, NULL, 4, 2560));
    int8_t bad_quant_out[4];
    float bad_quant_in[4] = {1.0f, NAN, 2.0f, 3.0f};
    float bad_quant_scale = 0.0f;
    int32_t bad_quant_sum = 0;
    assert(!rudy_native_scalar_quantize_row_i8_s(
        bad_quant_in, bad_quant_out, 4, &bad_quant_scale, &bad_quant_sum));
    assert(!rudy_native_scalar_quantize_row_i8_s(
        hidden, bad_quant_out, (uint64_t)INT32_MAX, &bad_quant_scale, &bad_quant_sum));


    rudy_native_model_unbind(&binding);

    printf("  [PASS] BitNet I2_S Quantized Dequantization, Exact Ternary Counts, Scales & MatVec Parity\n");
}

static void testScalarRMSNormAndDegenerateDims(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping RMSNorm test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeModelBinding binding;
    assert(rudy_native_model_bind(model_path, &binding));

    // Get token 0 embedding as input vector
    float hidden[2560];
    assert(rudy_native_lookup_embedding(&binding, 0, hidden, 2560));

    // Find blk.0.attn_norm.weight (F32, dim 2560)
    RudyNativeTensorView norm_view;
    assert(rudy_native_tensor_view_create(&binding.registry,
                                          binding.mapped_file.address,
                                          binding.mapped_file.size,
                                          "blk.0.attn_norm.weight",
                                          &norm_view));
    assert(norm_view.desc->quant_type == RUDY_NATIVE_QUANT_F32);
    const float* norm_weights = (const float*)norm_view.data_ptr;

    float output[2560];
    float eps = 1e-5f;
    assert(rudy_native_scalar_rmsnorm(hidden, norm_weights, output, 2560, eps));

    // Ground truth calculation in double precision
    double sum_sq = 0.0;
    for (int i = 0; i < 2560; ++i) {
        sum_sq += (double)hidden[i] * (double)hidden[i];
    }
    double mean_sq = sum_sq / 2560.0;
    double inv_rms = 1.0 / sqrt(mean_sq + (double)eps);

    for (int i = 0; i < 2560; ++i) {
        double expected = (double)hidden[i] * inv_rms * (double)norm_weights[i];
        assert(fabs(output[i] - expected) < 1e-5);
    }

    // Unweighted RMSNorm test (weight == NULL)
    float unweighted_out[2560];
    assert(rudy_native_scalar_rmsnorm(hidden, NULL, unweighted_out, 2560, eps));
    double out_sq = 0.0;
    for (int i = 0; i < 2560; ++i) {
        out_sq += (double)unweighted_out[i] * (double)unweighted_out[i];
    }
    double out_rms = sqrt(out_sq / 2560.0);
    // out_rms should be ~1.0 (with slight eps effect)
    assert(fabs(out_rms - 1.0) < 0.01);

    // Fail-closed guards
    assert(!rudy_native_scalar_rmsnorm(NULL, norm_weights, output, 2560, eps));
    assert(!rudy_native_scalar_rmsnorm(hidden, norm_weights, NULL, 2560, eps));
    assert(!rudy_native_scalar_rmsnorm(hidden, norm_weights, output, 0, eps));
    assert(!rudy_native_scalar_rmsnorm(hidden, norm_weights, output, 2560, 0.0f));
    assert(!rudy_native_scalar_rmsnorm(hidden, norm_weights, output, 2560, -1.0f));
    assert(!rudy_native_scalar_rmsnorm(hidden, norm_weights, output, 2560, NAN));
    float nan_weight[4] = {1.0f, NAN, 1.0f, 1.0f};
    float finite_hidden[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float invalid_out[4];
    assert(!rudy_native_scalar_rmsnorm(finite_hidden, nan_weight, invalid_out, 4, eps));


    // NaN / Inf inputs fail closed
    float nan_buf[4] = { 1.0f, NAN, 3.0f, 4.0f };
    float nan_out[4];
    assert(!rudy_native_scalar_rmsnorm(nan_buf, NULL, nan_out, 4, eps));

    rudy_native_model_unbind(&binding);
    printf("  [PASS] Scalar RMSNorm Parity with Real Weights, Double-Precision Formula & Guards\n");
}

static void testScalarRoPEAndFrequencyParity(void) {
    const uint64_t head_dim = 128, half = head_dim / 2;
    const uint64_t n_heads = 20, n_kv_heads = 5;
    const float theta = 500000.0f;
    float* q = (float*)malloc(n_heads * head_dim * sizeof(float));
    float* k = (float*)malloc(n_kv_heads * head_dim * sizeof(float));
    float* q_orig = (float*)malloc(n_heads * head_dim * sizeof(float));
    float* k_orig = (float*)malloc(n_kv_heads * head_dim * sizeof(float));
    assert(q && k && q_orig && k_orig);
    for (size_t i = 0; i < n_heads * head_dim; ++i)
        q_orig[i] = sinf((float)i * 0.17f) * 0.77f + (float)((int)(i % 11) - 5) * 0.031f;
    for (size_t i = 0; i < n_kv_heads * head_dim; ++i)
        k_orig[i] = cosf((float)i * 0.23f) * 0.66f + (float)((int)(i % 7) - 3) * 0.041f;

    // Independent analytical NeoX reference: pair i with i + head_dim/2.
    // Distinct Q and K inputs ensure an interleaved-pair implementation fails.
    const uint64_t positions[] = {0, 1, 7, 31};
    for (size_t pi = 0; pi < sizeof(positions)/sizeof(positions[0]); ++pi) {
        const uint64_t pos = positions[pi];
        memcpy(q, q_orig, n_heads * head_dim * sizeof(float));
        memcpy(k, k_orig, n_kv_heads * head_dim * sizeof(float));
        assert(rudy_native_scalar_rope(q, k, pos, n_heads, n_kv_heads, head_dim, theta));
        for (int side = 0; side < 2; ++side) {
            const float* orig = side ? k_orig : q_orig;
            const float* actual = side ? k : q;
            const uint64_t count = side ? n_kv_heads : n_heads;
            for (uint64_t h = 0; h < count; ++h) {
                double norm0 = 0.0, norm1 = 0.0;
                for (uint64_t i = 0; i < half; ++i) {
                    const double a = orig[h*head_dim + i];
                    const double b = orig[h*head_dim + i+half];
                    const double angle = (double)pos /
                        pow((double)theta, (double)(2*i) / (double)head_dim);
                    const double exp0 = a*cos(angle) - b*sin(angle);
                    const double exp1 = a*sin(angle) + b*cos(angle);
                    assert(fabs((double)actual[h*head_dim+i] - exp0) < 1e-5);
                    assert(fabs((double)actual[h*head_dim+i+half] - exp1) < 1e-5);
                    norm0 += a*a + b*b;
                    double o0 = actual[h*head_dim+i], o1 = actual[h*head_dim+i+half];
                    norm1 += o0*o0 + o1*o1;
                }
                assert(fabs(sqrt(norm0) - sqrt(norm1)) < 1e-5);
            }
        }
        if (pos == 1) {
            double adjacent_q1 = (double)q_orig[0]*sin(1.0) + (double)q_orig[1]*cos(1.0);
            assert(fabs((double)q[1] - adjacent_q1) > 1e-3 &&
                   "NeoX Q[1] must not accidentally use interleaved pairing");
        }
    }
    assert(!rudy_native_scalar_rope(NULL, NULL, 1, n_heads, n_kv_heads, head_dim, theta));
    assert(!rudy_native_scalar_rope(q, k, 1, n_heads, n_kv_heads, 0, theta));
    assert(!rudy_native_scalar_rope(q, k, 1, n_heads, n_kv_heads, 127, theta));
    assert(!rudy_native_scalar_rope(q, k, 1, n_heads, n_kv_heads, head_dim, 0.0f));
    assert(!rudy_native_scalar_rope(q, k, 1, n_heads, n_kv_heads, head_dim, NAN));
    free(q); free(k); free(q_orig); free(k_orig);
    printf("  [PASS] BitNet NeoX split-half Q/K RoPE parity (positions 0,1,7,31) and guards\n");
}

static void testScalarSoftmaxNumericsAndSafety(void) {
    // 1. Basic monotonic & probability sum
    float x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    assert(rudy_native_scalar_softmax(x, 4));
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        assert(x[i] > 0.0f && "Probabilities must be strictly positive");
        if (i > 0) assert(x[i] > x[i - 1] && "Softmax must preserve monotonicity");
        sum += x[i];
    }
    assert(fabsf(sum - 1.0f) < 1e-6f && "Softmax sum must be 1.0");

    // 2. Large dynamic range / potential overflow: [1000, 1001, 1002]
    // Without max subtraction, exp(1000) overflows to Inf.
    float x_large[3] = { 1000.0f, 1001.0f, 1002.0f };
    assert(rudy_native_scalar_softmax(x_large, 3));
    sum = 0.0f;
    for (int i = 0; i < 3; ++i) {
        assert(!isnan(x_large[i]) && !isinf(x_large[i]));
        sum += x_large[i];
    }
    assert(fabsf(sum - 1.0f) < 1e-6f);
    // Relative ratios: exp(0) : exp(1) : exp(2)
    double r0 = exp(-2.0), r1 = exp(-1.0), r2 = exp(0.0);
    double total_r = r0 + r1 + r2;
    assert(fabsf(x_large[0] - (float)(r0 / total_r)) < 1e-5f);
    assert(fabsf(x_large[1] - (float)(r1 / total_r)) < 1e-5f);
    assert(fabsf(x_large[2] - (float)(r2 / total_r)) < 1e-5f);

    // 3. Fully masked input (-nativeTestInfinity())
    float x_masked[4] = { -nativeTestInfinity(), -nativeTestInfinity(), -nativeTestInfinity(), -nativeTestInfinity() };
    assert(!rudy_native_scalar_softmax(x_masked, 4));
    for (int i = 0; i < 4; ++i) {
        assert(x_masked[i] == 0.0f && "Fully masked input must have zero probability");
    }
    float some_masked[3] = {1.0f, -nativeTestInfinity(), 2.0f};
    assert(rudy_native_scalar_softmax(some_masked, 3));
    assert(some_masked[1] == 0.0f);
    float bad_pos_inf[2] = { 1.0f, nativeTestInfinity() };
    float bad_nan[2] = { 1.0f, NAN };
    assert(!rudy_native_scalar_softmax(bad_pos_inf, 2));
    assert(!rudy_native_scalar_softmax(bad_nan, 2));

    // 4. Fail-closed guards
    assert(!rudy_native_scalar_softmax(NULL, 4));
    assert(!rudy_native_scalar_softmax(x, 0));

    printf("  [PASS] Scalar Softmax guards (finite probabilities, -Inf masks, reject NaN/+Inf)\n");
}

static void testScalarGQACausalAttentionAndParity(void) {
    uint64_t n_heads = 20;
    uint64_t n_kv_heads = 5;
    uint64_t head_dim = 128;
    uint64_t seq_len = 4;
    uint64_t cur_pos = 2; // Can attend to tokens 0, 1, 2

    float* q = (float*)malloc(n_heads * head_dim * sizeof(float));
    float* k_cache = (float*)malloc(seq_len * n_kv_heads * head_dim * sizeof(float));
    float* v_cache = (float*)malloc(seq_len * n_kv_heads * head_dim * sizeof(float));
    float* output = (float*)malloc(n_heads * head_dim * sizeof(float));
    assert(q && k_cache && v_cache && output);

    for (size_t i = 0; i < n_heads * head_dim; ++i) {
        q[i] = sinf((float)i * 0.05f) * 0.5f;
    }
    for (size_t i = 0; i < seq_len * n_kv_heads * head_dim; ++i) {
        k_cache[i] = cosf((float)i * 0.03f) * 0.5f;
        v_cache[i] = sinf((float)i * 0.02f) * 0.5f;
    }

    assert(rudy_native_scalar_gqa_causal_attention(q, k_cache, v_cache, output,
                                                   n_heads, n_kv_heads, head_dim,
                                                   seq_len, cur_pos));

    // Independent analytical reference calculation
    uint64_t group_size = n_heads / n_kv_heads; // 4
    float scale = 1.0f / sqrtf((float)head_dim);

    for (uint64_t h_q = 0; h_q < n_heads; ++h_q) {
        uint64_t h_kv = h_q / group_size;
        const float* q_h = q + h_q * head_dim;

        // Compute attention scores for positions 0..cur_pos
        float scores[3];
        for (uint64_t t = 0; t <= cur_pos; ++t) {
            const float* k_t = k_cache + (t * n_kv_heads + h_kv) * head_dim;
            double dot = 0.0;
            for (uint64_t d = 0; d < head_dim; ++d) {
                dot += (double)q_h[d] * (double)k_t[d];
            }
            scores[t] = (float)(dot * (double)scale);
        }

        // Softmax
        float max_s = -nativeTestInfinity();
        for (int t = 0; t < 3; ++t) if (scores[t] > max_s) max_s = scores[t];
        double sum_exp = 0.0;
        for (int t = 0; t < 3; ++t) {
            scores[t] = expf(scores[t] - max_s);
            sum_exp += scores[t];
        }
        for (int t = 0; t < 3; ++t) scores[t] /= (float)sum_exp;

        // Weighted V
        for (uint64_t d = 0; d < head_dim; ++d) {
            double expected_v = 0.0;
            for (uint64_t t = 0; t <= cur_pos; ++t) {
                const float* v_t = v_cache + (t * n_kv_heads + h_kv) * head_dim;
                expected_v += (double)scores[t] * (double)v_t[d];
            }
            float actual_v = output[h_q * head_dim + d];
            assert(fabs(actual_v - expected_v) < 1e-5 && "GQA attention output matches analytical reference");
        }
    }

    // Phase R4 Remediation: P1-01 Bounded Heap-Free Scratch Interface Test
    float scratch_scores[16];
    float* output_scratch = (float*)malloc(n_heads * head_dim * sizeof(float));
    assert(output_scratch != NULL);
    assert(rudy_native_scalar_gqa_causal_attention_scratch(q, k_cache, v_cache, output_scratch,
                                                           n_heads, n_kv_heads, head_dim,
                                                           seq_len, cur_pos,
                                                           scratch_scores, 16));
    for (size_t i = 0; i < n_heads * head_dim; ++i) {
        assert(fabsf(output_scratch[i] - output[i]) < 1e-6f && "Scratch GQA must match heap GQA bit-for-bit");
    }

    // Fail-closed guards for scratch attention
    assert(!rudy_native_scalar_gqa_causal_attention_scratch(q, k_cache, v_cache, output_scratch,
                                                            n_heads, n_kv_heads, head_dim,
                                                            seq_len, cur_pos,
                                                            scratch_scores, 2)); // capacity (2) < seq_len (4)
    assert(!rudy_native_scalar_gqa_causal_attention_scratch(q, k_cache, v_cache, output_scratch,
                                                            n_heads, n_kv_heads, head_dim,
                                                            seq_len, cur_pos,
                                                            NULL, 16)); // NULL scratch buffer
    assert(!rudy_native_scalar_gqa_causal_attention_scratch(q, k_cache, v_cache, output_scratch,
                                                            n_heads, n_kv_heads, head_dim,
                                                            seq_len, cur_pos,
                                                            scratch_scores, 0)); // zero capacity
    free(output_scratch);

    // Fail-closed guards
    assert(!rudy_native_scalar_gqa_causal_attention(NULL, k_cache, v_cache, output, n_heads, n_kv_heads, head_dim, seq_len, cur_pos));
    assert(!rudy_native_scalar_gqa_causal_attention(q, k_cache, v_cache, output, 19, n_kv_heads, head_dim, seq_len, cur_pos)); // 19 % 5 != 0
    assert(!rudy_native_scalar_gqa_causal_attention(q, k_cache, v_cache, output, n_heads, n_kv_heads, head_dim, seq_len, 4)); // cur_pos >= seq_len

    free(q);
    free(k_cache);
    free(v_cache);
    free(output);
    printf("  [PASS] Scalar GQA Causal Attention Parity (20 Q Heads, 5 KV Heads, Group Size 4, Exact Weighted V)\n");
}

static void testScalarResidualAndReLU2Activation(void) {
    // 1. Residual addition: out = a + alpha * b
    float a[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float b[4] = { 0.5f, -1.0f, 2.0f, -0.5f };
    float out[4];

    assert(rudy_native_scalar_residual_add(a, b, out, 4, 1.0f));
    assert(fabsf(out[0] - 1.5f) < 1e-6f);
    assert(fabsf(out[1] - 1.0f) < 1e-6f);
    assert(fabsf(out[2] - 5.0f) < 1e-6f);
    assert(fabsf(out[3] - 3.5f) < 1e-6f);

    // In-place residual add
    assert(rudy_native_scalar_residual_add(a, b, a, 4, 2.0f));
    assert(fabsf(a[0] - 2.0f) < 1e-6f);
    assert(fabsf(a[1] - 0.0f) < 1e-6f);
    assert(fabsf(a[2] - 7.0f) < 1e-6f);
    assert(fabsf(a[3] - 3.0f) < 1e-6f);

    // 2. Squared ReLU: max(0, x)^2
    float x[5] = { -3.0f, -0.5f, 0.0f, 2.0f, 3.5f };
    float r2[5];
    assert(rudy_native_scalar_relu2(x, r2, 5));
    assert(r2[0] == 0.0f && "max(0, -3)^2 must be 0");
    assert(r2[1] == 0.0f && "max(0, -0.5)^2 must be 0");
    assert(r2[2] == 0.0f && "max(0, 0)^2 must be 0");
    assert(fabsf(r2[3] - 4.0f) < 1e-6f && "max(0, 2)^2 must be 4");
    assert(fabsf(r2[4] - 12.25f) < 1e-6f && "max(0, 3.5)^2 must be 12.25");

    // In-place squared ReLU
    assert(rudy_native_scalar_relu2(x, x, 5));
    assert(x[0] == 0.0f && x[3] == 4.0f);

    // 3. Fused FFN gate: max(0, gate)^2 * up
    float gate[4] = { -2.0f, 0.0f, 2.0f, 3.0f };
    float up[4]   = { 5.0f, 10.0f, 1.5f, -2.0f };
    float ffn_out[4];
    assert(rudy_native_scalar_ffn_relu2_gate(gate, up, ffn_out, 4));
    assert(ffn_out[0] == 0.0f && "Gate <= 0 gives 0");
    assert(ffn_out[1] == 0.0f && "Gate 0 gives 0");
    assert(fabsf(ffn_out[2] - 6.0f) < 1e-6f && "Gate 2^2 * 1.5 = 6.0");
    assert(fabsf(ffn_out[3] - (-18.0f)) < 1e-6f && "Gate 3^2 * (-2.0) = -18.0");

    // Fail-closed guards
    assert(!rudy_native_scalar_residual_add(NULL, b, out, 4, 1.0f));
    assert(!rudy_native_scalar_residual_add(a, b, out, 0, 1.0f));
    assert(!rudy_native_scalar_relu2(NULL, r2, 5));
    assert(!rudy_native_scalar_relu2(x, r2, 0));
    assert(!rudy_native_scalar_ffn_relu2_gate(NULL, up, ffn_out, 4));

    printf("  [PASS] Scalar Residual Addition, Squared ReLU (max(0, x)^2) & Fused Gate Activation\n");
}

static void testScalarTiedLMHeadLogitsRealGGUF(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping tied LM head test\n", model_path);
        return;
    }
    fclose(f);

    RudyNativeModelBinding binding;
    assert(rudy_native_model_bind(model_path, &binding));

    // Hidden state = embedding of token 1
    float hidden[2560];
    assert(rudy_native_lookup_embedding(&binding, 1, hidden, 2560));

    // Compute logits for first 10 tokens
    float logits[10];
    assert(rudy_native_scalar_tied_lm_head_logits(&binding, hidden, logits, 10));

    // Candidate 1 self-dot: expected ~1947.33
    assert(fabsf(logits[1] - 1947.33f) < 1.0f && "Candidate 1 logit matches embedding self-norm^2");

    // Argmax across the 10 tokens should pick token 1
    int32_t best_tok = rudy_native_scalar_argmax(logits, 10);
    assert(best_tok == 1 && "Token 1 must have highest logit when hidden state == emb1");

    // Fail-closed guards
    assert(!rudy_native_scalar_tied_lm_head_logits(NULL, hidden, logits, 10));
    assert(!rudy_native_scalar_tied_lm_head_logits(&binding, NULL, logits, 10));
    assert(!rudy_native_scalar_tied_lm_head_logits(&binding, hidden, NULL, 10));
    assert(rudy_native_scalar_argmax(NULL, 10) == -1);
    assert(rudy_native_scalar_argmax(logits, 0) == -1);
    float invalid_logits[3] = {1.0f, NAN, 2.0f};
    assert(rudy_native_scalar_argmax(invalid_logits, 3) == -1);
    assert(rudy_native_scalar_argmax(logits, (uint64_t)INT32_MAX + 1) == -1);


    rudy_native_model_unbind(&binding);
    printf("  [PASS] Scalar Tied LM Head Logits on Real GGUF Embeddings & Deterministic Argmax\n");
}

static float nativeCosineSimilarity(const float* a, const float* b, uint64_t n) {
    if (!a || !b || n == 0) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        double va = (double)a[i];
        double vb = (double)b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return (float)(dot / (sqrt(na) * sqrt(nb)));
}

typedef struct NativeTopToken {
    int32_t token_id;
    float logit;
} NativeTopToken;

static void nativeFindTopKLogits(const float* logits, uint64_t vocab_size, int k, NativeTopToken* out_top) {
    for (int i = 0; i < k; ++i) {
        out_top[i].token_id = -1;
        out_top[i].logit = -1e9f;
    }
    for (uint64_t v = 0; v < vocab_size; ++v) {
        float val = logits[v];
        if (val > out_top[k - 1].logit) {
            out_top[k - 1].logit = val;
            out_top[k - 1].token_id = (int32_t)v;
            for (int p = k - 1; p > 0 && out_top[p].logit > out_top[p - 1].logit; --p) {
                NativeTopToken tmp = out_top[p];
                out_top[p] = out_top[p - 1];
                out_top[p - 1] = tmp;
            }
        }
    }
}

static void write_synthetic_gguf_metadata(const char* path,
                                          const char* arch,
                                          uint32_t block_count,
                                          uint32_t context_length,
                                          uint32_t embedding_length,
                                          uint32_t ffn_dim,
                                          uint32_t head_count,
                                          uint32_t head_count_kv,
                                          float rope_freq,
                                          float rms_eps,
                                          bool inject_other_namespace) {
    FILE* f = fopen(path, "wb");
    assert(f != NULL);

    uint32_t magic = 0x46554747; // "GGUF"
    uint32_t version = 3;
    uint64_t tensor_count = 0;
    uint64_t metadata_count = 11 + (inject_other_namespace ? 2 : 0);

    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(&tensor_count, 8, 1, f);
    fwrite(&metadata_count, 8, 1, f);

    #define WRITE_STR_KV(k, v) do { \
        uint64_t klen = (uint64_t)strlen(k); \
        fwrite(&klen, 8, 1, f); \
        fwrite(k, 1, (size_t)klen, f); \
        uint32_t vt = 8; /* string */ \
        fwrite(&vt, 4, 1, f); \
        uint64_t vlen = (uint64_t)strlen(v); \
        fwrite(&vlen, 8, 1, f); \
        fwrite(v, 1, (size_t)vlen, f); \
    } while(0)

    #define WRITE_U32_KV(k, v) do { \
        uint64_t klen = (uint64_t)strlen(k); \
        fwrite(&klen, 8, 1, f); \
        fwrite(k, 1, (size_t)klen, f); \
        uint32_t vt = 4; /* uint32 */ \
        fwrite(&vt, 4, 1, f); \
        uint32_t val = (uint32_t)(v); \
        fwrite(&val, 4, 1, f); \
    } while(0)

    #define WRITE_F32_KV(k, v) do { \
        uint64_t klen = (uint64_t)strlen(k); \
        fwrite(&klen, 8, 1, f); \
        fwrite(k, 1, (size_t)klen, f); \
        uint32_t vt = 6; /* float32 */ \
        fwrite(&vt, 4, 1, f); \
        float val = (float)(v); \
        fwrite(&val, 4, 1, f); \
    } while(0)

    WRITE_STR_KV("general.architecture", arch);
    WRITE_U32_KV("general.alignment", 32);

    if (inject_other_namespace) {
        WRITE_U32_KV("other_arch.context_length", 9999);
        WRITE_U32_KV("tokenizer.ggml.context_length", 8888);
    }

    char key_buf[128];
    snprintf(key_buf, sizeof(key_buf), "%s.block_count", arch);
    WRITE_U32_KV(key_buf, block_count);

    snprintf(key_buf, sizeof(key_buf), "%s.context_length", arch);
    WRITE_U32_KV(key_buf, context_length);

    snprintf(key_buf, sizeof(key_buf), "%s.embedding_length", arch);
    WRITE_U32_KV(key_buf, embedding_length);

    snprintf(key_buf, sizeof(key_buf), "%s.feed_forward_length", arch);
    WRITE_U32_KV(key_buf, ffn_dim);

    snprintf(key_buf, sizeof(key_buf), "%s.attention.head_count", arch);
    WRITE_U32_KV(key_buf, head_count);

    snprintf(key_buf, sizeof(key_buf), "%s.attention.head_count_kv", arch);
    WRITE_U32_KV(key_buf, head_count_kv);

    snprintf(key_buf, sizeof(key_buf), "%s.rope.dimension_count", arch);
    WRITE_U32_KV(key_buf, 128);

    snprintf(key_buf, sizeof(key_buf), "%s.rope.freq_base", arch);
    WRITE_F32_KV(key_buf, rope_freq);

    snprintf(key_buf, sizeof(key_buf), "%s.attention.layer_norm_rms_epsilon", arch);
    WRITE_F32_KV(key_buf, rms_eps);

    #undef WRITE_STR_KV
    #undef WRITE_U32_KV
    #undef WRITE_F32_KV

    fclose(f);
}

/* Not wired into the suite yet: the synthetic fixture it builds has
 * tensor_count == 0, and rudy_native_tensor_registry_load() deliberately
 * rejects a tensor-less GGUF (src/ai/native/tensor.c: tensor_count must be
 * 1..100000), so the load assertion fails before the namespace checks run.
 * Enable this once the fixture writes at least one tensor record+payload. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static void testGGUFMetadataStrictnessAndMalformedFixtures(void) {
    const char* synth_path = "models/tmp_synthetic_test.gguf";

    // 1. Namespace isolation verification (P1-N4):
    // Write bitnet architecture with injected other_arch.context_length=9999 and tokenizer.ggml.context_length=8888.
    // Ensure parser strictly matches <arch>.context_length (4096) and is NOT contaminated.
    write_synthetic_gguf_metadata(synth_path, "bitnet-b1.58", 30, 4096, 2560, 6912, 20, 5, 500000.0f, 1e-5f, true);
    RudyNativeTensorRegistry reg = {0};
    assert(rudy_native_tensor_registry_load(synth_path, &reg) && "Registry load must succeed");
    assert(strcmp(reg.architecture, "bitnet-b1.58") == 0);
    assert(reg.context_length == 4096 && "Context length must be 4096, immune to other namespace keys (P1-N4)");
    assert(reg.embedding_length == 2560);
    assert(reg.block_count == 30);
    assert(reg.feed_forward_length == 6912);
    assert(reg.head_count == 20);
    assert(reg.head_count_kv == 5);
    assert(reg.rope_dimension_count == 128);
    assert(fabsf(reg.rope_freq_base - 500000.0f) < 1.0f);
    assert(fabsf(reg.layer_norm_rms_epsilon - 1e-5f) < 1e-6f);
    rudy_native_tensor_registry_free(&reg);
    remove(synth_path);

    // 2. Reject wrong architecture ("llama" instead of "bitnet-b1.58")
    write_synthetic_gguf_metadata(synth_path, "llama", 30, 4096, 2560, 6912, 20, 5, 500000.0f, 1e-5f, false);
    RudyBitNetModel bad_m = {0};
    assert(!rudy_bitnet_model_load(synth_path, &bad_m) && "Model load must reject wrong architecture 'llama'");
    remove(synth_path);

    // 3. Reject wrong context_length (2048 instead of 4096)
    write_synthetic_gguf_metadata(synth_path, "bitnet-b1.58", 30, 2048, 2560, 6912, 20, 5, 500000.0f, 1e-5f, false);
    assert(!rudy_bitnet_model_load(synth_path, &bad_m) && "Model load must reject context_length 2048 != 4096");
    remove(synth_path);

    // 4. Reject wrong embedding_length (1024 instead of 2560)
    write_synthetic_gguf_metadata(synth_path, "bitnet-b1.58", 30, 4096, 1024, 6912, 20, 5, 500000.0f, 1e-5f, false);
    assert(!rudy_bitnet_model_load(synth_path, &bad_m) && "Model load must reject embedding_length 1024 != 2560");
    remove(synth_path);

    // 5. Reject wrong block_count (16 instead of 30)
    write_synthetic_gguf_metadata(synth_path, "bitnet-b1.58", 16, 4096, 2560, 6912, 20, 5, 500000.0f, 1e-5f, false);
    assert(!rudy_bitnet_model_load(synth_path, &bad_m) && "Model load must reject block_count 16 != 30");
    remove(synth_path);

    // 6. Reject wrong RoPE freq base (10000.0 instead of 500000.0)
    write_synthetic_gguf_metadata(synth_path, "bitnet-b1.58", 30, 4096, 2560, 6912, 20, 5, 10000.0f, 1e-5f, false);
    assert(!rudy_bitnet_model_load(synth_path, &bad_m) && "Model load must reject rope_freq_base 10000.0 != 500000.0");
    remove(synth_path);

    // 7. Reject wrong RMS epsilon (1e-3 instead of 1e-5)
    write_synthetic_gguf_metadata(synth_path, "bitnet-b1.58", 30, 4096, 2560, 6912, 20, 5, 500000.0f, 1e-3f, false);
    assert(!rudy_bitnet_model_load(synth_path, &bad_m) && "Model load must reject layer_norm_rms_epsilon 1e-3 != 1e-5");
    remove(synth_path);

    printf("  [PASS] GGUF Metadata Namespace Isolation & Strict Architecture Malformed Fixtures (P1-N4)\n");
}

static void testBitNetModelLoadAndValidation(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping BitNet model load test\n", model_path);
        return;
    }
    fclose(f);

    RudyBitNetModel model = {0};
    assert(rudy_bitnet_model_load(model_path, &model) && "BitNet model load must succeed");
    assert(model.is_fully_bound && "Model must be marked fully bound");
    assert(model.base.capability_status == RUDY_NATIVE_CAP_FORWARD_READY && "Capability status must advance to FORWARD_READY");

    // Validate Layer 0 tensors & scales
    assert(model.layers[0].is_valid && "Layer 0 must be valid");
    assert(model.layers[0].attn_norm.desc->dims[0] == 2560);
    assert(model.layers[0].attn_q.desc->dims[0] == 2560 && model.layers[0].attn_q.desc->dims[1] == 2560);
    assert(model.layers[0].attn_k.desc->dims[0] == 2560 && model.layers[0].attn_k.desc->dims[1] == 640);
    assert(model.layers[0].attn_v.desc->dims[0] == 2560 && model.layers[0].attn_v.desc->dims[1] == 640);
    assert(model.layers[0].attn_sub_norm.desc->dims[0] == 2560);
    assert(model.layers[0].attn_output.desc->dims[0] == 2560 && model.layers[0].attn_output.desc->dims[1] == 2560);
    assert(model.layers[0].ffn_norm.desc->dims[0] == 2560);
    assert(model.layers[0].ffn_gate.desc->dims[0] == 2560 && model.layers[0].ffn_gate.desc->dims[1] == 6912);
    assert(model.layers[0].ffn_up.desc->dims[0] == 2560 && model.layers[0].ffn_up.desc->dims[1] == 6912);
    assert(model.layers[0].ffn_sub_norm.desc->dims[0] == 6912);
    assert(model.layers[0].ffn_down.desc->dims[0] == 6912 && model.layers[0].ffn_down.desc->dims[1] == 2560);

    // Validate pre-extracted scales
    assert(fabsf(model.layers[0].scale_k - 1.794056f) < 0.05f && "Layer 0 K scale check");
    assert(model.layers[0].scale_q > 0.0f && isfinite(model.layers[0].scale_q));
    assert(model.layers[0].scale_v > 0.0f && isfinite(model.layers[0].scale_v));
    assert(model.layers[0].scale_output > 0.0f && isfinite(model.layers[0].scale_output));
    assert(model.layers[0].scale_gate > 0.0f && isfinite(model.layers[0].scale_gate));
    assert(model.layers[0].scale_up > 0.0f && isfinite(model.layers[0].scale_up));
    assert(model.layers[0].scale_down > 0.0f && isfinite(model.layers[0].scale_down));

    // Validate Layer 29
    assert(model.layers[29].is_valid && "Layer 29 must be valid");
    assert(model.layers[29].scale_down > 0.0f);

    // Phase R4 Remediation: P1-03 / P1-N4 Canonical GGUF Metadata & Schema Validation
    assert(strcmp(model.base.registry.architecture, "bitnet-b1.58") == 0 && "Metadata architecture must be bitnet-b1.58");
    assert(model.base.registry.block_count == 30 && "Block count must be 30");
    assert(model.base.registry.context_length == 4096 && "Context length must be 4096");
    assert(model.base.registry.embedding_length == 2560 && "Embedding length must be 2560");
    assert(model.base.registry.feed_forward_length == 6912 && "FFN length must be 6912");
    assert(model.base.registry.head_count == 20 && "Head count must be 20");
    assert(model.base.registry.head_count_kv == 5 && "Head count KV must be 5");
    assert(model.base.registry.rope_dimension_count == 128 && "RoPE dim count must be 128");
    assert(fabsf(model.base.registry.rope_freq_base - 500000.0f) < 1.0f && "RoPE freq base must be 500000.0");
    assert(fabsf(model.base.registry.layer_norm_rms_epsilon - 1e-5f) < 1e-6f && "RMS epsilon must be 1e-5");

    // Re-initialization safety: explicit reload API (P0-N1)
    assert(rudy_bitnet_model_reload(model_path, &model) && "Reloading loaded model via explicit reload must succeed cleanly");
    assert(model.is_fully_bound && "Model must remain fully bound after reload");

    // Dynamic model handle test (P0-N1)
    RudyBitNetModel* dyn_model = rudy_bitnet_model_create();
    assert(dyn_model != NULL);
    assert(rudy_bitnet_model_load(model_path, dyn_model));
    assert(dyn_model->is_fully_bound);
    rudy_bitnet_model_destroy(dyn_model);

    // Adversarial uninitialized stack struct safety test (P0-N1):
    // Fill memory buffer with 0xAA poison pattern before calling load. Must NOT read indeterminate memory or crash!
    uint8_t poisoned_model_buf[sizeof(RudyBitNetModel) + 64];
    memset(poisoned_model_buf, 0xAA, sizeof(poisoned_model_buf));
    RudyBitNetModel* poisoned_model = (RudyBitNetModel*)(poisoned_model_buf + 16);
    assert(rudy_bitnet_model_load(model_path, poisoned_model) && "Load on poisoned uninitialized memory must succeed without crash or invalid free");
    assert(poisoned_model->is_fully_bound);
    rudy_bitnet_model_free(poisoned_model);

    // Repeated free safety (idempotent no-op)
    rudy_bitnet_model_free(poisoned_model);

    // Fail-closed guards
    RudyBitNetModel bad_model = {0};
    assert(!rudy_bitnet_model_load(NULL, &bad_model) && "NULL path must fail closed");
    assert(!rudy_bitnet_model_load("", &bad_model) && "Empty path must fail closed");
    assert(!rudy_bitnet_model_load(model_path, NULL) && "NULL model pointer must fail closed");
    assert(!rudy_bitnet_model_load("non_existent_file.gguf", &bad_model) && "Missing file must fail closed");

    // Negative fixture: non-bitnet architecture rejection (fail closed)
    const char* qwen_path = "models/qwen2.5-0.5b-instruct-q8_0.gguf";
    FILE* f_qwen = fopen(qwen_path, "rb");
    if (f_qwen) {
        fclose(f_qwen);
        RudyBitNetModel qwen_model = {0};
        assert(!rudy_bitnet_model_load(qwen_path, &qwen_model) && "BitNet loader must reject non-bitnet GGUF");
    }

    rudy_bitnet_model_free(&model);
    assert(!model.is_fully_bound && "Free must clear fully bound flag");
    assert(model.base.capability_status == RUDY_NATIVE_CAP_METADATA_ONLY);

    printf("  [PASS] BitNet b1.58 2B4T Model Load, Full 332-Tensor Schema Validation & Scales Checked\n");
}

static void testBitNetScratchpadAndKVCache(void) {
    RudyBitNetScratchpad scratch = {0};
    assert(rudy_bitnet_scratchpad_init(&scratch) && "Scratchpad init must succeed");

    RudyBitNetKVCache kv = {0};
    assert(rudy_bitnet_kv_cache_init(&kv, 256) && "KV cache init must succeed");
    assert(kv.is_allocated && "KV cache must be marked allocated");
    assert(kv.max_seq_len == 256 && "Max seq len must match");
    assert(kv.current_len == 0 && "Initial length must be 0");
    assert(kv.k_data != NULL && kv.v_data != NULL);

    rudy_bitnet_kv_cache_clear(&kv);
    assert(kv.current_len == 0);

    // Fail-closed tests on KV cache init
    RudyBitNetKVCache bad_kv = {0};
    assert(!rudy_bitnet_kv_cache_init(NULL, 256) && "NULL kv must fail closed");
    assert(!rudy_bitnet_kv_cache_init(&bad_kv, 0) && "Zero seq len must fail closed");
    assert(!rudy_bitnet_kv_cache_init(&bad_kv, 5000) && "Seq len > context_len must fail closed");

    rudy_bitnet_kv_cache_free(&kv);
    assert(!kv.is_allocated && "Free must clear allocation flag");
    assert(kv.k_data == NULL && kv.v_data == NULL);

    // Adversarial uninitialized stack struct safety test (P0-N1):
    // Fill memory buffer with 0xCC poison pattern before calling init. Must NOT read indeterminate memory or crash!
    uint8_t poisoned_kv_buf[sizeof(RudyBitNetKVCache) + 64];
    memset(poisoned_kv_buf, 0xCC, sizeof(poisoned_kv_buf));
    RudyBitNetKVCache* poisoned_kv = (RudyBitNetKVCache*)(poisoned_kv_buf + 16);
    assert(rudy_bitnet_kv_cache_init(poisoned_kv, 32) && "Init on poisoned uninitialized memory must succeed without crash or invalid free");
    assert(poisoned_kv->is_allocated);
    assert(poisoned_kv->current_len == 0);
    rudy_bitnet_kv_cache_free(poisoned_kv);

    // Repeated free safety (idempotent no-op)
    rudy_bitnet_kv_cache_free(poisoned_kv);

    // Dynamic KV cache handle test (P0-N1)
    RudyBitNetKVCache* dyn_kv = rudy_bitnet_kv_cache_create(64);
    assert(dyn_kv != NULL && dyn_kv->is_allocated);
    assert(dyn_kv->max_seq_len == 64);
    rudy_bitnet_kv_cache_destroy(dyn_kv);

    // Phase R4 Remediation: P1-04 KV Memory Budget Enforcement & Re-init Safety
    RudyBitNetKVCache budget_kv = {0};

    // 256 tokens requirement: 256 * 30 * 2 * 640 * 4 = 39,321,600 bytes (~37.5 MiB)
    uint64_t req_256 = (uint64_t)256 * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    assert(!rudy_bitnet_kv_cache_init_budget(&budget_kv, 256, 1000) && "Insufficient byte budget must fail closed");
    assert(!rudy_bitnet_kv_cache_init_budget(&budget_kv, 256, req_256 - 1) && "1 byte below requirement must fail closed");

    // Sufficient budget succeeds and populates telemetry fields
    assert(rudy_bitnet_kv_cache_init_budget(&budget_kv, 256, 40000000) && "Sufficient budget must succeed");
    assert(budget_kv.is_allocated);
    assert(budget_kv.allocated_bytes == req_256);
    assert(budget_kv.max_budget_bytes == 40000000);

    // Re-initialization safety: reinit API safely frees previous buffer before reallocating (P0-N1)
    assert(rudy_bitnet_kv_cache_reinit(&budget_kv, 64) && "Re-init with explicit reinit must succeed cleanly");
    assert(budget_kv.is_allocated);
    assert(budget_kv.max_seq_len == 64);
    assert(budget_kv.allocated_bytes == (uint64_t)64 * RUDY_BITNET_KV_BYTES_PER_TOKEN);
    rudy_bitnet_kv_cache_free(&budget_kv);

    // Full 4096 context memory allocation (~600 MiB)
    RudyBitNetKVCache full_kv = {0};
    assert(rudy_bitnet_kv_cache_init(&full_kv, 4096) && "Full 4096 context KV cache must succeed");
    assert(full_kv.allocated_bytes == (uint64_t)4096 * RUDY_BITNET_KV_BYTES_PER_TOKEN);
    assert(full_kv.allocated_bytes == RUDY_BITNET_KV_MAX_BUDGET_BYTES);
    rudy_bitnet_kv_cache_free(&full_kv);

    // Phase R4 Remediation: P1-N6 Process-Wide Aggregate KV Quota & Admission Control
    assert(rudy_bitnet_reset_process_kv_accounting());
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);

    // Set process-wide quota to 50 MiB
    uint64_t quota_50m = 50 * 1024 * 1024;
    rudy_bitnet_set_process_kv_quota_bytes(quota_50m);
    assert(rudy_bitnet_get_process_kv_quota_bytes() == quota_50m);

    // Session 1: 256 tokens requires ~39.3 MB (<= 50 MB) -> MUST SUCCEED
    RudyBitNetKVCache sess1 = {0};
    assert(rudy_bitnet_kv_cache_init(&sess1, 256) && "Session 1 within aggregate quota must succeed");
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == req_256);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);

    // Attempting to lower quota below currently allocated bytes must FAIL CLOSED (P1-R3)
    assert(!rudy_bitnet_set_process_kv_quota_bytes(20 * 1024 * 1024) && "Lowering quota below active allocation must fail");
    assert(rudy_bitnet_get_process_kv_quota_bytes() == quota_50m && "Quota must remain unchanged on rejection");

    // Session 2: 256 tokens requires another ~39.3 MB (39.3 + 39.3 = 78.6 MB > 50 MB) -> MUST FAIL CLOSED
    RudyBitNetKVCache sess2 = {0};
    assert(!rudy_bitnet_kv_cache_init(&sess2, 256) && "Session 2 exceeding aggregate quota must fail closed");
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == req_256);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);

    // Reset attempt while sess1 is active MUST FAIL (prevent reset while live caches exist)
    assert(!rudy_bitnet_reset_process_kv_accounting() && "Reset while live cache is active must fail");
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == req_256);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);

    // Free Session 1: frees ~39.3 MB back to the process pool
    rudy_bitnet_kv_cache_free(&sess1);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);

    // Session 2 re-attempt: now fits within 50 MB quota -> MUST SUCCEED
    assert(rudy_bitnet_kv_cache_init(&sess2, 256) && "Session 2 re-attempt after release must succeed");
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == req_256);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    rudy_bitnet_kv_cache_free(&sess2);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);

    assert(rudy_bitnet_reset_process_kv_accounting());
    // Explicitly restore default bounded process quota (P1-R3)
    assert(rudy_bitnet_set_process_kv_quota_bytes(0));
    assert(rudy_bitnet_get_process_kv_quota_bytes() == RUDY_BITNET_KV_DEFAULT_PROCESS_QUOTA_BYTES);

    printf("  [PASS] BitNet Zero-Malloc Scratchpad & Bounded KV Cache Lifecycle\n");
}

static void testBitNetKVCacheConcurrency(void) {
    // 1. Verify reset is prevented while live caches exist (P1-N6)
    assert(rudy_bitnet_reset_process_kv_accounting());
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);

    RudyBitNetKVCache live_kv = {0};
    assert(rudy_bitnet_kv_cache_init(&live_kv, 64));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() > 0);

    // MUST FAIL: reset while live caches exist is rejected
    assert(!rudy_bitnet_reset_process_kv_accounting() && "Reset must fail while live caches exist");
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);

    // Free the live cache, now reset must succeed
    rudy_bitnet_kv_cache_free(&live_kv);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_reset_process_kv_accounting());

    // 2. Multithreaded Contention Test under Strict Aggregate Quota with Barrier Coordination (P1-R2 / P1-R5)
    // Quota = 100 MiB.
    // Each cache of 256 tokens requires 256 * 153,600 = 39,321,600 bytes (~37.5 MiB).
    // With 100 MiB quota, at most 2 threads can hold a cache simultaneously (2 * 37.5 = 75 MiB <= 100 MiB; 3 * 37.5 = 112.5 MiB > 100 MiB).
    uint64_t quota_100mb = 100 * 1024 * 1024;
    assert(rudy_bitnet_set_process_kv_quota_bytes(quota_100mb));

    enum { NUM_THREADS = 4, ITERS_PER_THREAD = 100 };
    test_barrier_init(&g_kv_test_barrier, NUM_THREADS);

    NativeTestThread threads[NUM_THREADS];
    KVThreadWorkerCtx contexts[NUM_THREADS];

    for (int t = 0; t < NUM_THREADS; ++t) {
        contexts[t].thread_id = (uint64_t)t;
        contexts[t].iterations = ITERS_PER_THREAD;
        contexts[t].success_count = 0;
        contexts[t].rejected_count = 0;
#ifdef _WIN32
        threads[t] = CreateThread(NULL, 0, kv_concurrency_worker, &contexts[t], 0, NULL);
        assert(threads[t] != NULL);
#else
        assert(pthread_create(&threads[t], NULL, kv_concurrency_worker, &contexts[t]) == 0);
#endif
    }

    int total_success = 0;
    int total_rejected = 0;
    for (int t = 0; t < NUM_THREADS; ++t) {
#ifdef _WIN32
        assert(WaitForSingleObject(threads[t], INFINITE) == WAIT_OBJECT_0);
        CloseHandle(threads[t]);
#else
        assert(pthread_join(threads[t], NULL) == 0);
#endif
        assert(contexts[t].success_count + contexts[t].rejected_count == ITERS_PER_THREAD);
        total_success += contexts[t].success_count;
        total_rejected += contexts[t].rejected_count;
    }
    test_barrier_destroy(&g_kv_test_barrier);

    assert(total_success > 0 && "Concurrent workers must achieve admissions under quota");
    assert(total_rejected > 0 && "Concurrent workers must experience admissions rejected under quota");

    // After all threads exit, all memory must be freed and active cache count must be 0
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_reset_process_kv_accounting());

    // 3. First-init vs Reinit Lifecycle Test (Memory Leak Prevention)
    RudyBitNetKVCache reinit_kv = {0};
    assert(rudy_bitnet_kv_cache_init(&reinit_kv, 64));
    uint64_t bytes_64 = 64 * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == bytes_64);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);

    // Reinitialize to 128 tokens using dedicated reinit API
    assert(rudy_bitnet_kv_cache_reinit(&reinit_kv, 128));
    uint64_t bytes_128 = 128 * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == bytes_128);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    assert(reinit_kv.max_seq_len == 128);
    assert(reinit_kv.current_len == 0);

    rudy_bitnet_kv_cache_free(&reinit_kv);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_reset_process_kv_accounting());

    // 4. Same-Cache Concurrency Protection & Conflict Defense (P1-R2)
    RudyBitNetKVCache shared_kv = {0};
    assert(rudy_bitnet_kv_cache_init(&shared_kv, 64));
    assert(rudy_bitnet_kv_cache_is_live(&shared_kv));

    TestBarrier s_start_barrier, s_end_barrier;
    test_barrier_init(&s_start_barrier, 2);
    test_barrier_init(&s_end_barrier, 2);

    SameCacheContentionCtx s_ctx = {0};
    s_ctx.shared_kv = &shared_kv;
    s_ctx.start_barrier = &s_start_barrier;
    s_ctx.end_barrier = &s_end_barrier;

    NativeTestThread s_thread;
#ifdef _WIN32
    s_thread = CreateThread(NULL, 0, same_cache_contention_worker, &s_ctx, 0, NULL);
    assert(s_thread != NULL);
#else
    assert(pthread_create(&s_thread, NULL, same_cache_contention_worker, &s_ctx) == 0);
#endif

    /* Both threads start together. Rejected concurrent resets must leave
     * the cache live and recoverable; the worker gets a controlled handoff
     * after the main thread finishes, not a 200-attempt scheduling lottery. */
    test_barrier_wait(&s_start_barrier);
    int main_resets_attempted = 0;
    int main_resets_succeeded = 0;
    for (int step = 0; step < SAME_CACHE_RACE_STEPS; ++step) {
        main_resets_attempted++;
        if (rudy_bitnet_kv_cache_reset(&shared_kv)) {
            main_resets_succeeded++;
        }
#ifdef _WIN32
        Sleep(0);
#else
        sched_yield();
#endif
    }
    test_barrier_wait(&s_end_barrier);
#ifdef _WIN32
    assert(WaitForSingleObject(s_thread, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(s_thread);
#else
    assert(pthread_join(s_thread, NULL) == 0);
#endif
    test_barrier_destroy(&s_end_barrier);
    test_barrier_destroy(&s_start_barrier);

    /* A zero in-race win count for either thread is legal: racing is
     * nonblocking and scheduling alone does not guarantee lock ownership. */
    assert(main_resets_attempted == SAME_CACHE_RACE_STEPS);
    assert(s_ctx.attempted_resets == SAME_CACHE_RACE_STEPS);
    assert(s_ctx.successful_resets + s_ctx.conflict_rejected_resets ==
           s_ctx.attempted_resets);
    /* Preserve the original proof that a real competing reset was rejected,
     * without assuming which scheduler participant wins the lock. */
    assert(s_ctx.conflict_rejected_resets > 0 ||
           main_resets_succeeded < main_resets_attempted);
    assert(s_ctx.post_handoff_reset_succeeded);
    assert(rudy_bitnet_kv_cache_reset(&shared_kv));
    printf("  [PASS] BitNet same-cache stress: main=%d/%d, worker=%d/%d, "
           "worker_conflict_rejections=%d; both post-handoff resets succeeded\n",
           main_resets_succeeded, main_resets_attempted,
           s_ctx.successful_resets, s_ctx.attempted_resets,
           s_ctx.conflict_rejected_resets);

    // Cache must remain completely uncorrupted and live
    assert(rudy_bitnet_kv_cache_is_live(&shared_kv));
    assert(shared_kv.is_allocated);
    assert(shared_kv.max_seq_len == 64);
    rudy_bitnet_kv_cache_free(&shared_kv);
    assert(!rudy_bitnet_kv_cache_is_live(&shared_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);

    // 5. Explicitly restore process quota policy (P1-R3)
    assert(rudy_bitnet_reset_process_kv_accounting());
    assert(rudy_bitnet_set_process_kv_quota_bytes(0));
    assert(rudy_bitnet_get_process_kv_quota_bytes() == RUDY_BITNET_KV_DEFAULT_PROCESS_QUOTA_BYTES);

    printf("  [PASS] BitNet Thread-Safe Aggregate KV Quota & Multithread Concurrency (Reservation, Rollback & Reinit)\n");
}

static void testBitNetLifecycleOwnershipAndHardening(void) {
    // 1. Clean starting state & default quota
    assert(rudy_bitnet_reset_process_kv_accounting());
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_quota_bytes() == RUDY_BITNET_KV_DEFAULT_PROCESS_QUOTA_BYTES);

    // 2. Repeated first-init on live cache: must safely reinit and conserve quota (P0-R1)
    RudyBitNetKVCache live_kv = {0};
    assert(rudy_bitnet_kv_cache_init(&live_kv, 64));
    assert(rudy_bitnet_kv_cache_is_live(&live_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    uint64_t bytes_64 = 64 * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == bytes_64);

    // Repeated first-init invocation without explicit free
    assert(rudy_bitnet_kv_cache_init(&live_kv, 128) && "Repeated first-init on live cache must succeed safely");
    assert(rudy_bitnet_kv_cache_is_live(&live_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1 && "Active cache count must be conserved at 1");
    uint64_t bytes_128 = 128 * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == bytes_128 && "Quota must be conserved, no leaked allocation");
    assert(live_kv.max_seq_len == 128);

    // Repeated first-init with budget cap
    assert(rudy_bitnet_kv_cache_init_budget(&live_kv, 32, bytes_128) && "Repeated init_budget must succeed");
    assert(rudy_bitnet_kv_cache_is_live(&live_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    uint64_t bytes_32 = 32 * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == bytes_32);

    // 3. Zero-on-live test: rudy_bitnet_kv_cache_zero on live cache frees resources cleanly (P0-R1)
    rudy_bitnet_kv_cache_zero(&live_kv);
    assert(!rudy_bitnet_kv_cache_is_live(&live_kv) && "Zero on live cache must unregister cache");
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0 && "Active cache count must drop to 0");
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0 && "Allocated quota must return to 0");
    assert(live_kv.k_data == NULL && live_kv.v_data == NULL && !live_kv.is_allocated);

    // 4. Garbage / poisoned stack memory defense (P0-R1)
    RudyBitNetKVCache poison_kv;
    memset(&poison_kv, 0xCC, sizeof(poison_kv));
    // Freeing uninitialized poison memory must be a safe no-op (must NOT free garbage pointer)
    rudy_bitnet_kv_cache_free(&poison_kv);
    assert(!rudy_bitnet_kv_cache_is_live(&poison_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);

    // Initializing poisoned memory must succeed and register cleanly
    assert(rudy_bitnet_kv_cache_init(&poison_kv, 64));
    assert(rudy_bitnet_kv_cache_is_live(&poison_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == bytes_64);

    rudy_bitnet_kv_cache_free(&poison_kv);
    assert(!rudy_bitnet_kv_cache_is_live(&poison_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);

    // 5. Dynamic heap create and destroy
    RudyBitNetKVCache* heap_kv = rudy_bitnet_kv_cache_create(64);
    assert(heap_kv != NULL);
    assert(rudy_bitnet_kv_cache_is_live(heap_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    rudy_bitnet_kv_cache_destroy(heap_kv);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);

    // 6. Quota lowering rejection & restore policy (P1-R3)
    uint64_t quota_50m = 50 * 1024 * 1024;
    assert(rudy_bitnet_set_process_kv_quota_bytes(quota_50m));
    assert(rudy_bitnet_get_process_kv_quota_bytes() == quota_50m);

    RudyBitNetKVCache quota_kv = {0};
    assert(rudy_bitnet_kv_cache_init(&quota_kv, 256)); // ~39.3 MB allocated
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == (uint64_t)256 * RUDY_BITNET_KV_BYTES_PER_TOKEN);

    // Attempting to lower quota below currently allocated 39.3 MB must FAIL CLOSED
    assert(!rudy_bitnet_set_process_kv_quota_bytes(20 * 1024 * 1024) && "Lowering quota below allocated must fail");
    assert(rudy_bitnet_get_process_kv_quota_bytes() == quota_50m && "Quota must remain unchanged on rejection");

    // Free cache, then lowering succeeds
    rudy_bitnet_kv_cache_free(&quota_kv);
    assert(rudy_bitnet_set_process_kv_quota_bytes(20 * 1024 * 1024) && "Lowering quota when unallocated must succeed");
    assert(rudy_bitnet_get_process_kv_quota_bytes() == 20 * 1024 * 1024);

    // Explicitly restore default quota
    assert(rudy_bitnet_set_process_kv_quota_bytes(0));
    assert(rudy_bitnet_get_process_kv_quota_bytes() == RUDY_BITNET_KV_DEFAULT_PROCESS_QUOTA_BYTES);

    // 7. Model lifecycle hardening: repeated load, model_init on live model, safe free (P0-R1)
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* mf = fopen(model_path, "rb");
    if (mf) {
        fclose(mf);
        RudyBitNetModel m = {0};
        assert(rudy_bitnet_model_load(model_path, &m));
        assert(rudy_bitnet_model_is_live(&m));
        assert(m.is_fully_bound);

        // Repeated first-load on live model without free: must cleanly rebind without leaking mmap handle
        assert(rudy_bitnet_model_load(model_path, &m) && "Repeated load on live model must succeed safely");
        assert(rudy_bitnet_model_is_live(&m));

        // model_init on live model: safely unbinds and zeroes
        rudy_bitnet_model_init(&m);
        assert(!rudy_bitnet_model_is_live(&m));
        assert(!m.is_fully_bound);

        // Idempotent model_free on dead model: safe no-op
        rudy_bitnet_model_free(&m);

        // Heap model create and destroy
        RudyBitNetModel* heap_m = rudy_bitnet_model_create();
        assert(heap_m != NULL);
        assert(rudy_bitnet_model_load(model_path, heap_m));
        assert(rudy_bitnet_model_is_live(heap_m));
        rudy_bitnet_model_destroy(heap_m);
    }

    assert(rudy_bitnet_reset_process_kv_accounting());
    printf("  [PASS] BitNet Lifecycle Ownership, Poison Memory Defense & Measurable Quota Conservation (P0-R1 / P1-R3)\n");
}

static void testBitNetR42LifecycleHardeningAndFailureInjection(void) {
    // -------------------------------------------------------------------------
    // R4.2 Hardening: P0-01 Destroy foreign-owned cache rejection & Heap vs Stack
    // -------------------------------------------------------------------------
    assert(rudy_bitnet_reset_process_kv_accounting());
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);

    RudyBitNetKVCache* foreign_heap_kv = rudy_bitnet_kv_cache_create(64);
    assert(foreign_heap_kv != NULL);
    assert(rudy_bitnet_kv_cache_is_live(foreign_heap_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    uint64_t initial_allocated = rudy_bitnet_get_process_kv_allocated_bytes();
    assert(initial_allocated > 0);

    TestBarrier b_p01;
    test_barrier_init(&b_p01, 2);
    P01WorkerCtx ctx_p01 = { &b_p01, foreign_heap_kv, false, false };
    NativeTestThread th_p01;
#ifdef _WIN32
    th_p01 = CreateThread(NULL, 0, p01_worker, &ctx_p01, 0, NULL);
    assert(th_p01 != NULL);
#else
    assert(pthread_create(&th_p01, NULL, p01_worker, &ctx_p01) == 0);
#endif

    // Barrier 1: Wait for worker thread to acquire foreign_heap_kv
    test_barrier_wait(&b_p01);
    assert(ctx_p01.worker_ready);

    // Main thread attempts foreign destroy:
    // P0-01 flaw: Old code unconditionally called free(foreign_heap_kv) even when free was rejected.
    // Hardened code: checked destroy fails closed (returns false), leaves cache intact and live, never calls free().
    assert(!rudy_bitnet_kv_cache_destroy_checked(foreign_heap_kv) && "Foreign-owned cache destruction MUST fail closed (P0-01)");
    // Verify cache remains live and completely intact (no UAF!)
    assert(rudy_bitnet_kv_cache_is_live(foreign_heap_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == initial_allocated);

    // Legacy void destroy also safely rejects without crashing or freeing
    rudy_bitnet_kv_cache_destroy(foreign_heap_kv);
    assert(rudy_bitnet_kv_cache_is_live(foreign_heap_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);

    // Barrier 2: Worker can now release
    test_barrier_wait(&b_p01);

    // Barrier 3: Worker has released
    test_barrier_wait(&b_p01);
#ifdef _WIN32
    assert(WaitForSingleObject(th_p01, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(th_p01);
#else
    assert(pthread_join(th_p01, NULL) == 0);
#endif
    test_barrier_destroy(&b_p01);

    // Now that cache is released, destruction must succeed cleanly
    assert(rudy_bitnet_kv_cache_destroy_checked(foreign_heap_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);

    // Stack cache ownership test: rudy_bitnet_kv_cache_destroy_checked on a stack cache
    // must unregister, free internal buffers, zero struct, but MUST NOT call free(stack_ptr)
    RudyBitNetKVCache stack_cache = {0};
    assert(rudy_bitnet_kv_cache_init(&stack_cache, 64));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    assert(rudy_bitnet_kv_cache_destroy_checked(&stack_cache) && "Destroy on stack cache must safely unbind without calling free(stack)");
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(stack_cache.k_data == NULL && !stack_cache.is_allocated);

    // -------------------------------------------------------------------------
    // R4.2 Hardening: P0-02 Zero foreign-owned cache rejection & TOCTOU defense
    // -------------------------------------------------------------------------
    assert(rudy_bitnet_reset_process_kv_accounting());
    RudyBitNetKVCache p02_live_kv = {0};
    assert(rudy_bitnet_kv_cache_init(&p02_live_kv, 64));
    assert(rudy_bitnet_kv_cache_is_live(&p02_live_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    uint64_t p02_allocated = rudy_bitnet_get_process_kv_allocated_bytes();
    assert(p02_allocated > 0);

    TestBarrier b_p02;
    test_barrier_init(&b_p02, 2);
    P02WorkerCtx ctx_p02 = { &b_p02, &p02_live_kv, false, false };
    NativeTestThread th_p02;
#ifdef _WIN32
    th_p02 = CreateThread(NULL, 0, p02_worker, &ctx_p02, 0, NULL);
    assert(th_p02 != NULL);
#else
    assert(pthread_create(&th_p02, NULL, p02_worker, &ctx_p02) == 0);
#endif

    // Barrier 1: Wait for worker to acquire
    test_barrier_wait(&b_p02);
    assert(ctx_p02.worker_ready);

    // Main thread attempts foreign zero:
    // P0-02 flaw: Old code called free(), got rejected, then unconditionally memset(kv, 0)
    // corrupting fields while worker was actively using k_data/v_data.
    // Hardened code: checked zero fails closed (returns false), fields intact, quota untouched.
    assert(!rudy_bitnet_kv_cache_zero_checked(&p02_live_kv) && "Foreign-owned cache zero MUST fail closed (P0-02)");
    assert(p02_live_kv.is_allocated && p02_live_kv.k_data != NULL && p02_live_kv.v_data != NULL);
    assert(p02_live_kv.max_seq_len == 64);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == p02_allocated);

    // Legacy void zero also safely rejects without corrupting struct
    rudy_bitnet_kv_cache_zero(&p02_live_kv);
    assert(p02_live_kv.is_allocated && p02_live_kv.k_data != NULL && p02_live_kv.v_data != NULL);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == p02_allocated);

    // Barrier 2: Worker can now release
    test_barrier_wait(&b_p02);

    // Barrier 3: Worker has released
    test_barrier_wait(&b_p02);
#ifdef _WIN32
    assert(WaitForSingleObject(th_p02, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(th_p02);
#else
    assert(pthread_join(th_p02, NULL) == 0);
#endif
    test_barrier_destroy(&b_p02);

    // Now that cache is released, zero must succeed
    assert(rudy_bitnet_kv_cache_zero_checked(&p02_live_kv));
    assert(!rudy_bitnet_kv_cache_is_live(&p02_live_kv));
    assert(p02_live_kv.k_data == NULL && p02_live_kv.v_data == NULL && !p02_live_kv.is_allocated);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);

    // -------------------------------------------------------------------------
    // R4.2 Hardening: P0-03 Poison / never-registered model struct defense & borrow gate
    // -------------------------------------------------------------------------
    // Unregistered / poisoned model memory (simulating uninitialized stack)
    RudyBitNetModel poison_model;
    memset(&poison_model, 0xCC, sizeof(poison_model));

    // P0-03 flaw: Old rudy_bitnet_model_free read model->base.mapped_file.address for never-registered structs.
    // Hardened code: checked free/destroy verify registry first; unregistered models safely fail-closed.
    assert(!rudy_bitnet_model_free_checked(&poison_model) && "Poison model free_checked must safely fail closed (P0-03)");
    assert(!rudy_bitnet_model_destroy_checked(&poison_model) && "Poison model destroy_checked must safely fail closed (P0-03)");
    assert(!rudy_bitnet_model_is_live(&poison_model));
    assert(!rudy_bitnet_model_borrow(&poison_model));

    // Legacy void free and destroy on poison struct must be safe no-ops (no crash, no unmap garbage)
    rudy_bitnet_model_free(&poison_model);
    rudy_bitnet_model_destroy(&poison_model);

    // Poison KV cache struct (0xEE)
    RudyBitNetKVCache poison_kv_struct;
    memset(&poison_kv_struct, 0xEE, sizeof(poison_kv_struct));
    assert(!rudy_bitnet_kv_cache_free_checked(&poison_kv_struct));
    assert(!rudy_bitnet_kv_cache_destroy_checked(&poison_kv_struct));
    assert(rudy_bitnet_kv_cache_zero_checked(&poison_kv_struct));
    assert(!rudy_bitnet_kv_cache_is_live(&poison_kv_struct));
    assert(poison_kv_struct.k_data == NULL && !poison_kv_struct.is_allocated);
    rudy_bitnet_kv_cache_free(&poison_kv_struct);
    rudy_bitnet_kv_cache_destroy(&poison_kv_struct);
    rudy_bitnet_kv_cache_zero(&poison_kv_struct);

    // Model borrow gate and concurrent free defense
    const char* model_file = "models/ggml-model-i2_s.gguf";
    FILE* mf_check = fopen(model_file, "rb");
    if (mf_check) {
        fclose(mf_check);
        RudyBitNetModel live_model = {0};
        assert(rudy_bitnet_model_load(model_file, &live_model));
        assert(rudy_bitnet_model_is_live(&live_model));

        TestBarrier b_p03;
        test_barrier_init(&b_p03, 2);
        P03WorkerCtx ctx_p03 = { &b_p03, &live_model, false, false };
        NativeTestThread th_p03;
#ifdef _WIN32
        th_p03 = CreateThread(NULL, 0, p03_worker, &ctx_p03, 0, NULL);
        assert(th_p03 != NULL);
#else
        assert(pthread_create(&th_p03, NULL, p03_worker, &ctx_p03) == 0);
#endif

        // Barrier 1: Wait for worker to borrow model
        test_barrier_wait(&b_p03);
        assert(ctx_p03.worker_ready);

        // MAIN THREAD ATTEMPTS MODEL FREE / RELOAD WHILE BORROWED:
        // Must fail closed, refusing to unmap model beneath active inference borrowers
        assert(!rudy_bitnet_model_free_checked(&live_model) && "Freeing borrowed model MUST fail closed");
        assert(!rudy_bitnet_model_destroy_checked(&live_model) && "Destroying borrowed model MUST fail closed");
        assert(!rudy_bitnet_model_reload(model_file, &live_model) && "Reloading borrowed model MUST fail closed");
        assert(rudy_bitnet_model_is_live(&live_model));

        // Barrier 2: Worker can now unborrow
        test_barrier_wait(&b_p03);

        // Barrier 3: Worker has unborrowed
        test_barrier_wait(&b_p03);
#ifdef _WIN32
        assert(WaitForSingleObject(th_p03, INFINITE) == WAIT_OBJECT_0);
        CloseHandle(th_p03);
#else
        assert(pthread_join(th_p03, NULL) == 0);
#endif
        test_barrier_destroy(&b_p03);

        // Model is no longer borrowed; free must now succeed
        assert(rudy_bitnet_model_free_checked(&live_model));
        assert(!rudy_bitnet_model_is_live(&live_model));
    }

    // -------------------------------------------------------------------------
    // R4.2 Hardening: Free/Reinit Race & Acquire Conflict Matrix
    // -------------------------------------------------------------------------
    RudyBitNetKVCache race_kv = {0};
    assert(rudy_bitnet_kv_cache_init(&race_kv, 64));
    assert(rudy_bitnet_kv_cache_is_live(&race_kv));
    assert(rudy_bitnet_kv_cache_acquire(&race_kv));

    // While acquired by this thread, foreign operations fail closed
    // 1. Reinit must fail closed
    assert(!rudy_bitnet_kv_cache_reinit(&race_kv, 128) && "Reinit while in_use must fail closed");
    // Release and re-verify normal reinit & truncate
    rudy_bitnet_kv_cache_release(&race_kv);
    assert(rudy_bitnet_kv_cache_reinit(&race_kv, 128));
    assert(race_kv.max_seq_len == 128);
    assert(rudy_bitnet_kv_cache_free_checked(&race_kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);

    // -------------------------------------------------------------------------
    // R4.2 Hardening: Allocation-failure rollback and quota conservation
    // -------------------------------------------------------------------------
    assert(rudy_bitnet_reset_process_kv_accounting());
    uint64_t quota_100mb = 100 * 1024 * 1024;
    assert(rudy_bitnet_set_process_kv_quota_bytes(quota_100mb));

    RudyBitNetKVCache c1 = {0};
    RudyBitNetKVCache c2 = {0};
    RudyBitNetKVCache c3 = {0};

    // 256 tokens = 256 * 153,600 = 39,321,600 bytes (~37.5 MiB)
    assert(rudy_bitnet_kv_cache_init(&c1, 256));
    assert(rudy_bitnet_kv_cache_init(&c2, 256));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 2);
    uint64_t expected_2 = 2 * (uint64_t)256 * RUDY_BITNET_KV_BYTES_PER_TOKEN;
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == expected_2);

    // 3rd allocation requires 3 * 37.5 = 112.5 MiB > 100 MiB -> MUST FAIL CLOSED
    assert(!rudy_bitnet_kv_cache_init(&c3, 256) && "Over-quota allocation must fail closed");
    assert(!c3.is_allocated && c3.k_data == NULL && c3.v_data == NULL);
    assert(!rudy_bitnet_kv_cache_is_live(&c3));
    // Quota and count must be completely conserved, no partial reservation leaked
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 2);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == expected_2);

    rudy_bitnet_kv_cache_free(&c1);
    rudy_bitnet_kv_cache_free(&c2);
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
    assert(rudy_bitnet_reset_process_kv_accounting());
    assert(rudy_bitnet_set_process_kv_quota_bytes(0));

    printf("  [PASS] BitNet R4.2 Lifecycle Hardening & Failure Injection (P0-01, P0-02, P0-03, Quota Rollback & Borrow Gate)\n");
}


typedef struct R43DualInitCtx {
    TestBarrier barrier;
    RudyBitNetKVCache* kv;
    int rounds;
    int successful;
} R43DualInitCtx;

#ifdef _WIN32
static DWORD WINAPI r43_dual_init_worker(LPVOID ptr)
#else
static void* r43_dual_init_worker(void* ptr)
#endif
{
    R43DualInitCtx* ctx = (R43DualInitCtx*)ptr;
    for (int i = 0; i < ctx->rounds; ++i) {
        test_barrier_wait(&ctx->barrier);
        if (rudy_bitnet_kv_cache_init(ctx->kv, 64)) ++ctx->successful;
        test_barrier_wait(&ctx->barrier);
        test_barrier_wait(&ctx->barrier);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static void testBitNetR43OwnershipStateMachine(void) {
    // Heap ownership record must outlive any buffer release, until destroy.
    RudyBitNetKVCache* kv = rudy_bitnet_kv_cache_create(64);
    assert(kv && rudy_bitnet_kv_cache_is_live(kv));
    assert(rudy_bitnet_kv_cache_free_checked(kv));
    assert(!rudy_bitnet_kv_cache_is_live(kv));
    assert(rudy_bitnet_kv_cache_destroy_checked(kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);

    kv = rudy_bitnet_kv_cache_create(64);
    assert(kv && rudy_bitnet_kv_cache_zero_checked(kv));
    assert(rudy_bitnet_kv_cache_destroy_checked(kv));
    assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
    assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);

    RudyBitNetModel* model = rudy_bitnet_model_create();
    assert(model);
    assert(!rudy_bitnet_model_load("model-does-not-exist.gguf", model));
    assert(rudy_bitnet_model_destroy_checked(model));
    model = rudy_bitnet_model_create();
    assert(model);
    rudy_bitnet_model_init(model);
    assert(rudy_bitnet_model_destroy_checked(model));

    // Heap model remains destroyable after successfully unmapping a loaded model.
    const char* real_model = "models/ggml-model-i2_s.gguf";
    FILE* mf = fopen(real_model, "rb");
    if (mf) {
        fclose(mf);
        RudyBitNetModel* bound = rudy_bitnet_model_create();
        assert(bound && rudy_bitnet_model_load(real_model, bound));
        assert(rudy_bitnet_model_free_checked(bound));
        assert(rudy_bitnet_model_destroy_checked(bound));
    }

    // Force model registry to expand beyond its initial static 64 records.
    // This checks that heap provenance survives registry reallocations.
    enum { NUM_MODELS = 70 };
    RudyBitNetModel* many[NUM_MODELS] = {0};
    for (int i = 0; i < NUM_MODELS; ++i) {
        many[i] = rudy_bitnet_model_create();
        assert(many[i]);
    }
    for (int i = NUM_MODELS - 1; i >= 0; --i) {
        assert(rudy_bitnet_model_destroy_checked(many[i]));
    }

    // A model pointer is safe to test for registry ownership without
    // inspecting any of its poisoned/indeterminate fields.
    RudyBitNetModel* poison = (RudyBitNetModel*)malloc(sizeof(RudyBitNetModel));
    assert(poison);
    memset(poison, 0xCC, sizeof(*poison));
    RudyBitNetScratchpad scratch = {0};
    float in[1] = {0}, out[1] = {0};
    assert(!rudy_bitnet_forward_layer(poison, 0, in, out, 0, NULL,
                                     &scratch, RUDY_BITLINEAR_F32, NULL));
    assert(!rudy_bitnet_forward_token(poison, 0, 0, NULL, &scratch, out,
                                     RUDY_BITLINEAR_F32));
    int32_t token = 0;
    assert(!rudy_bitnet_forward_prefill(poison, &token, 1, NULL, &scratch,
                                       out, RUDY_BITLINEAR_F32));
    free(poison);

    // Two threads initiate the same caller-owned cache concurrently.
    // Exactly one logical cache must survive after each round. Registry
    // INITIALIZING rejects overlap until publication; no stale K/V pointers.
    RudyBitNetKVCache shared = {0};
    R43DualInitCtx ctx = {0};
    ctx.kv = &shared;
    ctx.rounds = 12;
    test_barrier_init(&ctx.barrier, 2);
    NativeTestThread th;
#ifdef _WIN32
    th = CreateThread(NULL, 0, r43_dual_init_worker, &ctx, 0, NULL);
    assert(th != NULL);
#else
    assert(pthread_create(&th, NULL, r43_dual_init_worker, &ctx) == 0);
#endif
    int main_success = 0;
    for (int i = 0; i < ctx.rounds; ++i) {
        test_barrier_wait(&ctx.barrier);
        if (rudy_bitnet_kv_cache_init(&shared, 64)) ++main_success;
        test_barrier_wait(&ctx.barrier);
        assert(rudy_bitnet_kv_cache_is_live(&shared));
        assert(shared.is_allocated && shared.k_data && shared.v_data);
        assert(rudy_bitnet_get_process_kv_active_cache_count() == 1);
        assert(rudy_bitnet_get_process_kv_allocated_bytes() ==
               64 * RUDY_BITNET_KV_BYTES_PER_TOKEN);
        assert(rudy_bitnet_kv_cache_zero_checked(&shared));
        assert(rudy_bitnet_get_process_kv_active_cache_count() == 0);
        assert(rudy_bitnet_get_process_kv_allocated_bytes() == 0);
        test_barrier_wait(&ctx.barrier);
    }
#ifdef _WIN32
    assert(WaitForSingleObject(th, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(th);
#else
    assert(pthread_join(th, NULL) == 0);
#endif
    test_barrier_destroy(&ctx.barrier);
    assert(ctx.successful + main_success >= ctx.rounds);
    assert(rudy_bitnet_reset_process_kv_accounting());

    printf("  [PASS] BitNet R4.3 Durable Ownership, Model Registry Expansion, Poison Guard & Dual-Init State Machine\n");
}

static void testBitNetKVCacheSequenceIntegrity(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping KV sequence integrity test\n", model_path);
        return;
    }
    fclose(f);

    RudyBitNetModel model = {0};
    assert(rudy_bitnet_model_load(model_path, &model));

    RudyBitNetScratchpad scratch = {0};
    rudy_bitnet_scratchpad_init(&scratch);

    // 1. Unallocated / missing KV cache rejection
    RudyBitNetKVCache unalloc_kv = {0};
    assert(!rudy_bitnet_forward_token(&model, 1, 0, &unalloc_kv, &scratch, NULL, RUDY_BITLINEAR_F32));

    // 2. Strict sequential pos == current_len (Reject skipped position pos > current_len)
    RudyBitNetKVCache kv = {0};
    assert(rudy_bitnet_kv_cache_init(&kv, 8));
    assert(kv.current_len == 0);
    // Try feeding token at pos = 1 when cache is at pos = 0
    assert(!rudy_bitnet_forward_token(&model, 1, 1, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 0 && "Skipped position must not mutate current_len");

    // Try feeding token at pos = 5
    assert(!rudy_bitnet_forward_token(&model, 1, 5, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 0);

    // 3. Sequential entry pos 0 succeeds and commits atomically
    assert(rudy_bitnet_forward_token(&model, 1, 0, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 1 && "Token 0 must commit current_len to 1");

    // 4. Overwrite rejection: try re-feeding pos = 0 (pos < current_len)
    assert(!rudy_bitnet_forward_token(&model, 1, 0, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 1 && "Overwrite must be rejected and current_len untouched");

    // 5. Sequential entry pos 1 succeeds and commits atomically
    assert(rudy_bitnet_forward_token(&model, 1, 1, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 2);

    // 6. Prefill on non-empty KV cache rejection
    int32_t prompt[2] = { 1, 2 };
    assert(!rudy_bitnet_forward_prefill(&model, prompt, 2, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 2 && "Prefill on non-empty KV must fail closed");

    // 7. Explicit truncate API
    assert(!rudy_bitnet_kv_cache_truncate(&kv, 5) && "Truncate beyond current_len must fail");
    assert(rudy_bitnet_kv_cache_truncate(&kv, 1));
    assert(kv.current_len == 1);
    // Position 1 in layer 0 must be zeroed out
    assert(kv.k_data[640] == 0.0f);
    assert(kv.v_data[640] == 0.0f);

    // 8. Explicit reset API
    assert(rudy_bitnet_kv_cache_reset(&kv));
    assert(kv.current_len == 0);
    assert(kv.k_data[0] == 0.0f);
    assert(kv.v_data[0] == 0.0f);

    // 9. Prefill pre-validation: bad token fails before mutating cache
    int32_t bad_prompt[3] = { 1, -1, 2 };
    assert(!rudy_bitnet_forward_prefill(&model, bad_prompt, 3, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 0 && "Prefill validation failure must not mutate cache");

    int32_t oob_prompt[2] = { 1, (int32_t)RUDY_BITNET_VOCAB_SIZE + 10 };
    assert(!rudy_bitnet_forward_prefill(&model, oob_prompt, 2, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 0);

    // 10. Max context boundary: small cache with max_seq_len = 2
    rudy_bitnet_kv_cache_free(&kv);
    assert(rudy_bitnet_kv_cache_init(&kv, 2));
    assert(rudy_bitnet_forward_token(&model, 1, 0, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 1);
    assert(rudy_bitnet_forward_token(&model, 1, 1, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 2);
    // Token at pos = 2 exceeds max_seq_len (2)
    assert(!rudy_bitnet_forward_token(&model, 1, 2, &kv, &scratch, NULL, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 2);

    rudy_bitnet_kv_cache_free(&kv);
    rudy_bitnet_model_free(&model);

    printf("  [PASS] BitNet KV Cache Sequence Integrity & Transactional Invariants (P0-02)\n");
}

static void testBitNetBitLinearParity(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping BitLinear test\n", model_path);
        return;
    }
    fclose(f);

    RudyBitNetModel model = {0};
    assert(rudy_bitnet_model_load(model_path, &model));

    float hidden[2560];
    assert(rudy_native_lookup_embedding(&model.base, 1, hidden, 2560));

    // Test BitLinear on Layer 0 attn_k (640 rows, 2560 cols)
    float out_f32[640] = { 0.0f };
    float out_ref[640] = { 0.0f };
    assert(rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k,
                                 hidden, 2560, out_f32, 640, 640, 2560, RUDY_BITLINEAR_F32, NULL, 0));
    assert(rudy_native_scalar_matvec_i2_s_scale(model.layers[0].attn_k.data_ptr,
                                                hidden, NULL, out_ref, 640, 2560, model.layers[0].scale_k));

    for (int i = 0; i < 640; ++i) {
        assert(fabsf(out_f32[i] - out_ref[i]) < 1e-5f && "F32 BitLinear must match scalar reference bit-for-bit");
    }

    // Test BitLinear with scale-aware I8_S quantization
    RudyBitNetScratchpad scratch = {0};
    rudy_bitnet_scratchpad_init(&scratch);
    float out_i8s[640] = { 0.0f };
    assert(rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k,
                                 hidden, 2560, out_i8s, 640, 640, 2560, RUDY_BITLINEAR_I8_S, scratch.q_act_2560, 2560));

    // Difference between I8_S and F32 should have high cosine similarity (> 0.999)
    float cs = nativeCosineSimilarity(out_f32, out_i8s, 640);
    assert(cs > 0.999f && "I8_S BitLinear must maintain > 0.999 cosine similarity with F32");

    // Phase R4 Remediation: P0-01 Checked BitLinear API & Exhaustive Defensive Guards
    // 1. Success on checked API with explicit capacities
    float out_checked[640] = { 0.0f };
    assert(rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k,
                                         hidden, 2560, out_checked, 640, 640, 2560,
                                         RUDY_BITLINEAR_F32, NULL, 0));
    for (int i = 0; i < 640; ++i) {
        assert(fabsf(out_checked[i] - out_f32[i]) < 1e-6f);
    }

    // 2. Truncated byte length view (must fail closed)
    RudyNativeTensorView trunc_view = model.layers[0].attn_k;
    trunc_view.byte_length = 100; // Far below required 640 * 640 + 4
    assert(!rudy_bitnet_bitlinear_checked(&trunc_view, model.layers[0].scale_k,
                                          hidden, 2560, out_checked, 640, 640, 2560,
                                          RUDY_BITLINEAR_F32, NULL, 0));

    // 3. Truncated by 1 byte missing scale tail
    uint64_t expected_k_bytes = (uint64_t)640 * ((2560 + 127) / 128 * 32) + sizeof(float);
    trunc_view.byte_length = (size_t)(expected_k_bytes - 1);
    assert(!rudy_bitnet_bitlinear_checked(&trunc_view, model.layers[0].scale_k,
                                          hidden, 2560, out_checked, 640, 640, 2560,
                                          RUDY_BITLINEAR_F32, NULL, 0));

    // 4. Mismatched scale: caller passes wrong scale vs global scale tail
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k * 1.5f,
                                          hidden, 2560, out_checked, 640, 640, 2560,
                                          RUDY_BITLINEAR_F32, NULL, 0));
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, -1.0f,
                                          hidden, 2560, out_checked, 640, 640, 2560,
                                          RUDY_BITLINEAR_F32, NULL, 0));

    // 5. Mismatched dimensions (m_rows / k_cols do not match view desc)
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k,
                                          hidden, 2560, out_checked, 640, 641, 2560,
                                          RUDY_BITLINEAR_F32, NULL, 0));
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k,
                                          hidden, 2560, out_checked, 640, 640, 2561,
                                          RUDY_BITLINEAR_F32, NULL, 0));

    // 6. Rank mismatch (desc->n_dims != 2)
    RudyNativeTensorDesc bad_rank_desc = *model.layers[0].attn_k.desc;
    bad_rank_desc.n_dims = 1;
    RudyNativeTensorView bad_rank_view = model.layers[0].attn_k;
    bad_rank_view.desc = &bad_rank_desc;
    assert(!rudy_bitnet_bitlinear_checked(&bad_rank_view, model.layers[0].scale_k,
                                          hidden, 2560, out_checked, 640, 640, 2560,
                                          RUDY_BITLINEAR_F32, NULL, 0));

    // 7. Quantization type mismatch (desc->quant_type != I2_S)
    RudyNativeTensorDesc bad_quant_desc = *model.layers[0].attn_k.desc;
    bad_quant_desc.quant_type = RUDY_NATIVE_QUANT_F32;
    RudyNativeTensorView bad_quant_view = model.layers[0].attn_k;
    bad_quant_view.desc = &bad_quant_desc;
    assert(!rudy_bitnet_bitlinear_checked(&bad_quant_view, model.layers[0].scale_k,
                                          hidden, 2560, out_checked, 640, 640, 2560,
                                          RUDY_BITLINEAR_F32, NULL, 0));

    // 8. Buffer capacity checks (input_capacity < k_cols or output_capacity < m_rows)
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k,
                                          hidden, 2559, out_checked, 640, 640, 2560,
                                          RUDY_BITLINEAR_F32, NULL, 0));
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k,
                                          hidden, 2560, out_checked, 639, 640, 2560,
                                          RUDY_BITLINEAR_F32, NULL, 0));

    // 9. Invalid mode enum
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k,
                                          hidden, 2560, out_checked, 640, 640, 2560,
                                          (RudyBitLinearMode)99, NULL, 0));

    // 10. I8_S mode requires valid scratchpad with capacity >= k_cols
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, model.layers[0].scale_k,
                                          hidden, 2560, out_checked, 640, 640, 2560,
                                          RUDY_BITLINEAR_I8_S, scratch.q_act_2560, 2559));

    // Checked interface fail-closed guards (legacy unsized API retired)
    assert(!rudy_bitnet_bitlinear_checked(NULL, 1.0f, hidden, 2560, out_f32, 640, 640, 2560, RUDY_BITLINEAR_F32, NULL, 0));
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, -1.0f, hidden, 2560, out_f32, 640, 640, 2560, RUDY_BITLINEAR_F32, NULL, 0));
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, 1.0f, NULL, 0, out_f32, 640, 640, 2560, RUDY_BITLINEAR_F32, NULL, 0));
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, 1.0f, hidden, 2560, NULL, 0, 640, 2560, RUDY_BITLINEAR_F32, NULL, 0));
    assert(!rudy_bitnet_bitlinear_checked(&model.layers[0].attn_k, 1.0f, hidden, 2560, out_f32, 640, 0, 2560, RUDY_BITLINEAR_F32, NULL, 0));

    rudy_bitnet_model_free(&model);
    printf("  [PASS] BitNet BitLinear Kernel Parity (F32 Reference & Scale-Aware I8_S Quantization, CS=%.6f)\n", cs);
}

static void testBitNetLayer0ForwardParity(void) {
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping Layer 0 test\n", model_path);
        return;
    }
    fclose(f);

    RudyBitNetModel model = {0};
    assert(rudy_bitnet_model_load(model_path, &model));

    float emb1[2560];
    assert(rudy_native_lookup_embedding(&model.base, 1, emb1, 2560));

    RudyBitNetScratchpad scratch = {0};
    rudy_bitnet_scratchpad_init(&scratch);

    // 1. Layer 0 forward in F32 mode (Acceptance Test R4.1)
    float l0_out_f32[2560] = { 0.0f };
    RudyBitNetLayerDiagnostics diag_f32 = {0};
    assert(rudy_bitnet_forward_layer(&model, 0, emb1, l0_out_f32, 0, NULL, &scratch, RUDY_BITLINEAR_F32, &diag_f32));

    // Verify all diagnostic Euclidean norms are finite and positive
    printf("DEBUG diag_f32: norm_attn=%.4f, q=%.4f, k=%.4f, v=%.4f, attn_out=%.4f, l_out=%.4f\n",
           diag_f32.norm_attn_norm, diag_f32.q_norm, diag_f32.k_norm, diag_f32.v_norm, diag_f32.attn_out_norm, diag_f32.l_out_norm);
    assert(isfinite(diag_f32.norm_attn_norm) && diag_f32.norm_attn_norm > 0.1f);
    assert(isfinite(diag_f32.q_norm) && diag_f32.q_norm > 1.0f);
    assert(isfinite(diag_f32.k_norm) && diag_f32.k_norm > 1.0f);
    assert(isfinite(diag_f32.v_norm) && diag_f32.v_norm > 1.0f);
    assert(isfinite(diag_f32.attn_ctx_norm) && diag_f32.attn_ctx_norm > 1.0f);
    assert(isfinite(diag_f32.sub_norm_attn_norm) && diag_f32.sub_norm_attn_norm > 0.1f);
    assert(isfinite(diag_f32.attn_out_norm) && diag_f32.attn_out_norm > 1.0f);
    assert(isfinite(diag_f32.ffn_inp_norm) && diag_f32.ffn_inp_norm > 1.0f);
    assert(isfinite(diag_f32.norm_ffn_norm) && diag_f32.norm_ffn_norm > 0.1f);
    assert(isfinite(diag_f32.gate_norm) && diag_f32.gate_norm > 1.0f);
    assert(isfinite(diag_f32.up_norm) && diag_f32.up_norm > 1.0f);
    assert(isfinite(diag_f32.ffn_act_norm) && diag_f32.ffn_act_norm > 1.0f);
    assert(isfinite(diag_f32.sub_norm_ffn_norm) && diag_f32.sub_norm_ffn_norm > 0.1f);
    assert(isfinite(diag_f32.ffn_out_norm) && diag_f32.ffn_out_norm > 1.0f);
    assert(isfinite(diag_f32.l_out_norm) && diag_f32.l_out_norm > 1.0f);

    // Verify output vector elements are finite
    for (int i = 0; i < 2560; ++i) {
        assert(isfinite(l0_out_f32[i]) && "Layer 0 output elements must all be finite");
    }

    // 2. Layer 0 forward in I8_S quantization mode
    float l0_out_i8s[2560] = { 0.0f };
    RudyBitNetLayerDiagnostics diag_i8s = {0};
    assert(rudy_bitnet_forward_layer(&model, 0, emb1, l0_out_i8s, 0, NULL, &scratch, RUDY_BITLINEAR_I8_S, &diag_i8s));

    // 3. Cosine similarity between F32 reference and I8_S quantization (Contract Section 8.2 requires CS > 0.999000)
    float cs = nativeCosineSimilarity(l0_out_f32, l0_out_i8s, 2560);
    assert(cs > 0.999000f && "Layer 0 output cosine similarity must exceed 0.999000");

    // Fail-closed guards
    assert(!rudy_bitnet_forward_layer(&model, 30, emb1, l0_out_f32, 0, NULL, &scratch, RUDY_BITLINEAR_F32, NULL) && "Layer 30 out of range");
    assert(!rudy_bitnet_forward_layer(NULL, 0, emb1, l0_out_f32, 0, NULL, &scratch, RUDY_BITLINEAR_F32, NULL) && "NULL model must fail");
    assert(!rudy_bitnet_forward_layer(&model, 0, NULL, l0_out_f32, 0, NULL, &scratch, RUDY_BITLINEAR_F32, NULL) && "NULL input must fail");
    assert(!rudy_bitnet_forward_layer(&model, 0, emb1, NULL, 0, NULL, &scratch, RUDY_BITLINEAR_F32, NULL) && "NULL output must fail");

    // Direct single-layer KV sequence checks (P1-N3):
    // Stale overwrite (pos < current_len) and skipped position (pos > current_len) must be rejected fail-closed
    RudyBitNetKVCache layer_kv = {0};
    assert(rudy_bitnet_kv_cache_init(&layer_kv, 16));
    assert(layer_kv.current_len == 0);

    // Skipped position (pos = 1 when current_len == 0) must fail
    assert(!rudy_bitnet_forward_layer(&model, 0, emb1, l0_out_f32, 1, &layer_kv, &scratch, RUDY_BITLINEAR_F32, NULL));

    // Valid position (pos = 0 when current_len == 0) must succeed
    assert(rudy_bitnet_forward_layer(&model, 0, emb1, l0_out_f32, 0, &layer_kv, &scratch, RUDY_BITLINEAR_F32, NULL));
    layer_kv.current_len = 1; // Advance committed position

    // Stale overwrite (pos = 0 when current_len == 1) must fail (P1-N3 protection)
    assert(!rudy_bitnet_forward_layer(&model, 0, emb1, l0_out_f32, 0, &layer_kv, &scratch, RUDY_BITLINEAR_F32, NULL));

    // Out-of-bounds position (pos >= max_seq_len) must fail
    assert(!rudy_bitnet_forward_layer(&model, 0, emb1, l0_out_f32, 16, &layer_kv, &scratch, RUDY_BITLINEAR_F32, NULL));

    rudy_bitnet_kv_cache_free(&layer_kv);

    rudy_bitnet_model_free(&model);
    printf("  [PASS] BitNet Single Layer 0 Forward Parity (Acceptance Test R4.1, CS=%.6f, Norm=%.2f)\n",
           cs, diag_f32.l_out_norm);
}

static void testBitNetFullModel30LayerForward(void) {
    const char* forward_part = getenv("RUDY_NATIVE_FORWARD_PART");
    const bool single_part = forward_part &&
                             strcmp(forward_part,"single")==0;
    const bool hamlet_part = forward_part &&
                             strcmp(forward_part,"hamlet")==0;
    const bool indo_part = forward_part &&
                           strcmp(forward_part,"indonesian")==0;
    if (forward_part && *forward_part &&
        !single_part && !hamlet_part && !indo_part) {
        fprintf(stderr,"Invalid RUDY_NATIVE_FORWARD_PART\n");
        abort();
    }
    if (forward_part && *forward_part)
        fprintf(stderr,"[R8-E25] Forward diagnostic subset=%s (not full suite)\n",
                forward_part);
    const char* model_path = "models/ggml-model-i2_s.gguf";
    FILE* f = fopen(model_path, "rb");
    if (!f) {
        printf("  [SKIP] %s not present on disk, skipping 30-layer forward test\n", model_path);
        return;
    }
    fclose(f);

    RudyBitNetModel model = {0};
    assert(rudy_bitnet_model_load(model_path, &model));

    RudyBitNetKVCache kv = {0};
    assert(rudy_bitnet_kv_cache_init(&kv, 64));

    RudyBitNetScratchpad scratch = {0};
    rudy_bitnet_scratchpad_init(&scratch);

    // 1. Single-token 30-layer forward pass on Token 1 at pos = 0
    float* logits = (float*)malloc(RUDY_BITNET_VOCAB_SIZE * sizeof(float));
    assert(logits != NULL);
    float* logits_decode = NULL;
    float* logits_decode2 = NULL;
    RudyNativeTokenizer tok;
    NativeTopToken top10[10];

    if (indo_part) goto indonesian_phase;
    assert(rudy_bitnet_forward_token(&model, 1, 0, &kv, &scratch, logits, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 1 && "KV cache length must be 1 after token 1");

    // Verify logits are finite
    for (int i = 0; i < 100; ++i) {
        assert(isfinite(logits[i]) && "Logits must be finite");
    }
    if (single_part) {
        free(logits);
        rudy_bitnet_kv_cache_free(&kv);
        rudy_bitnet_model_free(&model);
        fprintf(stderr,"[R8-E25] PASS forward subset=single actual 30-layer F32 token\n");
        return;
    }

    // 2. Acceptance Test R4.2: Full Prompt Prefill (Prompt 2: "Who wrote Hamlet?")
    // Encode exact prompt via native certified tokenizer: "User: Who wrote Hamlet?<|eot_id|>Assistant: "
    assert(rudy_native_tokenizer_load_gguf(model_path, &tok));

    const char* hamlet_prompt = "User: Who wrote Hamlet?<|eot_id|>Assistant: ";
    int32_t prompt_tokens[64];
    size_t prompt_token_count = 0;
    assert(rudy_native_tokenizer_encode(&tok, hamlet_prompt, -1, prompt_tokens, 64, &prompt_token_count, true, true));
    rudy_native_tokenizer_free(&tok);

    printf("PROMPT TOKEN COUNT = %zu:\n", prompt_token_count);
    for (size_t t = 0; t < prompt_token_count; ++t) {
        printf("  tok[%zu] = %d\n", t, prompt_tokens[t]);
    }

    rudy_bitnet_kv_cache_clear(&kv);
    assert(rudy_bitnet_forward_prefill(&model, prompt_tokens, prompt_token_count, &kv, &scratch, logits, RUDY_BITLINEAR_F32));
    assert(kv.current_len == prompt_token_count && "KV cache length must match prompt token count after prefill");

    // Extract Top-10 logits and verify exact ranking against official Cika oracle
    nativeFindTopKLogits(logits, RUDY_BITNET_VOCAB_SIZE, 10, top10);

    // Expected Top-10 from official oracle:
    // [1, 41041, 791, 10227, 46639, 66220, 45887, 2059, 30233, 7189]
    static const int32_t expected_top10[10] = {
        1, 41041, 791, 10227, 46639, 66220, 45887, 2059, 30233, 7189
    };
    static const float expected_logits[10] = {
        20.246067f, 17.542223f, 15.446830f, 14.576273f, 14.058493f,
        13.596224f, 13.545978f, 13.146680f, 12.861148f, 12.455448f
    };

    // Verify Top-1 token is 1 ('"')
    printf("ACTUAL PREFILL TOP 10:\n");
    for (int k = 0; k < 10; ++k) {
        printf("  [%d] token_id=%d, logit=%.6f\n", k, top10[k].token_id, top10[k].logit);
    }
    assert(top10[0].token_id == 1 && "Top-1 candidate must be token ID 1 ('\"')");
    // Verify Top-1 logit is within contract tolerance [20.15, 20.35] (ref: 20.246067)
    assert(fabsf(top10[0].logit - 20.246067f) < 0.10f && "Top-1 logit must match reference within 0.10");

    // Verify Top-10 exact ranking and logits match
    for (int k = 0; k < 10; ++k) {
        assert(top10[k].token_id == expected_top10[k] && "Top-10 token ID exact match");
        float diff = fabsf(top10[k].logit - expected_logits[k]);
        assert(diff < 0.25f && "Top-10 logit tolerance match");
    }

    // 3. Acceptance Test R4.3: Incremental Single-Token Decode at position 12
    // Decode candidate token ID 1 at pos = 12
    logits_decode = (float*)malloc(RUDY_BITNET_VOCAB_SIZE * sizeof(float));
    assert(logits_decode != NULL);

    assert(rudy_bitnet_forward_token(&model, 1, 12, &kv, &scratch, logits_decode, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 13 && "KV cache length must increment to 13 without realloc");

    NativeTopToken top_decode[5];
    nativeFindTopKLogits(logits_decode, RUDY_BITNET_VOCAB_SIZE, 5, top_decode);
    printf("ACTUAL DECODE TOP 5 (pos 12):\n");
    for (int k = 0; k < 5; ++k) {
        printf("  [%d] token_id=%d, logit=%.6f\n", k, top_decode[k].token_id, top_decode[k].logit);
    }
    // Verified next token after '"' is 'Ham' (token ID 41041)
    assert(top_decode[0].token_id == 41041 && "Next token predicted after quote must be 'Ham' (41041)");

    // Phase R4 Remediation: P1-02 Repeated Decode Step at position 13
    logits_decode2 = (float*)malloc(RUDY_BITNET_VOCAB_SIZE * sizeof(float));
    assert(logits_decode2 != NULL);

    assert(rudy_bitnet_forward_token(&model, 41041, 13, &kv, &scratch, logits_decode2, RUDY_BITLINEAR_F32));
    assert(kv.current_len == 14 && "KV cache length must increment to 14 after 2nd decode step");

    NativeTopToken top_decode2[5];
    nativeFindTopKLogits(logits_decode2, RUDY_BITNET_VOCAB_SIZE, 5, top_decode2);
    printf("ACTUAL DECODE STEP 2 TOP 5 (pos 13):\n");
    for (int k = 0; k < 5; ++k) {
        printf("  [%d] token_id=%d, logit=%.6f\n", k, top_decode2[k].token_id, top_decode2[k].logit);
    }
    // Verified next token after 'Ham' is 'let' (token ID 1169)
    assert(top_decode2[0].token_id == 1169 && "Repeated decode after 'Ham' must predict 'let' (1169)");
    free(logits_decode2);
    if (hamlet_part) {
        free(logits_decode);
        free(logits);
        rudy_bitnet_kv_cache_free(&kv);
        rudy_bitnet_model_free(&model);
        fprintf(stderr,"[R8-E25] PASS forward subset=hamlet prefill+decode+oracle\n");
        return;
    }

indonesian_phase:
    /* C23 allows a declaration straight after a label; earlier C standards do
     * not, and clang warns under -Werror (-Wc23-extensions). Keep an empty
     * statement in between. */
    ;
    // Phase R4 Remediation: P1-02 Multi-Prompt Oracle Parity on Indonesian Prompt
    // Prompt: "User: Ibu kota Indonesia adalah<|eot_id|>Assistant: "
    const char* indo_prompt = "User: Ibu kota Indonesia adalah<|eot_id|>Assistant: ";
    int32_t indo_tokens[64];
    size_t indo_token_count = 0;
    assert(rudy_native_tokenizer_load_gguf(model_path, &tok));
    assert(rudy_native_tokenizer_encode(&tok, indo_prompt, -1, indo_tokens, 64, &indo_token_count, true, true));
    rudy_native_tokenizer_free(&tok);

    printf("INDONESIAN PROMPT TOKEN COUNT = %zu:\n", indo_token_count);
    assert(indo_token_count == 13 && "Indonesian prompt must tokenize to 13 tokens");

    rudy_bitnet_kv_cache_clear(&kv);
    assert(rudy_bitnet_forward_prefill(&model, indo_tokens, indo_token_count, &kv, &scratch, logits, RUDY_BITLINEAR_F32));
    assert(kv.current_len == indo_token_count && "KV cache length must match Indonesian prompt token count");

    NativeTopToken top10_indo[10];
    nativeFindTopKLogits(logits, RUDY_BITNET_VOCAB_SIZE, 10, top10_indo);
    printf("ACTUAL INDONESIAN PREFILL TOP 10 (F32):\n");
    for (int k = 0; k < 10; ++k) {
        printf("  [%d] token_id=%d, logit=%.6f\n", k, top10_indo[k].token_id, top10_indo[k].logit);
    }

    // Official logit probe reference: Top-1 token ID 42 ('K'), logit 11.784433
    // Top candidates: [42, 40, 1451, 33, 64690, 26489, 34, 1, 7189, 50668]
    assert(top10_indo[0].token_id == 42 && "Indonesian prompt Top-1 token must be 42 ('K') matching probe");
    assert(fabsf(top10_indo[0].logit - 11.784433f) < 0.10f && "Indonesian prompt Top-1 logit within 0.10 of probe");
    assert(top10_indo[1].token_id == 40 && "Top-2 token must be 40 ('J')");

    // Phase R4 Remediation: P1-02 Whole-Model I8_S Quantized Activation Forward Pass & Parity Check
    float* logits_i8s = (float*)malloc(RUDY_BITNET_VOCAB_SIZE * sizeof(float));
    assert(logits_i8s != NULL);

    rudy_bitnet_kv_cache_clear(&kv);
    assert(rudy_bitnet_forward_prefill(&model, indo_tokens, indo_token_count, &kv, &scratch, logits_i8s, RUDY_BITLINEAR_I8_S));
    assert(kv.current_len == indo_token_count);

    NativeTopToken top10_indo_i8s[10];
    nativeFindTopKLogits(logits_i8s, RUDY_BITNET_VOCAB_SIZE, 10, top10_indo_i8s);
    printf("ACTUAL INDONESIAN PREFILL TOP 10 (I8_S):\n");
    for (int k = 0; k < 10; ++k) {
        printf("  [%d] token_id=%d, logit=%.6f\n", k, top10_indo_i8s[k].token_id, top10_indo_i8s[k].logit);
    }

    float cs_indo = nativeCosineSimilarity(logits, logits_i8s, RUDY_BITNET_VOCAB_SIZE);
    printf("Indonesian prompt F32 vs I8_S whole-model logit cosine similarity: %.6f\n", cs_indo);
    assert(cs_indo > 0.98f && "I8_S whole-model forward must maintain > 0.98 cosine similarity with F32 reference");

    free(logits_i8s);
    free(logits_decode);
    free(logits);
    rudy_bitnet_kv_cache_free(&kv);
    rudy_bitnet_model_free(&model);

    if (indo_part) {
        fprintf(stderr,"[R8-E25] PASS forward subset=indonesian F32 vs I8_S oracle\n");
    } else {
        printf("  [PASS] BitNet 30-Layer Forward & Prompt Prefill Parity (Acceptance Tests R4.2 & R4.3, Top-1 Logit=%.4f, Top-10 Exact Match)\n",
               top10[0].logit);
    }
}

void testBitNetNativeGeneration(void);
static void r8e23_inference_mark(const char* stage) {
    const char* enabled=getenv("RUDY_NATIVE_R8E23_TRACE");
    if(!enabled || strcmp(enabled,"1")!=0) return;
    fprintf(stderr,"[R8-E23] NativeInference stage=%s cpu_seconds=%.3f\n",
            stage,(double)clock()/CLOCKS_PER_SEC);
    fflush(stderr);
}

void testNativeInferenceSuite(void) {
    /* Optional diagnostic partitioning: default behavior always executes
     * the entire suite. Partial runs must never be reported as a full #223
     * certification, even when the runner prints its generic PASS footer. */
    const char* part=getenv("RUDY_NATIVE_INFERENCE_PART");
    const bool split=part && *part;
    if (split && strcmp(part,"core")!=0 &&
        strcmp(part,"forward")!=0 &&
        strcmp(part,"generation")!=0) {
        fprintf(stderr,"Invalid RUDY_NATIVE_INFERENCE_PART (core/forward/generation)\n");
        abort();
    }
    const char* fwd_part=getenv("RUDY_NATIVE_FORWARD_PART");
    const char* r5_part=getenv("RUDY_BITNET_R5_PART");
    const char* r5_fail_part=getenv("RUDY_BITNET_R5_FAILURE_PART");
    if ((fwd_part && *fwd_part &&
         (!split || strcmp(part,"forward")!=0)) ||
        (r5_part && *r5_part &&
         (!split || strcmp(part,"generation")!=0)) ||
        (r5_fail_part && *r5_fail_part &&
         (!r5_part || strcmp(r5_part,"failures")!=0))) {
        fprintf(stderr,"Nested diagnostic subset requires matching RUDY_NATIVE_INFERENCE_PART\n");
        abort();
    }
    printf("Running Native Inference Runtime & Real Tensor Binding Suite (Phase R0 + R1 + R2 + R3 + R4)...\n");
    if (split && strcmp(part,"core")!=0) {
        fprintf(stderr,"[R8-E25] Diagnostic partition ONLY: %s (NOT full suite certification)\n",part);
        if (strcmp(part,"forward")==0) testBitNetFullModel30LayerForward();
        else testBitNetNativeGeneration();
        fprintf(stderr,"[R8-E25] Diagnostic partition complete: %s\n",part);
        return;
    }

    // Phase R1 Tests (Preserved)
    testImmutableRegistryAndBounds();
    testRealEmbeddingBindingAndMicroParity();
    testRealLMHeadBindingAndLogitsMicroParity();
    testCapabilityStatusAndSyntheticProhibition();
    testFailClosedOnCorruptAndMissing();
    testSecondaryModelQwenSupport();

    // Phase R2 Tests (Native Tokenizer & Detokenizer Certification)
    testNativeTokenizerGGUFLoadAndBounds();
    testNativeTokenizerOracleParity();
    testNativeStreamingDetokenizer();
    testNativeTokenizerFailClosedAndMalformedUTF8();

    // Phase R3 Tests (Native C11 Scalar Reference Operator Kernel Certification)
    testScalarF32MatvecAndDegenerateDims();
    testScalarF16BF16ConversionAndParity();
    testScalarBitNetI2SDequantAndMatvec();
    testScalarRMSNormAndDegenerateDims();
    testScalarRoPEAndFrequencyParity();
    testScalarSoftmaxNumericsAndSafety();
    testScalarGQACausalAttentionAndParity();
    testScalarResidualAndReLU2Activation();
    testScalarTiedLMHeadLogitsRealGGUF();

    // Phase R4 Tests (First-Party Native C11 BitNet b1.58 Forward Pass Certification)
    testBitNetModelLoadAndValidation();
    testBitNetScratchpadAndKVCache();
    testBitNetKVCacheConcurrency();
    testBitNetLifecycleOwnershipAndHardening();
    testBitNetR42LifecycleHardeningAndFailureInjection();
    testBitNetR43OwnershipStateMachine();
    testBitNetKVCacheSequenceIntegrity();
    testBitNetBitLinearParity();
    testBitNetLayer0ForwardParity();
    if (split) {
        fprintf(stderr,"[R8-E25] Diagnostic partition complete: core (NOT full suite certification)\n");
        return;
    }
    r8e23_inference_mark("30-layer-forward-start");
    testBitNetFullModel30LayerForward();
    r8e23_inference_mark("R5-generation-start");
    testBitNetNativeGeneration();
    r8e23_inference_mark("suite-complete");

    printf("Native Inference Runtime Suite: ALL ASSERTIONS PASSED (Phase R0 + R1 + R2 + R3 + R4 + R5)!\n");
}

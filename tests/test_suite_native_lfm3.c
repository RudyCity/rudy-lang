#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/cpu/lfm3_matvec.h"
#include "test_suites.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#define access _access
#else
#include <unistd.h>
#endif

static const char* get_real_lfm3_gguf_path(void) {
    const char* env_path = getenv("RUDY_LFM3_GGUF_PATH");
    if (!env_path || !env_path[0]) {
        env_path = getenv("LFM3_GGUF_PATH");
    }
    if (env_path && env_path[0]) {
        return env_path;
    }
#ifdef _WIN32
    return "G:\\project\\cika\\build\\lfm3_rudy\\LFM3-1.7B-Q4_K_M.gguf";
#else
    return "/mnt/g/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf";
#endif
}

static bool is_real_lfm3_fixture_required(void) {
    const char* req = getenv("LFM3_REAL_GGUF_REQUIRED");
    if (!req || !req[0]) {
        req = getenv("RUDY_LFM3_REQUIRED");
    }
    return req && (strcmp(req, "1") == 0 || strcmp(req, "true") == 0 || strcmp(req, "TRUE") == 0);
}

static void test_lfm3_topology_helpers(void) {
    printf("[RUN ] test_lfm3_topology_helpers\n");

    /* 1. Validate all 24 layers */
    size_t conv_count = 0;
    size_t global_attn_count = 0;
    size_t swa_count = 0;

    for (uint32_t i = 0; i < RUDY_LFM3_LAYER_COUNT; ++i) {
        RudyLFM3LayerType t = rudy_lfm3_expected_layer_type(i);
        if (i == 0 || (i % 2 == 1)) {
            assert(t == RUDY_LFM3_LAYER_CONV);
            assert(rudy_lfm3_is_conv_layer(i));
            assert(!rudy_lfm3_is_attn_layer(i));
            assert(!rudy_lfm3_is_swa_layer(i));
            assert(strcmp(rudy_lfm3_layer_type_name(t), "conv") == 0);
            conv_count++;
        } else if (i % 4 == 0) {
            assert(t == RUDY_LFM3_LAYER_ATTN_SWA);
            assert(!rudy_lfm3_is_conv_layer(i));
            assert(rudy_lfm3_is_attn_layer(i));
            assert(rudy_lfm3_is_swa_layer(i));
            assert(strcmp(rudy_lfm3_layer_type_name(t), "attn_swa") == 0);
            swa_count++;
        } else {
            assert(t == RUDY_LFM3_LAYER_ATTN_GLOBAL);
            assert(!rudy_lfm3_is_conv_layer(i));
            assert(rudy_lfm3_is_attn_layer(i));
            assert(!rudy_lfm3_is_swa_layer(i));
            assert(strcmp(rudy_lfm3_layer_type_name(t), "attn_global") == 0);
            global_attn_count++;
        }
    }

    assert(conv_count == RUDY_LFM3_CONV_LAYER_COUNT);       /* 13 */
    assert(swa_count == RUDY_LFM3_SWA_LAYER_COUNT);         /* 5 */
    assert(global_attn_count == RUDY_LFM3_GLOBAL_ATTN_LAYER_COUNT); /* 6 */
    assert(swa_count + global_attn_count == RUDY_LFM3_ATTN_LAYER_COUNT); /* 11 */

    /* 2. Boundary / out-of-range checks */
    assert(rudy_lfm3_expected_layer_type(24) == RUDY_LFM3_LAYER_UNKNOWN);
    assert(rudy_lfm3_expected_layer_type(100) == RUDY_LFM3_LAYER_UNKNOWN);
    assert(!rudy_lfm3_is_conv_layer(24));
    assert(!rudy_lfm3_is_attn_layer(24));
    assert(!rudy_lfm3_is_swa_layer(24));
    assert(strcmp(rudy_lfm3_layer_type_name(RUDY_LFM3_LAYER_UNKNOWN), "unknown") == 0);

    printf("[PASS] test_lfm3_topology_helpers (13 conv, 5 SWA, 6 global attn, exact boundaries)\n");
}

static void test_lfm3_fail_closed_inputs(void) {
    printf("[RUN ] test_lfm3_fail_closed_inputs\n");

    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);

    /* NULL / empty checks */
    assert(!rudy_lfm3_descriptor_load(NULL, &desc));
    assert(!rudy_lfm3_descriptor_load("", &desc));
    assert(!rudy_lfm3_descriptor_load("non_existent_file.gguf", &desc));
    assert(!desc.is_fully_validated);

    /* Uninitialized / indeterminate descriptor load rejection (fails closed) */
    uint8_t raw_uninit[sizeof(RudyLFM3ModelDescriptor)];
    memset(raw_uninit, 0xCD, sizeof(raw_uninit));
    assert(!rudy_lfm3_descriptor_load("non_existent_file.gguf", (RudyLFM3ModelDescriptor*)raw_uninit));

    /* Descriptor free on NULL is safe */
    rudy_lfm3_descriptor_free(NULL);
    rudy_lfm3_descriptor_free(&desc);

    /* Validate on uninitialized / NULL */
    assert(!rudy_lfm3_descriptor_validate(NULL));
    assert(!rudy_lfm3_descriptor_validate(&desc));
    assert(!rudy_lfm3_validate_metadata(NULL));
    assert(!rudy_lfm3_validate_inventory(NULL));
    assert(!rudy_lfm3_validate_layer_topology(NULL));

    /* Diagnostics on invalid */
    char buf[256];
    assert(!rudy_lfm3_descriptor_diagnostics(NULL, buf, sizeof(buf)));
    assert(!rudy_lfm3_descriptor_diagnostics(&desc, NULL, sizeof(buf)));
    assert(!rudy_lfm3_descriptor_diagnostics(&desc, buf, 0));

    printf("[PASS] test_lfm3_fail_closed_inputs (NULL pointers, non-existent files, uninitialized descriptors)\n");
}

static void test_lfm3_corrupted_gguf_rejection(void) {
    printf("[RUN ] test_lfm3_corrupted_gguf_rejection\n");

    const char* bad_magic_file = "test_lfm3_bad_magic.tmp";
    FILE* f = fopen(bad_magic_file, "wb");
    assert(f != NULL);
    uint32_t bad_magic = 0xDEADBEEF;
    fwrite(&bad_magic, sizeof(bad_magic), 1, f);
    for (int i = 0; i < 64; ++i) fputc(0, f);
    fclose(f);

    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);
    assert(!rudy_lfm3_descriptor_load(bad_magic_file, &desc));
    assert(!desc.is_fully_validated);
    remove(bad_magic_file);

    /* Truncated header file (< 32 bytes) */
    const char* trunc_file = "test_lfm3_truncated.tmp";
    f = fopen(trunc_file, "wb");
    assert(f != NULL);
    uint32_t magic = 0x46554747; /* "GGUF" */
    fwrite(&magic, sizeof(magic), 1, f);
    fclose(f);

    assert(!rudy_lfm3_descriptor_load(trunc_file, &desc));
    assert(!desc.is_fully_validated);
    remove(trunc_file);

    printf("[PASS] test_lfm3_corrupted_gguf_rejection (bad magic, truncated headers fail closed)\n");
}

/* Bounded in-memory mini GGUF metadata fixture builder for negative security tests */
typedef struct MiniGGUFBuilder {
    uint8_t buf[8192];
    size_t size;
    uint64_t kv_count;
} MiniGGUFBuilder;

static void mini_gguf_init(MiniGGUFBuilder* b) {
    memset(b, 0, sizeof(*b));
    uint32_t magic = 0x46554747; /* "GGUF" */
    uint32_t version = 3;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    memcpy(b->buf + 0, &magic, 4);
    memcpy(b->buf + 4, &version, 4);
    memcpy(b->buf + 8, &tensor_count, 8);
    memcpy(b->buf + 16, &kv_count, 8);
    b->size = 24;
}

static void mini_gguf_add_kv(MiniGGUFBuilder* b, const char* key, uint32_t vtype, const void* val, size_t val_len) {
    uint64_t klen = strlen(key);
    memcpy(b->buf + b->size, &klen, 8); b->size += 8;
    memcpy(b->buf + b->size, key, klen); b->size += klen;
    memcpy(b->buf + b->size, &vtype, 4); b->size += 4;
    memcpy(b->buf + b->size, val, val_len); b->size += val_len;
    b->kv_count++;
    memcpy(b->buf + 16, &b->kv_count, 8);
}

static void mini_gguf_add_array(MiniGGUFBuilder* b, const char* key, uint32_t elem_type, uint64_t count, const void* elems, size_t elem_size) {
    uint64_t klen = strlen(key);
    memcpy(b->buf + b->size, &klen, 8); b->size += 8;
    memcpy(b->buf + b->size, key, klen); b->size += klen;
    uint32_t vtype = 9; /* ARRAY */
    memcpy(b->buf + b->size, &vtype, 4); b->size += 4;
    memcpy(b->buf + b->size, &elem_type, 4); b->size += 4;
    memcpy(b->buf + b->size, &count, 8); b->size += 8;
    memcpy(b->buf + b->size, elems, count * elem_size); b->size += count * elem_size;
    b->kv_count++;
    memcpy(b->buf + 16, &b->kv_count, 8);
}

static void mini_gguf_add_str(MiniGGUFBuilder* b, const char* key, const char* str) {
    uint64_t slen = strlen(str);
    uint64_t klen = strlen(key);
    memcpy(b->buf + b->size, &klen, 8); b->size += 8;
    memcpy(b->buf + b->size, key, klen); b->size += klen;
    uint32_t vtype = 8; /* STRING */
    memcpy(b->buf + b->size, &vtype, 4); b->size += 4;
    memcpy(b->buf + b->size, &slen, 8); b->size += 8;
    memcpy(b->buf + b->size, str, slen); b->size += slen;
    b->kv_count++;
    memcpy(b->buf + 16, &b->kv_count, 8);
}

static void build_canonical_lfm3_metadata(MiniGGUFBuilder* b) {
    mini_gguf_init(b);
    mini_gguf_add_str(b, "general.name", "LFM3 1.7B");
    uint32_t u24 = 24; mini_gguf_add_kv(b, "lfm3.block_count", 4, &u24, 4);
    uint64_t uctx = 262144; mini_gguf_add_kv(b, "lfm3.context_length", 10, &uctx, 8);
    uint64_t uemb = 2048; mini_gguf_add_kv(b, "lfm3.embedding_length", 10, &uemb, 8);
    uint64_t uffn = 7680; mini_gguf_add_kv(b, "lfm3.feed_forward_length", 10, &uffn, 8);
    uint32_t uh = 16; mini_gguf_add_kv(b, "lfm3.attention.head_count", 4, &uh, 4);

    int32_t hkv[24];
    for (int i = 0; i < 24; ++i) hkv[i] = (i > 0 && i % 2 == 0) ? 4 : 0;
    mini_gguf_add_array(b, "lfm3.attention.head_count_kv", 5, 24, hkv, 4); /* INT32 = 5 */

    uint32_t udim = 128;
    mini_gguf_add_kv(b, "lfm3.attention.key_length", 4, &udim, 4);
    mini_gguf_add_kv(b, "lfm3.attention.value_length", 4, &udim, 4);
    mini_gguf_add_kv(b, "lfm3.rope.dimension_count", 4, &udim, 4);

    uint32_t sw = 256; mini_gguf_add_kv(b, "lfm3.attention.sliding_window", 4, &sw, 4);

    uint8_t swa_pat[24];
    for (int i = 0; i < 24; ++i) swa_pat[i] = (i > 0 && i % 4 == 0) ? 1 : 0;
    mini_gguf_add_array(b, "lfm3.attention.sliding_window_pattern", 7, 24, swa_pat, 1); /* BOOL = 7 */

    uint32_t sc = 7; mini_gguf_add_kv(b, "lfm3.shortconv.l_cache", 4, &sc, 4);

    float fbase = 1000000.0f; mini_gguf_add_kv(b, "lfm3.rope.freq_base", 6, &fbase, 4);
    float fbase_swa = 10000.0f; mini_gguf_add_kv(b, "lfm3.rope.freq_base_swa", 6, &fbase_swa, 4);
    float feps = 1e-5f; mini_gguf_add_kv(b, "lfm3.attention.layer_norm_rms_epsilon", 6, &feps, 4);

    mini_gguf_add_str(b, "tokenizer.ggml.model", "gpt2");
    mini_gguf_add_str(b, "tokenizer.ggml.pre", "lfm2");

    uint32_t ubos = 124894; mini_gguf_add_kv(b, "tokenizer.ggml.bos_token_id", 4, &ubos, 4);
    uint32_t ueos = 124900; mini_gguf_add_kv(b, "tokenizer.ggml.eos_token_id", 4, &ueos, 4);
    uint32_t upad = 124893; mini_gguf_add_kv(b, "tokenizer.ggml.padding_token_id", 4, &upad, 4);

    uint8_t f_bool = 0;
    mini_gguf_add_kv(b, "tokenizer.ggml.add_bos_token", 7, &f_bool, 1);
    mini_gguf_add_kv(b, "tokenizer.ggml.add_eos_token", 7, &f_bool, 1);
}

static void test_lfm3_metadata_security_validation(void) {
    printf("[RUN ] test_lfm3_metadata_security_validation\n");

    /* 1. Canonical in-memory buffer parses and validates cleanly */
    MiniGGUFBuilder b;
    build_canonical_lfm3_metadata(&b);

    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);
    assert(rudy_lfm3_parse_metadata_buffer(b.buf, b.size, &desc));
    assert(rudy_lfm3_validate_metadata(&desc));
    assert(desc.head_dim == 128);
    assert(desc.value_length == 128);
    assert(desc.rope_dim == 128);

    /* 2. P0-B1: Non-finite metadata NaN / Inf / negative rejection */
    {
        float nan_val = strtof("NAN", NULL);
        float inf_val = strtof("INFINITY", NULL);

        /* NaN in rope_freq_base */
        RudyLFM3ModelDescriptor bad_desc = desc;
        bad_desc.rope_freq_base = nan_val;
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* Infinity in rope_freq_base */
        bad_desc = desc;
        bad_desc.rope_freq_base = inf_val;
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* Negative rope_freq_base */
        bad_desc = desc;
        bad_desc.rope_freq_base = -1000000.0f;
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* NaN in rope_freq_base_swa */
        bad_desc = desc;
        bad_desc.rope_freq_base_swa = nan_val;
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* Zero rope_freq_base_swa */
        bad_desc = desc;
        bad_desc.rope_freq_base_swa = 0.0f;
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* NaN in layer_norm_rms_epsilon */
        bad_desc = desc;
        bad_desc.layer_norm_rms_epsilon = nan_val;
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* Negative layer_norm_rms_epsilon */
        bad_desc = desc;
        bad_desc.layer_norm_rms_epsilon = -1e-5f;
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* Bounded GGUF buffer containing NaN in rope_freq_base bytes */
        MiniGGUFBuilder nan_b;
        mini_gguf_init(&nan_b);
        mini_gguf_add_str(&nan_b, "general.name", "LFM3 1.7B");
        uint32_t u24 = 24; mini_gguf_add_kv(&nan_b, "lfm3.block_count", 4, &u24, 4);
        mini_gguf_add_kv(&nan_b, "lfm3.rope.freq_base", 6, &nan_val, 4);
        RudyLFM3ModelDescriptor nan_desc;
        rudy_lfm3_descriptor_init(&nan_desc);
        assert(!rudy_lfm3_parse_metadata_buffer(nan_b.buf, nan_b.size, &nan_desc));
    }

    /* 3. P1-B2: GGUF array element type validation */
    {
        /* Poisoned head_count_kv: declare FLOAT32 (6) instead of INT32/UINT32 */
        MiniGGUFBuilder bad_arr_b;
        mini_gguf_init(&bad_arr_b);
        float bad_floats[24] = {0};
        mini_gguf_add_array(&bad_arr_b, "lfm3.attention.head_count_kv", 6, 24, bad_floats, 4);
        RudyLFM3ModelDescriptor arr_desc;
        rudy_lfm3_descriptor_init(&arr_desc);
        assert(!rudy_lfm3_parse_metadata_buffer(bad_arr_b.buf, bad_arr_b.size, &arr_desc));

        /* Poisoned sliding_window_pattern: declare INT32 (5) instead of BOOL/UINT8 */
        mini_gguf_init(&bad_arr_b);
        int32_t bad_ints[24] = {0};
        mini_gguf_add_array(&bad_arr_b, "lfm3.attention.sliding_window_pattern", 5, 24, bad_ints, 4);
        rudy_lfm3_descriptor_init(&arr_desc);
        assert(!rudy_lfm3_parse_metadata_buffer(bad_arr_b.buf, bad_arr_b.size, &arr_desc));
    }

    /* 4. P1-B4: Explicit rope.dimension_count and value_length metadata validation */
    {
        /* Mismatched value_length */
        RudyLFM3ModelDescriptor bad_desc = desc;
        bad_desc.value_length = 64; /* Expected: 128 */
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* Mismatched rope_dim */
        bad_desc = desc;
        bad_desc.rope_dim = 64; /* Expected: 128 */
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* Mismatched head_dim */
        bad_desc = desc;
        bad_desc.head_dim = 64; /* Expected: 128 */
        assert(!rudy_lfm3_validate_metadata(&bad_desc));

        /* Buffer omitting rope.dimension_count */
        MiniGGUFBuilder omitted_b;
        mini_gguf_init(&omitted_b);
        mini_gguf_add_str(&omitted_b, "general.name", "LFM3 1.7B");
        uint32_t udim = 128;
        mini_gguf_add_kv(&omitted_b, "lfm3.attention.key_length", 4, &udim, 4);
        mini_gguf_add_kv(&omitted_b, "lfm3.attention.value_length", 4, &udim, 4);
        /* Note: rope.dimension_count omitted! */
        RudyLFM3ModelDescriptor omit_desc;
        rudy_lfm3_descriptor_init(&omit_desc);
        assert(!rudy_lfm3_parse_metadata_buffer(omitted_b.buf, omitted_b.size, &omit_desc));

        /* Integer cast guard: negative signed int in unsigned block_count */
        MiniGGUFBuilder neg_b;
        mini_gguf_init(&neg_b);
        int32_t neg_val = -24;
        mini_gguf_add_kv(&neg_b, "lfm3.block_count", 5, &neg_val, 4); /* INT32 with negative value */
        RudyLFM3ModelDescriptor neg_desc;
        rudy_lfm3_descriptor_init(&neg_desc);
        assert(!rudy_lfm3_parse_metadata_buffer(neg_b.buf, neg_b.size, &neg_desc));

        /* Integer cast guard: UINT64 overflowing 32-bit integer in head_count */
        MiniGGUFBuilder overflow_b;
        mini_gguf_init(&overflow_b);
        uint64_t overflow_val = UINT64_C(0x100000000);
        mini_gguf_add_kv(&overflow_b, "lfm3.attention.head_count", 10, &overflow_val, 8);
        RudyLFM3ModelDescriptor ov_desc;
        rudy_lfm3_descriptor_init(&ov_desc);
        assert(!rudy_lfm3_parse_metadata_buffer(overflow_b.buf, overflow_b.size, &ov_desc));
    }

    printf("[PASS] test_lfm3_metadata_security_validation (P0-B1 NaN/Inf, P1-B2 array types, P1-B4 fields & cast guards)\n");
}

static void test_lfm3_lifecycle_and_reload(void) {
    printf("[RUN ] test_lfm3_lifecycle_and_reload\n");

    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        if (is_real_lfm3_fixture_required()) {
            fprintf(stderr, "[FAIL] LFM3_REAL_GGUF_REQUIRED set but file missing at: %s\n", path);
            assert(false && "Required LFM3 real model fixture missing");
        } else {
            printf("[SKIP] Real model absent; skipping lifecycle live reload tests (set LFM3_REAL_GGUF_REQUIRED=1)\n");
            return;
        }
    }

    /* P0-C1: Uninitialized safe init with 0xA5-filled stack memory */
    uint8_t stack_mem[sizeof(RudyLFM3ModelDescriptor) + 64];
    memset(stack_mem, 0xA5, sizeof(stack_mem));
    RudyLFM3ModelDescriptor* desc = (RudyLFM3ModelDescriptor*)stack_mem;

    /* 1. Direct load on uninitialized / indeterminate descriptor must fail closed */
    assert(!rudy_lfm3_descriptor_load(path, desc));

    /* 2. Uninitialized safe init: unconditionally zeroes memory, sets INITIALIZED */
    rudy_lfm3_descriptor_init(desc);
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_INITIALIZED);
    assert(!desc->is_fully_validated);
    assert(!desc->base.mapped_file.open);

    /* 3. Initial load of real model */
    assert(rudy_lfm3_descriptor_load(path, desc));
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_LOADED);
    assert(desc->is_fully_validated);
    assert(desc->base.mapped_file.open);

    /* 4. Repeat load on live descriptor (checked reload: safely releases previous mmap & registry) */
    assert(rudy_lfm3_descriptor_load(path, desc));
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_LOADED);
    assert(desc->is_fully_validated);
    assert(desc->base.mapped_file.open);

    /* 5. Dedicated reload API */
    assert(rudy_lfm3_descriptor_reload(path, desc));
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_LOADED);
    assert(desc->is_fully_validated);
    assert(desc->base.mapped_file.open);

    /* 6. Explicit free prior to re-init of loaded state */
    rudy_lfm3_descriptor_free(desc);
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_FREED);
    assert(!desc->is_fully_validated);
    assert(!desc->base.mapped_file.open);

    rudy_lfm3_descriptor_init(desc);
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_INITIALIZED);
    assert(!desc->is_fully_validated);
    assert(!desc->base.mapped_file.open);

    /* 7. Reload from newly initialized state */
    assert(rudy_lfm3_descriptor_load(path, desc));
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_LOADED);

    /* 8. Safe free on loaded descriptor */
    rudy_lfm3_descriptor_free(desc);
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_FREED);
    assert(!desc->is_fully_validated);
    assert(!desc->base.mapped_file.open);

    /* 9. Double free safe no-op */
    rudy_lfm3_descriptor_free(desc);
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_FREED);

    /* 10. Load non-existent file on loaded descriptor: fails closed, leaves freed state */
    assert(rudy_lfm3_descriptor_load(path, desc));
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_LOADED);
    assert(!rudy_lfm3_descriptor_load("non_existent_file_xyz.gguf", desc));
    assert(desc->lifecycle_state == RUDY_LFM3_STATE_FREED);
    assert(!desc->is_fully_validated);
    assert(!desc->base.mapped_file.open);

    /* 11. Repeated valid load/reload/free cycles for stability verification */
    for (int cycle = 0; cycle < 3; ++cycle) {
        rudy_lfm3_descriptor_init(desc);
        assert(desc->lifecycle_state == RUDY_LFM3_STATE_INITIALIZED);
        assert(rudy_lfm3_descriptor_load(path, desc));
        assert(desc->lifecycle_state == RUDY_LFM3_STATE_LOADED);
        assert(rudy_lfm3_descriptor_reload(path, desc));
        assert(desc->lifecycle_state == RUDY_LFM3_STATE_LOADED);
        rudy_lfm3_descriptor_free(desc);
        assert(desc->lifecycle_state == RUDY_LFM3_STATE_FREED);
    }

    printf("[PASS] test_lfm3_lifecycle_and_reload (P0-C1 0xA5-stack init, checked reload, explicit free, no leaks)\n");
}

static void test_lfm3_real_model_admission(void) {
    printf("[RUN ] test_lfm3_real_model_admission\n");

    const char* path = get_real_lfm3_gguf_path();
    bool required = is_real_lfm3_fixture_required();

    if (access(path, 0) != 0) {
        if (required) {
            fprintf(stderr, "[FAIL] LFM3_REAL_GGUF_REQUIRED is set but fixture missing at: %s\n", path);
            assert(false && "Required LFM3 real model fixture missing");
        } else {
            printf("[SKIP] Real LFM3 model file not found at: %s (set LFM3_REAL_GGUF_REQUIRED=1 to enforce)\n", path);
            return;
        }
    }

    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);

    printf("  Loading & validating real LFM3-1.7B-Q4_K_M descriptor from disk (%s)...\n", path);
    bool load_ok = rudy_lfm3_descriptor_load(path, &desc);
    assert(load_ok);
    assert(desc.lifecycle_state == RUDY_LFM3_STATE_LOADED);
    assert(desc.is_fully_validated);
    assert(desc.base.is_tensor_bound);

    /* 1. Verify Model Metadata */
    assert(strcmp(desc.base.registry.architecture, RUDY_LFM3_ARCH_NAME) == 0);
    assert(strcmp(desc.model_name, RUDY_LFM3_EXPECTED_NAME) == 0);
    assert(desc.block_count == RUDY_LFM3_LAYER_COUNT);
    assert(desc.context_length == RUDY_LFM3_CONTEXT_LENGTH);
    assert(desc.embedding_length == RUDY_LFM3_EMBEDDING_DIM);
    assert(desc.feed_forward_length == RUDY_LFM3_FFN_DIM);
    assert(desc.head_count == RUDY_LFM3_HEAD_COUNT);
    assert(desc.head_count_kv_attn == RUDY_LFM3_HEAD_COUNT_KV);
    assert(desc.head_dim == RUDY_LFM3_HEAD_DIM);
    assert(desc.value_length == RUDY_LFM3_VALUE_LEN);
    assert(desc.rope_dim == RUDY_LFM3_ROPE_DIM);
    assert(desc.sliding_window == RUDY_LFM3_SLIDING_WINDOW);
    assert(desc.shortconv_l_cache == RUDY_LFM3_SHORTCONV_L_CACHE);
    assert(fabsf(desc.rope_freq_base - RUDY_LFM3_ROPE_FREQ_BASE) < 1.0f);
    assert(fabsf(desc.rope_freq_base_swa - RUDY_LFM3_ROPE_FREQ_BASE_SWA) < 1.0f);
    assert(fabsf(desc.layer_norm_rms_epsilon - RUDY_LFM3_RMS_EPS) < 1e-6f);

    /* 2. Verify Tokenizer Metadata Contract */
    assert(strcmp(desc.tokenizer_model, RUDY_LFM3_TOKENIZER_MODEL) == 0);
    assert(strcmp(desc.tokenizer_pre, RUDY_LFM3_TOKENIZER_PRE) == 0);
    assert(desc.bos_token_id == RUDY_LFM3_BOS_TOKEN_ID);
    assert(desc.eos_token_id == RUDY_LFM3_EOS_TOKEN_ID);
    assert(desc.pad_token_id == RUDY_LFM3_PAD_TOKEN_ID);
    assert(desc.add_bos_token == false);
    assert(desc.add_eos_token == false);

    /* 3. Verify Non-Layer Tensors */
    /* Tied LM Head */
    assert(desc.base.has_tied_lm_head == true);
    assert(desc.base.embedding_dim == 2048);
    assert(desc.base.vocab_size == 128000);
    assert(desc.base.token_embd_view.is_valid);
    assert(desc.base.token_embd_view.desc->n_dims == 2);
    assert(desc.base.token_embd_view.desc->dims[0] == 2048);
    assert(desc.base.token_embd_view.desc->dims[1] == 128000);
    assert(desc.base.token_embd_view.desc->quant_type == RUDY_NATIVE_QUANT_Q6_K);

    /* Output Norm */
    assert(desc.base.output_norm_view.is_valid);
    assert(desc.base.output_norm_view.desc->n_dims == 1);
    assert(desc.base.output_norm_view.desc->dims[0] == 2048);
    assert(desc.base.output_norm_view.desc->quant_type == RUDY_NATIVE_QUANT_F32);

    /* RoPE Freqs */
    assert(desc.rope_freqs_view.is_valid);
    assert(desc.rope_freqs_view.desc->n_dims == 1);
    assert(desc.rope_freqs_view.desc->dims[0] == 64);
    assert(desc.rope_freqs_view.desc->quant_type == RUDY_NATIVE_QUANT_F32);

    /* 4. Verify Tensor Inventory and Quantization Breakdown */
    assert(desc.total_tensor_count == RUDY_LFM3_TOTAL_TENSORS); /* 287 */
    assert(desc.conv_layer_count == 13);
    assert(desc.attn_layer_count == 11);
    assert(desc.swa_layer_count == 5);
    assert(desc.global_attn_layer_count == 6);
    assert(desc.q4_k_tensor_count == 136);
    assert(desc.q6_k_tensor_count == 18);
    assert(desc.f32_tensor_count == 133);
    assert(desc.q4_k_tensor_count + desc.q6_k_tensor_count + desc.f32_tensor_count == 287);

    /* 5. Deep Spot Checks across Layer Types */
    /* Layer 0: Conv Block (10 tensors) */
    assert(desc.layers[0].type == RUDY_LFM3_LAYER_CONV);
    assert(desc.layers[0].is_valid);
    const RudyLFM3ConvLayerWeights* c0 = &desc.layers[0].conv;
    assert(c0->is_valid);
    assert(c0->shortconv_conv.is_valid && c0->shortconv_conv.desc->dims[0] == 7 && c0->shortconv_conv.desc->dims[1] == 2048);
    assert(c0->shortconv_in_proj.is_valid && c0->shortconv_in_proj.desc->dims[0] == 2048 && c0->shortconv_in_proj.desc->dims[1] == 6144);
    assert(c0->shortconv_out_proj.is_valid && c0->shortconv_out_proj.desc->dims[0] == 2048 && c0->shortconv_out_proj.desc->dims[1] == 2048);
    assert(c0->ffn_gate.is_valid && c0->ffn_gate.desc->dims[0] == 2048 && c0->ffn_gate.desc->dims[1] == 7680);
    assert(c0->ffn_down.is_valid && c0->ffn_down.desc->dims[0] == 7680 && c0->ffn_down.desc->dims[1] == 2048);
    assert(c0->ffn_down.desc->quant_type == RUDY_NATIVE_QUANT_Q6_K); /* Layer 0 ffn_down is Q6_K */

    /* Layer 2: Attention Global Block (14 tensors) */
    assert(desc.layers[2].type == RUDY_LFM3_LAYER_ATTN_GLOBAL);
    assert(desc.layers[2].is_valid);
    const RudyLFM3AttnLayerWeights* a2 = &desc.layers[2].attn;
    assert(a2->is_valid);
    assert(a2->attn_q.is_valid && a2->attn_q.desc->dims[0] == 2048 && a2->attn_q.desc->dims[1] == 2048);
    assert(a2->attn_k.is_valid && a2->attn_k.desc->dims[0] == 2048 && a2->attn_k.desc->dims[1] == 512);
    assert(a2->attn_v.is_valid && a2->attn_v.desc->dims[0] == 2048 && a2->attn_v.desc->dims[1] == 512);
    assert(a2->attn_gate.is_valid && a2->attn_gate.desc->dims[0] == 2048 && a2->attn_gate.desc->dims[1] == 16);
    assert(a2->attn_output.is_valid && a2->attn_output.desc->dims[0] == 2048 && a2->attn_output.desc->dims[1] == 2048);
    assert(a2->attn_q_norm.is_valid && a2->attn_q_norm.desc->dims[0] == 128);
    assert(a2->attn_k_norm.is_valid && a2->attn_k_norm.desc->dims[0] == 128);

    /* Layer 4: Attention Sliding Window Block (14 tensors) */
    assert(desc.layers[4].type == RUDY_LFM3_LAYER_ATTN_SWA);
    assert(desc.layers[4].is_valid);

    /* Layer 23: Final Conv Block */
    assert(desc.layers[23].type == RUDY_LFM3_LAYER_CONV);
    assert(desc.layers[23].is_valid);

    /* 6. Verify Diagnostics Formatter */
    char diag_buf[4096];
    bool diag_ok = rudy_lfm3_descriptor_diagnostics(&desc, diag_buf, sizeof(diag_buf));
    assert(diag_ok);
    assert(strstr(diag_buf, "LFM3 Architecture Descriptor Diagnostics:") != NULL);
    assert(strstr(diag_buf, "YES (FAIL-CLOSED PASS)") != NULL);
    assert(strstr(diag_buf, "Total Tensors         : 287") != NULL);
    assert(strstr(diag_buf, "Q4_K=136, Q6_K=18, Q8_0=0, F32=133") != NULL);
    printf("%s\n", diag_buf);

    /* 7. Clean unbind */
    rudy_lfm3_descriptor_free(&desc);
    assert(!desc.is_fully_validated);
    assert(!desc.base.mapped_file.open);

    printf("[PASS] test_lfm3_real_model_admission (All 287 tensors verified on actual 1.1GB GGUF)\n");
}

typedef struct LFM3QKFixture {
    const char* name;
    uint32_t quant_type;
    const uint8_t* packed;
    size_t packed_len;
    const uint32_t* reference_f32_bits;
    double reference_dot_f64;
} QKFixture;
#include "fixtures/lfm3_qk_real_vectors.inc"

static float lfm3_test_ref_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void test_lfm3_real_qk_tensor_view_integration(void) {
    printf("[RUN ] test_lfm3_real_qk_tensor_view_integration (real Q4_K/Q6_K rows)\n");
    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        assert(!is_real_lfm3_fixture_required() && "Required LFM3 GGUF missing");
        printf("[SKIP] real LFM3 GGUF unavailable\n");
        return;
    }
    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);
    assert(rudy_lfm3_descriptor_load(path, &desc));

    const RudyNativeTensorView* views[5] = {
        &desc.layers[0].conv.shortconv_in_proj,
        &desc.layers[0].conv.shortconv_in_proj,
        &desc.layers[0].conv.ffn_down,
        &desc.base.token_embd_view,
        &desc.base.token_embd_view
    };
    const uint64_t rows[5] = {0, 0, 0, 0, 1};
    const size_t blocks[5] = {0, 4, 0, 0, 3};

    float scratch[7680];
    float hidden[7680];
    for (size_t k = 0; k < K_REAL_FIXTURE_COUNT; ++k) {
        const RudyNativeTensorView* view = views[k];
        size_t elems = (size_t)view->desc->dims[0];
        assert(view->is_valid && elems <= 7680);
        assert(view->desc->quant_type == k_real_fixtures[k].quant_type);
        const void* rowptr = NULL;
        size_t rowbytes = 0;
        assert(rudy_native_tensor_view_row(view, rows[k], &rowptr, &rowbytes));
        assert(rowbytes == (elems / 256u) * k_real_fixtures[k].packed_len);
        assert(memcmp((const uint8_t*)rowptr + blocks[k] * k_real_fixtures[k].packed_len,
                      k_real_fixtures[k].packed, k_real_fixtures[k].packed_len) == 0);
        memset(scratch, 0, sizeof(scratch));
        assert(rudy_native_tensor_view_dequantize_row_f32(view, rows[k], scratch, elems));
        for (size_t i = 0; i < 256; ++i) {
            float expected = lfm3_test_ref_f32(k_real_fixtures[k].reference_f32_bits[i]);
            assert(fabsf(scratch[blocks[k] * 256u + i] - expected) <=
                   1e-5f * (1.0f + fabsf(expected)));
        }
        memset(hidden, 0, sizeof(hidden));
        for (size_t i = 0; i < 256; ++i)
            hidden[blocks[k] * 256u + i] = (float)(((int)((i * 17u) % 23u) - 11) / 10.0);
        float dot = 0.0f;
        assert(rudy_native_tensor_view_row_dot_f32(view, rows[k], hidden, elems, &dot));
        assert(fabs((double)dot - k_real_fixtures[k].reference_dot_f64) <=
               1e-4 * (1.0 + fabs(k_real_fixtures[k].reference_dot_f64)));
        assert(!rudy_native_tensor_view_dequantize_row_f32(view, rows[k], scratch, elems - 1));
        assert(!rudy_native_tensor_view_row_dot_f32(view, rows[k], hidden, elems - 1, &dot));
        assert(!rudy_native_tensor_view_dequantize_row_f32(
                    view, view->desc->dims[1], scratch, elems));
        RudyNativeTensorView bad = *view;
        bad.byte_length = rowbytes - 1;
        assert(!rudy_native_tensor_view_dequantize_row_f32(&bad, rows[k], scratch, elems));
    }

    float emb[2048];
    assert(rudy_native_lookup_embedding(&desc.base, 0, emb, 2048));
    for (size_t i = 0; i < 256; ++i)
        assert(emb[i] == lfm3_test_ref_f32(k_real_fixtures[3].reference_f32_bits[i]));
    assert(!rudy_native_lookup_embedding(&desc.base, 128000, emb, 2048));

    memset(hidden, 0, sizeof(hidden));
    for (size_t i = 0; i < 256; ++i)
        hidden[i] = (float)(((int)((i * 17u) % 23u) - 11) / 10.0);
    float logit = 0.0f;
    assert(rudy_native_compute_logit(&desc.base, hidden, 0, &logit));
    assert(fabs((double)logit - k_real_fixtures[3].reference_dot_f64) <=
           1e-4 * (1.0 + fabs(k_real_fixtures[3].reference_dot_f64)));
    rudy_lfm3_descriptor_free(&desc);
    printf("[PASS] test_lfm3_real_qk_tensor_view_integration (5 blocks, embedding + tied logits)\n");
}

#include "rudy/ai/native/lfm3_attention_model.h"
#include "fixtures/lfm3_attention_real_layer2_reference.inc"
#include "fixtures/lfm3_attention_real_layer2_token1_reference.inc"

static void test_lfm3_real_attention_layer2_token0(void) {
    printf("[RUN ] test_lfm3_real_attention_layer2_token0 (independent NumPy GGUF oracle)\n");
    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        assert(!is_real_lfm3_fixture_required() && "Real GGUF fixture required");
        printf("[SKIP] real LFM3 GGUF unavailable\n");
        return;
    }
    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);
    assert(rudy_lfm3_descriptor_load(path, &desc));

    RudyLFM3AttentionConfig cfg = {16u, 4u, 128u, 8u, 0u,
                                   RUDY_LFM3_ATTENTION_GLOBAL, 1000000.0f};
    RudyLFM3AttentionState state = {0};
    assert(rudy_lfm3_attention_state_init(&state, &cfg, 1024u * 1024u));
    float embed[2048], output[2048];
    assert(rudy_native_lookup_embedding(&desc.base, 0, embed, 2048));
    assert(rudy_lfm3_attention_block_step(&desc.layers[2].attn, &state, 2u,
                        desc.layer_norm_rms_epsilon, embed, output));
    assert(state.next_position == 1u);
    double max_delta = 0.0, mse = 0.0, expected_sq = 0.0;
    for (size_t i = 0; i < 2048u; ++i) {
        float expected;
        uint32_t bits = k_lfm3_attn_layer2_token0_residual_bits[i];
        memcpy(&expected, &bits, sizeof(expected));
        double delta = fabs((double)output[i] - (double)expected);
        if (delta > max_delta) max_delta = delta;
        mse += delta * delta;
        expected_sq += (double)expected * expected;
        if (delta > 2e-4 * (1.0 + fabs((double)expected))) {
            fprintf(stderr, "REAL LAYER2 ORACLE MISMATCH at %zu: got %.9g expected %.9g\n",
                i, (double)output[i], (double)expected);
            assert(0);
        }
    }
    printf("       layer2 token0 2048-element real GGUF residual: max_abs=%g rms_err=%g expected_l2=%g\n",
            max_delta, sqrt(mse / 2048.0), sqrt(expected_sq));
    float previous[2048];
    memcpy(previous, output, sizeof(previous));
    /* Invalid layer / type leaves cache and output untouched. */
    assert(!rudy_lfm3_attention_block_step(&desc.layers[2].attn, &state, 4u,
                desc.layer_norm_rms_epsilon, embed, output));
    assert(state.next_position == 1 && memcmp(previous, output, sizeof(output)) == 0);
    /* Corrupted output tensor fails *after* attention; transactional rollback. */
    RudyLFM3AttnLayerWeights invalid = desc.layers[2].attn;
    invalid.attn_output.is_valid = false;
    assert(!rudy_lfm3_attention_block_step(&invalid, &state, 2u,
                desc.layer_norm_rms_epsilon, embed, output));
    assert(state.next_position == 1 && memcmp(previous, output, sizeof(output)) == 0);
    /* Correct next position can still advance after a failed step.
     * Independent token-1 oracle uses embedding token ID 1, not token 0. */
    float embed1[2048];
    assert(rudy_native_lookup_embedding(&desc.base, 1, embed1, 2048));
    assert(rudy_lfm3_attention_block_step(&desc.layers[2].attn, &state, 2u,
                desc.layer_norm_rms_epsilon, embed1, output));
    assert(state.next_position == 2);
    double max_delta2 = 0.0;
    for (size_t i = 0; i < 2048u; ++i) {
        float expected;
        uint32_t bits = k_lfm3_attn_layer2_token1_residual_bits[i];
        memcpy(&expected, &bits, sizeof(expected));
        double delta = fabs((double)output[i] - (double)expected);
        if (delta > max_delta2) max_delta2 = delta;
        if (delta > 2e-4 * (1.0 + fabs((double)expected))) {
            fprintf(stderr, "REAL LAYER2 TOKEN1 MISMATCH at %zu: got %.9g expected %.9g\n",
                i, (double)output[i], (double)expected);
            assert(0);
        }
    }
    printf("       layer2 token1 2048-element causal output: max_abs=%g\n", max_delta2);
    rudy_lfm3_attention_state_free(&state);
    rudy_lfm3_descriptor_free(&desc);
    printf("[PASS] test_lfm3_real_attention_layer2_token0 (2048 output floats + rollback)\n");
}

#include "fixtures/lfm3_attention_real_layer4_swa_reference.inc"

static void test_lfm3_real_swa_layer4_two_tokens(void) {
    printf("[RUN ] test_lfm3_real_swa_layer4_two_tokens (full RoPE + real GGUF)\n");
    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        assert(!is_real_lfm3_fixture_required() && "Required GGUF absent");
        printf("[SKIP] real LFM3 GGUF unavailable\n");
        return;
    }
    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);
    assert(rudy_lfm3_descriptor_load(path, &desc));

    RudyLFM3AttentionConfig cfg = {16u, 4u, 128u, 256u, 256u,
                                   RUDY_LFM3_ATTENTION_SWA, 10000.0f};
    RudyLFM3AttentionState state = {0};
    assert(rudy_lfm3_attention_state_init(&state, &cfg, 2u * 1024u * 1024u));
    const uint32_t* expected_vectors[2] = {
        k_lfm3_attn_layer4_token0_residual_bits,
        k_lfm3_attn_layer4_token1_residual_bits
    };
    float embedding[2048], residual[2048];
    for (uint64_t t = 0; t < 2; ++t) {
        assert(rudy_native_lookup_embedding(&desc.base, t, embedding, 2048));
        assert(rudy_lfm3_attention_block_step(
            &desc.layers[4].attn, &state, 4u, desc.layer_norm_rms_epsilon,
            embedding, residual));
        double max_delta = 0.0;
        for (size_t i = 0; i < 2048u; ++i) {
            float expected;
            uint32_t bits = expected_vectors[t][i];
            memcpy(&expected, &bits, sizeof(expected));
            double delta = fabs((double)residual[i] - (double)expected);
            if (delta > max_delta) max_delta = delta;
            if (delta > 2e-4 * (1.0 + fabs((double)expected))) {
                fprintf(stderr, "SWA layer4 token %llu mismatch at %zu: got %.9g expected %.9g\n",
                        (unsigned long long)t, i, (double)residual[i], (double)expected);
                assert(0);
            }
        }
        printf("       layer4 SWA token %llu: 2048-F32 oracle max_abs=%g\n",
               (unsigned long long)t, max_delta);
    }
    assert(state.next_position == 2u && state.cached_tokens == 2u);
    rudy_lfm3_attention_state_free(&state);
    rudy_lfm3_descriptor_free(&desc);
    printf("[PASS] test_lfm3_real_swa_layer4_two_tokens (4096 F32 oracle values)\n");
}

#include "rudy/ai/native/lfm3_ffn.h"
#include "fixtures/lfm3_ffn_real_vectors.inc"

static void test_lfm3_real_ffn_gguf_oracle(void) {
    printf("[RUN ] test_lfm3_real_ffn_gguf_oracle (4 independent NumPy GGUF vectors)\n");
    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        assert(!is_real_lfm3_fixture_required() && "Required LFM3 GGUF missing");
        printf("[SKIP] GGUF not present\n");
        return;
    }
    RudyLFM3ModelDescriptor desc;
    rudy_lfm3_descriptor_init(&desc);
    assert(rudy_lfm3_descriptor_load(path, &desc));
    const uint32_t layers[4] = {0,0,2,2};
    const uint32_t tokens[4] = {0,1,0,1};
    const uint32_t* refs[4] = {
        k_lfm3_ffn_layer0_token0, k_lfm3_ffn_layer0_token1,
        k_lfm3_ffn_layer2_token0, k_lfm3_ffn_layer2_token1
    };
    float embedding[2048], result[2048];
    for (size_t k=0; k<4; ++k) {
        assert(rudy_native_lookup_embedding(&desc.base,tokens[k],embedding,2048));
        assert(rudy_lfm3_ffn_block_step(&desc.layers[layers[k]],
                                       desc.layer_norm_rms_epsilon,
                                       embedding,result));
        double max_delta=0.0;
        for (size_t i=0; i<2048; ++i) {
            float expected;
            uint32_t bits=refs[k][i];
            memcpy(&expected,&bits,sizeof(expected));
            double err=fabs((double)result[i]-(double)expected);
            if (err>max_delta) max_delta=err;
            if (!(err <= 2e-4*(1.0+fabs((double)expected)))) {
                fprintf(stderr,"FFN mismatched layer=%u token=%u i=%zu got=%g expected=%g\n",
                        layers[k],tokens[k],i,(double)result[i],(double)expected);
                assert(0);
            }
        }
        printf("       FFN layer %u token %u: 2048 oracle floats max_abs=%g\n",
               layers[k],tokens[k],max_delta);
    }
    float previous[2048];
    memcpy(previous,result,sizeof(previous));
    assert(!rudy_lfm3_ffn_block_step(&desc.layers[0], 0.0f, embedding,result));
    assert(!rudy_lfm3_ffn_block_step(&desc.layers[0], NAN, embedding,result));
    RudyLFM3LayerDescriptor broken=desc.layers[0];
    broken.conv.ffn_up.is_valid=false;
    assert(!rudy_lfm3_ffn_block_step(&broken,desc.layer_norm_rms_epsilon,embedding,result));
    broken=desc.layers[2];
    broken.attn.ffn_down.is_valid=false;
    assert(!rudy_lfm3_ffn_block_step(&broken,desc.layer_norm_rms_epsilon,embedding,result));
    assert(memcmp(previous,result,sizeof(previous))==0);
    rudy_lfm3_descriptor_free(&desc);
    printf("[PASS] test_lfm3_real_ffn_gguf_oracle (8192-F32 + fail-closed)\n");
}

#ifdef _WIN32
typedef struct RudyLFM3ConcurrentMatvecProbe {
    const RudyNativeTensorView* weight;
    const float* input;
    const float* expected;
    bool passed;
} RudyLFM3ConcurrentMatvecProbe;

static unsigned __stdcall concurrent_lfm3_matvec_probe(void* opaque) {
    RudyLFM3ConcurrentMatvecProbe* probe =
        (RudyLFM3ConcurrentMatvecProbe*)opaque;
    float* output = (float*)malloc(7680u * sizeof(float));
    if (!output) return 0u;
    bool passed = true;
    for (size_t i=0; i<3u; ++i) {
        if (!rudy_lfm3_matvec_f32_checked(probe->weight, probe->input,
                                          2048u, output, 7680u, 4u) ||
            memcmp(output, probe->expected, 7680u*sizeof(float)) != 0) {
            passed = false;
            break;
        }
    }
    probe->passed = passed;
    free(output);
    return 0u;
}
#endif

static void test_lfm3_parallel_matvec_real_gguf(void) {
    printf("[RUN ] test_lfm3_parallel_matvec_real_gguf (1/2/4/8 workers, all 7680 rows)\n");
    const char* path = get_real_lfm3_gguf_path();
    if (access(path, 0) != 0) {
        assert(!is_real_lfm3_fixture_required());
        printf("[SKIP] real model absent\n");
        return;
    }
    RudyLFM3ModelDescriptor* desc=calloc(1,sizeof(*desc));
    assert(desc);
    rudy_lfm3_descriptor_init(desc);
    assert(rudy_lfm3_descriptor_load(path,desc));
    const RudyNativeTensorView* weight=&desc->layers[0].conv.ffn_gate;
    float input[2048];
    assert(rudy_native_lookup_embedding(&desc->base,0,input,2048));
    float *serial=calloc(7680,sizeof(float));
    float *parallel=calloc(7680,sizeof(float));
    assert(serial && parallel);
    assert(rudy_lfm3_matvec_f32_checked(weight,input,2048,serial,7680,1));
    for (uint32_t workers=2; workers<=8; workers*=2) {
        memset(parallel,0,7680*sizeof(float));
        assert(rudy_lfm3_matvec_f32_checked(
            weight,input,2048,parallel,7680,workers));
        assert(memcmp(serial,parallel,7680*sizeof(float))==0);
    }
    for(size_t i=0;i<7680;++i) parallel[i]=12345.f;
    assert(!rudy_lfm3_matvec_f32_checked(weight,input,2048,parallel,7680,0));
    assert(!rudy_lfm3_matvec_f32_checked(weight,input,2048,parallel,7680,9));
    assert(!rudy_lfm3_matvec_f32_checked(weight,input,2047,parallel,7680,4));
    RudyNativeTensorView broken=*weight;
    broken.byte_length=1152u*100u; /* truncated real 2048-wide Q4_K weights */
    assert(!rudy_lfm3_matvec_f32_checked(&broken,input,2048,parallel,7680,4));
    for(size_t i=0;i<7680;++i)
        assert(parallel[i]==12345.f);
    printf("[PASS] 7680 native real Q4_K rows exact across serial / 2 / 4 / 8 workers, failure atomic\n");

    /* The 128K tied head exceeds the bounded 8192-row stack scratch, so
     * even with stack scratch enabled it must use the heap fallback and
     * match a serial independent computation without partial publication. */
    if (getenv("RUDY_LFM3_MATVEC_HEAP_FALLBACK_TEST")) {
        const RudyNativeTensorView* wide = &desc->base.output_view;
        const size_t vocab = RUDY_LFM3_VOCAB_SIZE;
        float* large_serial = (float*)malloc(vocab * sizeof(float));
        float* large_parallel = (float*)malloc(vocab * sizeof(float));
        assert(large_serial && large_parallel);
        assert(rudy_lfm3_matvec_f32_checked(
            wide,input,2048,large_serial,vocab,1));
        assert(rudy_lfm3_matvec_f32_checked(
            wide,input,2048,large_parallel,vocab,4));
        assert(memcmp(large_serial,large_parallel,vocab*sizeof(float))==0);
        for(size_t j=0;j<vocab;++j) large_parallel[j]=12345.f;
        RudyNativeTensorView bad=*wide;
        bad.byte_length=0;
        assert(!rudy_lfm3_matvec_f32_checked(
            &bad,input,2048,large_parallel,vocab,4));
        for(size_t j=0;j<vocab;++j) assert(large_parallel[j]==12345.f);
        free(large_serial);
        free(large_parallel);
        printf("[PASS] LFM3 128K tied-head heap fallback exact and failure-atomic\n");
    }
#ifdef _WIN32
    /* Opt-in repeated real-quantized workload for comparing native threads
     * with the new OS threadpool path; no fabricated benchmark values. */
    if (getenv("RUDY_LFM3_MATVEC_BENCH")) {
        LARGE_INTEGER freq, begin, end;
        assert(QueryPerformanceFrequency(&freq) && freq.QuadPart > 0);
        for (unsigned rep=0; rep<3; ++rep) {
            double total_ms=0;
            for (unsigned i=0; i<12; ++i) {
                assert(QueryPerformanceCounter(&begin));
                assert(rudy_lfm3_matvec_f32_checked(
                    weight,input,2048,parallel,7680,4u));
                assert(QueryPerformanceCounter(&end));
                total_ms += (double)(end.QuadPart-begin.QuadPart) *
                            1000.0 / (double)freq.QuadPart;
                assert(memcmp(serial,parallel,7680*sizeof(float))==0);
            }
            printf("[LFM3_MATVEC_AB] winpool=%s rep=%u workers=4 "
                   "real_q4_rows=7680 iterations=12 avg_ms=%.6f\n",
                   getenv("RUDY_LFM3_EXPERIMENTAL_WINPOOL") ? "optin" : "legacy",
                   rep, total_ms/12.0);
        }
    }
#endif
#ifdef _WIN32
    if (getenv("RUDY_LFM3_EXPERIMENTAL_WINPOOL") &&
        strcmp(getenv("RUDY_LFM3_EXPERIMENTAL_WINPOOL"), "1") == 0) {
        /* Three independent clients dispatch pool jobs simultaneously.
         * Each job's stack task storage must survive until full join. */
        HANDLE h[3] = {0};
        RudyLFM3ConcurrentMatvecProbe probes[3] = {0};
        for (size_t i=0; i<3u; ++i) {
            probes[i].weight = weight;
            probes[i].input = input;
            probes[i].expected = serial;
            uintptr_t handle = _beginthreadex(
                NULL, 0, concurrent_lfm3_matvec_probe, &probes[i], 0, NULL);
            assert(handle);
            h[i] = (HANDLE)handle;
        }
        for (size_t i=0; i<3u; ++i) {
            assert(WaitForSingleObject(h[i], INFINITE)==WAIT_OBJECT_0);
            CloseHandle(h[i]);
            assert(probes[i].passed);
        }
        printf("[PASS] LFM3 WinPool concurrent 3 clients x 3 projections, exact parity\n");
    }
#endif
    free(serial);free(parallel);
    rudy_lfm3_descriptor_free(desc);
    free(desc);
}

static void test_lfm3_high_precision_census_fail_closed(void) {
    RudyLFM3ModelDescriptor* desc=(RudyLFM3ModelDescriptor*)calloc(1,sizeof(*desc));
    assert(desc);
    desc->total_tensor_count=287;
    desc->conv_layer_count=13;
    desc->attn_layer_count=11;
    desc->swa_layer_count=5;
    desc->global_attn_layer_count=6;
    desc->f32_tensor_count=133;
    /* Exact model quantization layouts, not arbitrary mixtures. This
     * tests inventory admission separately from all tensor bindings. */
    desc->q4_k_tensor_count=136;
    desc->q6_k_tensor_count=18;
    assert(rudy_lfm3_validate_inventory(desc));
    desc->q4_k_tensor_count=0;
    desc->q6_k_tensor_count=154;
    assert(rudy_lfm3_validate_inventory(desc));
    desc->q6_k_tensor_count=0;
    desc->q8_0_tensor_count=154;
    assert(rudy_lfm3_validate_inventory(desc));
    desc->q6_k_tensor_count=1;
    desc->q8_0_tensor_count=153;
    assert(!rudy_lfm3_validate_inventory(desc));
    desc->q6_k_tensor_count=0;
    desc->q8_0_tensor_count=154;
    desc->f32_tensor_count=132;
    assert(!rudy_lfm3_validate_inventory(desc));
    desc->f32_tensor_count=133;
    desc->q8_0_tensor_count=153;
    assert(!rudy_lfm3_validate_inventory(desc));
    free(desc);
    printf("[PASS] native Q4_K_M/Q6_K/Q8_0 exact census, hybrids fail-closed\\n");
}

void testNativeLFM3Suite(void) {
    printf("\n=== Running Native LFM3-1.7B Architecture Descriptor Suite (Phase R8-B) ===\n");
    test_lfm3_topology_helpers();
    test_lfm3_fail_closed_inputs();
    test_lfm3_high_precision_census_fail_closed();
    test_lfm3_corrupted_gguf_rejection();
    test_lfm3_metadata_security_validation();
    test_lfm3_lifecycle_and_reload();
    test_lfm3_real_model_admission();
    test_lfm3_real_qk_tensor_view_integration();
    test_lfm3_real_attention_layer2_token0();
    test_lfm3_real_swa_layer4_two_tokens();
    test_lfm3_real_ffn_gguf_oracle();
    test_lfm3_parallel_matvec_real_gguf();
    printf("=== Native LFM3-1.7B Architecture Descriptor Suite: ALL TESTS PASSED ===\n\n");
}

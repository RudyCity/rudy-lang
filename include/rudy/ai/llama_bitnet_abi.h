#ifndef RUDY_LLAMA_BITNET_ABI_H
#define RUDY_LLAMA_BITNET_ABI_H

/*
 * ABI adapter for the Microsoft BitNet fork pinned by the Cika research
 * project (BitNet 0b341e58 / llama.cpp 390c30775).
 *
 * IMPORTANT: These structs intentionally do NOT reuse the bundled llama.h
 * definitions. The BitNet fork passes model/context parameter structs by
 * value, and its layout differs from Rudy's bundled llama.cpp. Mixing those
 * layouts silently shifts fields and can turn ctx_type into an invalid value.
 *
 * This adapter is opt-in only via RUDY_LLAMA_ABI=bitnet-b158.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct llama_model;
struct llama_context;

typedef bool (*RudyBitnetProgressCallback)(float progress, void * user_data);
typedef bool (*RudyBitnetAbortCallback)(void * data);
typedef bool (*RudyBitnetSchedEvalCallback)(void * t, bool ask, void * user_data);

typedef struct RudyBitnetModelParams {
    void ** devices;
    const void * tensor_buft_overrides;

    int32_t n_gpu_layers;
    int32_t split_mode;

    int32_t main_gpu;
    const float * tensor_split;

    RudyBitnetProgressCallback progress_callback;
    void * progress_callback_user_data;

    const void * kv_overrides;

    bool vocab_only;
    bool use_mmap;
    bool use_direct_io;
    bool use_mlock;
    bool check_tensors;
    bool use_extra_bufts;
    bool no_host;
    bool no_alloc;
} RudyBitnetModelParams;

typedef struct RudyBitnetContextParams {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;
    uint32_t n_outputs_max;

    int32_t n_threads;
    int32_t n_threads_batch;

    int32_t ctx_type;
    int32_t rope_scaling_type;
    int32_t pooling_type;
    int32_t attention_type;
    int32_t flash_attn_type;

    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    float defrag_thold;

    RudyBitnetSchedEvalCallback cb_eval;
    void * cb_eval_user_data;

    int32_t type_k;
    int32_t type_v;

    RudyBitnetAbortCallback abort_callback;
    void * abort_callback_data;

    bool embeddings;
    bool offload_kqv;
    bool no_perf;
    bool op_offload;
    bool swa_full;
    bool kv_unified;

    void * samplers;
    size_t n_samplers;

    struct llama_context * ctx_other;
} RudyBitnetContextParams;

typedef RudyBitnetModelParams (*pfn_rudy_bitnet_model_default_params)(void);
typedef struct llama_model * (*pfn_rudy_bitnet_model_load_from_file)(
    const char * path,
    RudyBitnetModelParams params);

typedef RudyBitnetContextParams (*pfn_rudy_bitnet_context_default_params)(void);
typedef struct llama_context * (*pfn_rudy_bitnet_init_from_model)(
    struct llama_model * model,
    RudyBitnetContextParams params);

#endif

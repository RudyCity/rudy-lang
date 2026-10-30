#ifndef RUDY_LLAMA_BITNET_LEGACY_ABI_H
#define RUDY_LLAMA_BITNET_LEGACY_ABI_H

/*
 * ABI adapter for the Microsoft BitNet / llama.cpp snapshot that matches the
 * April 23 2025 microsoft/bitnet-b1.58-2B-4T GGUF.
 *
 * BitNet repo: c17d1c5d77c48af7d6fb29c9f28a3da0277fc394
 * llama.cpp:   5eb47b72106e3b35f10e8befa616a9241242b226
 *
 * This ABI is intentionally separate from the newer BitNet adapter. Several
 * structs are passed by value and changed layout after 2025.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct llama_model;
struct llama_context;
struct llama_sampler;

typedef int32_t RudyBitnetLegacyToken;
typedef int32_t RudyBitnetLegacyPos;
typedef int32_t RudyBitnetLegacySeqId;

typedef bool (*RudyBitnetLegacyProgressCallback)(float progress, void * user_data);
typedef bool (*RudyBitnetLegacyAbortCallback)(void * data);
typedef bool (*RudyBitnetLegacySchedEvalCallback)(void * t, bool ask, void * user_data);

typedef struct RudyBitnetLegacyModelParams {
    int32_t n_gpu_layers;
    int32_t split_mode;
    int32_t main_gpu;
    const float * tensor_split;
    const char * rpc_servers;
    RudyBitnetLegacyProgressCallback progress_callback;
    void * progress_callback_user_data;
    const void * kv_overrides;
    bool vocab_only;
    bool use_mmap;
    bool use_mlock;
    bool check_tensors;
} RudyBitnetLegacyModelParams;

typedef struct RudyBitnetLegacyContextParams {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t n_threads;
    int32_t n_threads_batch;

    int32_t rope_scaling_type;
    int32_t pooling_type;
    int32_t attention_type;

    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    float defrag_thold;

    RudyBitnetLegacySchedEvalCallback cb_eval;
    void * cb_eval_user_data;

    int32_t type_k;
    int32_t type_v;

    bool logits_all;
    bool embeddings;
    bool offload_kqv;
    bool flash_attn;
    bool no_perf;

    RudyBitnetLegacyAbortCallback abort_callback;
    void * abort_callback_data;
} RudyBitnetLegacyContextParams;

typedef struct RudyBitnetLegacyBatch {
    int32_t n_tokens;
    RudyBitnetLegacyToken * token;
    float * embd;
    RudyBitnetLegacyPos * pos;
    int32_t * n_seq_id;
    RudyBitnetLegacySeqId ** seq_id;
    int8_t * logits;
    RudyBitnetLegacyPos all_pos_0;
    RudyBitnetLegacyPos all_pos_1;
    RudyBitnetLegacySeqId all_seq_id;
} RudyBitnetLegacyBatch;

typedef struct RudyBitnetLegacySamplerChainParams {
    bool no_perf;
} RudyBitnetLegacySamplerChainParams;

typedef RudyBitnetLegacyModelParams (*pfn_rudy_bitnet_legacy_model_default_params)(void);
typedef struct llama_model * (*pfn_rudy_bitnet_legacy_load_model_from_file)(
    const char * path,
    RudyBitnetLegacyModelParams params);

typedef RudyBitnetLegacyContextParams (*pfn_rudy_bitnet_legacy_context_default_params)(void);
typedef struct llama_context * (*pfn_rudy_bitnet_legacy_new_context_with_model)(
    struct llama_model * model,
    RudyBitnetLegacyContextParams params);

typedef int32_t (*pfn_rudy_bitnet_legacy_n_vocab)(const struct llama_model * model);
typedef int32_t (*pfn_rudy_bitnet_legacy_n_ctx_train)(const struct llama_model * model);
typedef int32_t (*pfn_rudy_bitnet_legacy_n_embd)(const struct llama_model * model);
typedef int32_t (*pfn_rudy_bitnet_legacy_n_layer)(const struct llama_model * model);
typedef int32_t (*pfn_rudy_bitnet_legacy_n_head)(const struct llama_model * model);

typedef int32_t (*pfn_rudy_bitnet_legacy_tokenize)(
    const struct llama_model * model,
    const char * text,
    int32_t text_len,
    RudyBitnetLegacyToken * tokens,
    int32_t n_tokens_max,
    bool add_special,
    bool parse_special);

typedef int32_t (*pfn_rudy_bitnet_legacy_token_to_piece)(
    const struct llama_model * model,
    RudyBitnetLegacyToken token,
    char * buf,
    int32_t length,
    int32_t lstrip,
    bool special);

typedef bool (*pfn_rudy_bitnet_legacy_token_is_eog)(
    const struct llama_model * model,
    RudyBitnetLegacyToken token);

typedef RudyBitnetLegacyBatch (*pfn_rudy_bitnet_legacy_batch_get_one)(
    RudyBitnetLegacyToken * tokens,
    int32_t n_tokens,
    RudyBitnetLegacyPos pos_0,
    RudyBitnetLegacySeqId seq_id);

typedef int32_t (*pfn_rudy_bitnet_legacy_decode)(
    struct llama_context * ctx,
    RudyBitnetLegacyBatch batch);

typedef void (*pfn_rudy_bitnet_legacy_kv_cache_clear)(struct llama_context * ctx);
typedef bool (*pfn_rudy_bitnet_legacy_kv_cache_seq_rm)(
    struct llama_context * ctx,
    RudyBitnetLegacySeqId seq_id,
    RudyBitnetLegacyPos p0,
    RudyBitnetLegacyPos p1);

typedef struct llama_sampler * (*pfn_rudy_bitnet_legacy_sampler_chain_init)(
    RudyBitnetLegacySamplerChainParams params);

#endif

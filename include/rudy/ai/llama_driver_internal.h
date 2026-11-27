#ifndef RUDY_LLAMA_DRIVER_INTERNAL_H
#define RUDY_LLAMA_DRIVER_INTERNAL_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/ai/llama_engine.h"
#include "rudy/ai/llama_bitnet_abi.h"
#include "rudy/ai/llama_bitnet_legacy_abi.h"
#include "rudy/core/dynlib.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE DllHandle;
/* B-6: the working directory must never choose the DLL. Bare names resolve
 * from the OS directories; paths are made absolute before the load. */
#define LOAD_LIB(name) ((DllHandle)rudyLoadLibrarySafe((name), 0))
#define GET_SYM(h, name) GetProcAddress(h, name)
#define FREE_LIB(h) FreeLibrary(h)
#else
#include <dlfcn.h>
typedef void* DllHandle;
#define LOAD_LIB(name) rudyLoadLibrarySafe((name), RTLD_LAZY)
#define GET_SYM(h, name) dlsym(h, name)
#define FREE_LIB(h) dlclose(h)
#endif

#ifdef GGUF_MAGIC
#undef GGUF_MAGIC
#endif
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4115) /* gguf_context: named type definition in parentheses in third-party llama.h */
#endif
#include "llama.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

// =============================================================================
// Function Pointer Types
// =============================================================================

typedef void (*pfn_llama_backend_init)(void);
typedef void (*pfn_llama_backend_free)(void);
typedef struct llama_model_params (*pfn_llama_model_default_params)(void);
typedef struct llama_model* (*pfn_llama_model_load_from_file)(const char* path, struct llama_model_params params);
typedef void (*pfn_llama_model_free)(struct llama_model* model);
typedef const struct llama_vocab* (*pfn_llama_model_get_vocab)(const struct llama_model* model);
typedef int32_t (*pfn_llama_vocab_n_tokens)(const struct llama_vocab* vocab);
typedef int32_t (*pfn_llama_model_n_ctx_train)(const struct llama_model* model);
typedef int32_t (*pfn_llama_model_n_embd)(const struct llama_model* model);
typedef int32_t (*pfn_llama_model_n_layer)(const struct llama_model* model);
typedef int32_t (*pfn_llama_model_n_head)(const struct llama_model* model);
typedef uint64_t (*pfn_llama_model_n_params)(const struct llama_model* model);
typedef int32_t (*pfn_llama_model_desc)(const struct llama_model* model, char* buf, size_t buf_size);
typedef uint64_t (*pfn_llama_model_size)(const struct llama_model* model);

typedef struct llama_context_params (*pfn_llama_context_default_params)(void);
typedef struct llama_context* (*pfn_llama_init_from_model)(struct llama_model* model, struct llama_context_params params);
typedef void (*pfn_llama_free)(struct llama_context* ctx);
typedef size_t (*pfn_llama_state_get_size)(struct llama_context* ctx);
typedef size_t (*pfn_llama_state_get_data)(struct llama_context* ctx, uint8_t* dst, size_t size);
typedef size_t (*pfn_llama_state_set_data)(struct llama_context* ctx, const uint8_t* src, size_t size);

typedef int32_t (*pfn_llama_tokenize)(const struct llama_vocab* vocab, const char* text, int32_t text_len, llama_token* tokens, int32_t n_tokens_max, bool add_special, bool parse_special);
typedef int32_t (*pfn_llama_token_to_piece)(const struct llama_vocab* vocab, llama_token token, char* buf, int32_t length, int32_t lstrip, bool special);

typedef struct llama_sampler* (*pfn_llama_sampler_init_greedy)(void);
typedef struct llama_sampler* (*pfn_llama_sampler_init_dist)(uint32_t seed);
typedef struct llama_sampler* (*pfn_llama_sampler_init_top_k)(int32_t k);
typedef struct llama_sampler* (*pfn_llama_sampler_init_top_p)(float p, size_t min_keep);
typedef struct llama_sampler* (*pfn_llama_sampler_init_temp)(float t);
typedef struct llama_sampler* (*pfn_llama_sampler_init_min_p)(float p, size_t min_keep);
typedef struct llama_sampler* (*pfn_llama_sampler_init_penalties)(int32_t n_vocab, int32_t penalty_last_n, float penalty_repeat, float penalty_freq, float penalty_present);
typedef struct llama_sampler* (*pfn_llama_sampler_init_grammar)(const struct llama_vocab* vocab, const char* grammar_str, const char* grammar_root);
typedef struct llama_sampler* (*pfn_llama_sampler_chain_init)(struct llama_sampler_chain_params params);
typedef void (*pfn_llama_sampler_chain_add)(struct llama_sampler* chain, struct llama_sampler* smpl);
typedef llama_token (*pfn_llama_sampler_sample)(struct llama_sampler* smpl, struct llama_context* ctx, int32_t idx);
typedef void (*pfn_llama_sampler_accept)(struct llama_sampler* smpl, llama_token token);
typedef void (*pfn_llama_sampler_free)(struct llama_sampler* smpl);

typedef struct llama_batch (*pfn_llama_batch_get_one)(llama_token* tokens, int32_t n_tokens);
typedef int32_t (*pfn_llama_decode)(struct llama_context* ctx, struct llama_batch batch);
typedef float* (*pfn_llama_get_logits_ith)(struct llama_context* ctx, int32_t i);
typedef bool (*pfn_llama_vocab_is_eog)(const struct llama_vocab* vocab, llama_token token);
typedef llama_memory_t (*pfn_llama_get_memory)(const struct llama_context* ctx);
typedef void (*pfn_llama_memory_clear)(llama_memory_t mem, bool data);
typedef bool (*pfn_llama_memory_seq_rm)(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1);
typedef float* (*pfn_llama_get_embeddings)(struct llama_context* ctx);
typedef struct llama_perf_context_data (*pfn_llama_perf_context)(const struct llama_context* ctx);
typedef void (*pfn_llama_perf_context_reset)(struct llama_context* ctx);
typedef void (*pfn_llama_log_set)(void* callback, void* user_data);

typedef struct llama_adapter_lora* (*pfn_llama_adapter_lora_init)(struct llama_model* model, const char* path_lora);
typedef int32_t (*pfn_llama_set_adapters_lora)(struct llama_context* ctx, struct llama_adapter_lora** adapters, size_t n_adapters, float* scales);
typedef void (*pfn_llama_adapter_lora_free)(struct llama_adapter_lora* adapter);

// =============================================================================
// Driver State Struct
// =============================================================================

typedef struct LlamaDriver {
    bool isChecked;
    bool isDllLoaded;
    DllHandle dll;

    pfn_llama_backend_init backend_init;
    pfn_llama_backend_free backend_free;

    bool useBitnetB158Abi;
    pfn_rudy_bitnet_model_default_params bitnet_model_default_params;
    pfn_rudy_bitnet_model_load_from_file bitnet_model_load_from_file;
    pfn_rudy_bitnet_context_default_params bitnet_context_default_params;
    pfn_rudy_bitnet_init_from_model bitnet_init_from_model;

    bool useBitnetB158LegacyAbi;
    pfn_rudy_bitnet_legacy_model_default_params bitnet_legacy_model_default_params;
    pfn_rudy_bitnet_legacy_load_model_from_file bitnet_legacy_load_model_from_file;
    pfn_rudy_bitnet_legacy_context_default_params bitnet_legacy_context_default_params;
    pfn_rudy_bitnet_legacy_new_context_with_model bitnet_legacy_new_context_with_model;
    pfn_rudy_bitnet_legacy_n_vocab bitnet_legacy_n_vocab;
    pfn_rudy_bitnet_legacy_n_ctx_train bitnet_legacy_n_ctx_train;
    pfn_rudy_bitnet_legacy_n_embd bitnet_legacy_n_embd;
    pfn_rudy_bitnet_legacy_n_layer bitnet_legacy_n_layer;
    pfn_rudy_bitnet_legacy_n_head bitnet_legacy_n_head;
    pfn_rudy_bitnet_legacy_tokenize bitnet_legacy_tokenize;
    pfn_rudy_bitnet_legacy_token_to_piece bitnet_legacy_token_to_piece;
    pfn_rudy_bitnet_legacy_token_is_eog bitnet_legacy_token_is_eog;
    pfn_rudy_bitnet_legacy_batch_get_one bitnet_legacy_batch_get_one;
    pfn_rudy_bitnet_legacy_decode bitnet_legacy_decode;
    pfn_rudy_bitnet_legacy_kv_cache_clear bitnet_legacy_kv_cache_clear;
    pfn_rudy_bitnet_legacy_kv_cache_seq_rm bitnet_legacy_kv_cache_seq_rm;

    pfn_llama_model_default_params model_default_params;
    pfn_llama_model_load_from_file model_load_from_file;
    pfn_llama_model_free model_free;
    pfn_llama_model_get_vocab model_get_vocab;
    pfn_llama_vocab_n_tokens vocab_n_tokens;
    pfn_llama_model_n_ctx_train model_n_ctx_train;
    pfn_llama_model_n_embd model_n_embd;
    pfn_llama_model_n_layer model_n_layer;
    pfn_llama_model_n_head model_n_head;
    pfn_llama_model_n_params model_n_params;
    pfn_llama_model_desc model_desc;
    pfn_llama_model_size model_size;

    pfn_llama_context_default_params context_default_params;
    pfn_llama_init_from_model init_from_model;
    pfn_llama_free context_free;
    pfn_llama_state_get_size state_get_size;
    pfn_llama_state_get_data state_get_data;
    pfn_llama_state_set_data state_set_data;
    pfn_llama_get_memory get_memory;
    pfn_llama_memory_clear memory_clear;
    pfn_llama_memory_seq_rm memory_seq_rm;
    pfn_llama_get_embeddings get_embeddings;
    pfn_llama_perf_context perf_context;
    pfn_llama_perf_context_reset perf_context_reset;

    pfn_llama_tokenize tokenize;
    pfn_llama_token_to_piece token_to_piece;
    pfn_llama_batch_get_one batch_get_one;
    pfn_llama_decode decode;
    pfn_llama_get_logits_ith get_logits_ith;
    pfn_llama_vocab_is_eog vocab_is_eog;

    pfn_llama_sampler_chain_init sampler_chain_init;
    pfn_llama_sampler_chain_add sampler_chain_add;
    pfn_llama_sampler_init_greedy sampler_init_greedy;
    pfn_llama_sampler_init_dist sampler_init_dist;
    pfn_llama_sampler_init_top_k sampler_init_top_k;
    pfn_llama_sampler_init_top_p sampler_init_top_p;
    pfn_llama_sampler_init_min_p sampler_init_min_p;
    pfn_llama_sampler_init_temp sampler_init_temp;
    pfn_llama_sampler_init_penalties sampler_init_penalties;
    pfn_llama_sampler_init_grammar sampler_init_grammar;
    pfn_llama_sampler_sample sampler_sample;
    pfn_llama_sampler_accept sampler_accept;
    pfn_llama_sampler_free sampler_free;

    pfn_llama_adapter_lora_init adapter_lora_init;
    pfn_llama_set_adapters_lora set_adapters_lora;
    pfn_llama_adapter_lora_free adapter_lora_free;

    pfn_llama_log_set log_set;
} LlamaDriver;

extern LlamaDriver g_llama;

void initLlamaDriver(void);
char* wrapChatML(const char* prompt);
void llamaLogFilterTrampoline(int level, const char* text, void* user_data);

#endif // RUDY_LLAMA_DRIVER_INTERNAL_H

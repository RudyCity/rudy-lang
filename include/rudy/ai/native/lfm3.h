#ifndef RUDY_AI_NATIVE_LFM3_H
#define RUDY_AI_NATIVE_LFM3_H

#include "rudy/ai/native/model.h"
#include "rudy/ai/native/tensor.h"
#include "rudy/ai/native/tokenizer.h"
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical LFM3-1.7B Architecture Constants (Phase R8-B Contract) */
#define RUDY_LFM3_ARCH_NAME                "lfm3"
#define RUDY_LFM3_EXPECTED_NAME            "LFM3 1.7B"
#define RUDY_LFM3_LAYER_COUNT              24
#define RUDY_LFM3_TOTAL_TENSORS            287
#define RUDY_LFM3_CONV_LAYER_COUNT         13
#define RUDY_LFM3_ATTN_LAYER_COUNT         11
#define RUDY_LFM3_SWA_LAYER_COUNT          5
#define RUDY_LFM3_GLOBAL_ATTN_LAYER_COUNT  6

#define RUDY_LFM3_EMBEDDING_DIM            2048
#define RUDY_LFM3_FFN_DIM                  7680
#define RUDY_LFM3_CONTEXT_LENGTH           262144
#define RUDY_LFM3_HEAD_COUNT               16
#define RUDY_LFM3_HEAD_COUNT_KV            4
#define RUDY_LFM3_HEAD_DIM                 128
#define RUDY_LFM3_VALUE_LEN                128
#define RUDY_LFM3_ROPE_DIM                 128
#define RUDY_LFM3_ROPE_FREQ_BASE           1000000.0f
#define RUDY_LFM3_ROPE_FREQ_BASE_SWA       10000.0f
#define RUDY_LFM3_RMS_EPS                  1e-5f
#define RUDY_LFM3_SLIDING_WINDOW           256

#define RUDY_LFM3_SHORTCONV_L_CACHE        7
#define RUDY_LFM3_SHORTCONV_CHANNELS       2048
#define RUDY_LFM3_SHORTCONV_IN_PROJ_DIM    6144
#define RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM   2048

#define RUDY_LFM3_VOCAB_SIZE               128000
#define RUDY_LFM3_BOS_TOKEN_ID             124894
#define RUDY_LFM3_EOS_TOKEN_ID             124900
#define RUDY_LFM3_PAD_TOKEN_ID             124893

#define RUDY_LFM3_TOKENIZER_MODEL          "gpt2"
#define RUDY_LFM3_TOKENIZER_PRE            "lfm2"

/* Layer Block Classification */
typedef enum RudyLFM3LayerType {
    RUDY_LFM3_LAYER_UNKNOWN     = 0,
    RUDY_LFM3_LAYER_CONV        = 1, /* Short convolution hybrid block */
    RUDY_LFM3_LAYER_ATTN_GLOBAL = 2, /* Global attention block */
    RUDY_LFM3_LAYER_ATTN_SWA    = 3  /* Sliding-window attention block (w=256) */
} RudyLFM3LayerType;

/* Lifecycle state for safe descriptor reload without leaks or uninitialized derefs */
typedef enum RudyLFM3LifecycleState {
    RUDY_LFM3_STATE_UNINITIALIZED = 0,
    RUDY_LFM3_STATE_INITIALIZED   = 0x4C464D31, /* 'LFM1' */
    RUDY_LFM3_STATE_LOADED        = 0x4C464D32, /* 'LFM2' */
    RUDY_LFM3_STATE_FREED         = 0x4C464D33  /* 'LFM3' */
} RudyLFM3LifecycleState;

/* Weights for one Short Convolution Block (10 tensors) */
typedef struct RudyLFM3ConvLayerWeights {
    uint32_t layer_idx;
    RudyNativeTensorView attn_norm;            /* blk.L.attn_norm.weight: F32, [2048] */
    RudyNativeTensorView shortconv_in_proj;    /* blk.L.shortconv.in_proj.weight: Q4_K, [2048, 6144] */
    RudyNativeTensorView shortconv_conv;       /* blk.L.shortconv.conv.weight: F32, [7, 2048] */
    RudyNativeTensorView shortconv_out_proj;   /* blk.L.shortconv.out_proj.weight: Q4_K, [2048, 2048] */
    RudyNativeTensorView post_attention_norm;  /* blk.L.post_attention_norm.weight: F32, [2048] */
    RudyNativeTensorView ffn_norm;             /* blk.L.ffn_norm.weight: F32, [2048] */
    RudyNativeTensorView ffn_gate;             /* blk.L.ffn_gate.weight: Q4_K, [2048, 7680] */
    RudyNativeTensorView ffn_up;               /* blk.L.ffn_up.weight: Q4_K, [2048, 7680] */
    RudyNativeTensorView ffn_down;             /* blk.L.ffn_down.weight: Q4_K or Q6_K, [7680, 2048] */
    RudyNativeTensorView post_ffw_norm;        /* blk.L.post_ffw_norm.weight: F32, [2048] */
    bool is_valid;
} RudyLFM3ConvLayerWeights;

/* Weights for one Attention Block (14 tensors, Global or SWA) */
typedef struct RudyLFM3AttnLayerWeights {
    uint32_t layer_idx;
    RudyLFM3LayerType type;                    /* RUDY_LFM3_LAYER_ATTN_GLOBAL or RUDY_LFM3_LAYER_ATTN_SWA */
    RudyNativeTensorView attn_norm;            /* blk.L.attn_norm.weight: F32, [2048] */
    RudyNativeTensorView attn_q;               /* blk.L.attn_q.weight: Q4_K, [2048, 2048] */
    RudyNativeTensorView attn_q_norm;          /* blk.L.attn_q_norm.weight: F32, [128] */
    RudyNativeTensorView attn_k;               /* blk.L.attn_k.weight: Q4_K, [2048, 512] */
    RudyNativeTensorView attn_k_norm;          /* blk.L.attn_k_norm.weight: F32, [128] */
    RudyNativeTensorView attn_v;               /* blk.L.attn_v.weight: Q4_K or Q6_K, [2048, 512] */
    RudyNativeTensorView attn_gate;            /* blk.L.attn_gate.weight: Q4_K, [2048, 16] */
    RudyNativeTensorView attn_output;          /* blk.L.attn_output.weight: Q4_K, [2048, 2048] */
    RudyNativeTensorView post_attention_norm;  /* blk.L.post_attention_norm.weight: F32, [2048] */
    RudyNativeTensorView ffn_norm;             /* blk.L.ffn_norm.weight: F32, [2048] */
    RudyNativeTensorView ffn_gate;             /* blk.L.ffn_gate.weight: Q4_K, [2048, 7680] */
    RudyNativeTensorView ffn_up;               /* blk.L.ffn_up.weight: Q4_K, [2048, 7680] */
    RudyNativeTensorView ffn_down;             /* blk.L.ffn_down.weight: Q4_K or Q6_K, [7680, 2048] */
    RudyNativeTensorView post_ffw_norm;        /* blk.L.post_ffw_norm.weight: F32, [2048] */
    bool is_valid;
} RudyLFM3AttnLayerWeights;

/* Generic Layer Descriptor */
typedef struct RudyLFM3LayerDescriptor {
    uint32_t layer_idx;
    RudyLFM3LayerType type;
    union {
        RudyLFM3ConvLayerWeights conv;
        RudyLFM3AttnLayerWeights attn;
    };
    bool is_valid;
} RudyLFM3LayerDescriptor;

/* Complete First-Party Native LFM3-1.7B Model Architecture Descriptor */
typedef struct RudyLFM3ModelDescriptor {
    /* Underlying mapped file & canonical model binding */
    RudyNativeModelBinding base;

    /* Extra non-layer tensors */
    RudyNativeTensorView rope_freqs_view;      /* rope_freqs.weight: F32, [64] */

    /* Model Metadata parsed directly from GGUF */
    char model_name[128];                      /* e.g. "LFM3 1.7B" */
    uint32_t block_count;                      /* Expected: 24 */
    uint64_t context_length;                   /* Expected: 262144 */
    uint64_t embedding_length;                 /* Expected: 2048 */
    uint64_t feed_forward_length;              /* Expected: 7680 */
    uint32_t head_count;                       /* Expected: 16 */
    uint32_t head_count_kv_attn;               /* Expected: 4 */
    uint32_t head_dim;                         /* Expected: 128 (from lfm3.attention.key_length) */
    uint32_t value_length;                     /* Expected: 128 (from lfm3.attention.value_length) */
    uint32_t rope_dim;                         /* Expected: 128 (from lfm3.rope.dimension_count) */
    float rope_freq_base;                      /* Expected: 1000000.0f */
    float rope_freq_base_swa;                  /* Expected: 10000.0f */
    float layer_norm_rms_epsilon;              /* Expected: ~1e-5f */
    uint32_t sliding_window;                   /* Expected: 256 */
    uint32_t shortconv_l_cache;                /* Expected: 7 */

    /* Tokenizer Contract parsed from GGUF */
    char tokenizer_model[32];                  /* Expected: "gpt2" */
    char tokenizer_pre[32];                    /* Expected: "lfm2" */
    int64_t bos_token_id;                      /* Expected: 124894 */
    int64_t eos_token_id;                      /* Expected: 124900 */
    int64_t pad_token_id;                      /* Expected: 124893 */
    bool add_bos_token;                        /* Expected: false */
    bool add_eos_token;                        /* Expected: false */

    /* Layer Blocks */
    RudyLFM3LayerDescriptor layers[RUDY_LFM3_LAYER_COUNT];

    /* Inventory and Quantization Counts */
    size_t total_tensor_count;                 /* Expected: 287 */
    size_t conv_layer_count;                   /* Expected: 13 */
    size_t attn_layer_count;                   /* Expected: 11 */
    size_t swa_layer_count;                    /* Expected: 5 */
    size_t global_attn_layer_count;            /* Expected: 6 */
    size_t q4_k_tensor_count;                  /* Expected: 136 */
    size_t q6_k_tensor_count;                  /* Q4_K_M: 18; Q6_K variant: 154 */
    size_t q8_0_tensor_count;                  /* Q8_0 variant: 154 */
    size_t f32_tensor_count;                   /* Expected: 133 */

    /* Lifecycle tracking */
    RudyLFM3LifecycleState lifecycle_state;

    /* Fail-closed verification flag: true ONLY if all 287 tensors and metadata strictly validate */
    bool is_fully_validated;
} RudyLFM3ModelDescriptor;

/* Topology queries */
RudyLFM3LayerType rudy_lfm3_expected_layer_type(uint32_t layer_idx);
bool rudy_lfm3_is_conv_layer(uint32_t layer_idx);
bool rudy_lfm3_is_attn_layer(uint32_t layer_idx);
bool rudy_lfm3_is_swa_layer(uint32_t layer_idx);
const char* rudy_lfm3_layer_type_name(RudyLFM3LayerType type);

/* Model Descriptor Lifecycle Contract:
 * - rudy_lfm3_descriptor_init(desc):
 *     Initializes an uninitialized descriptor (e.g. stack or heap allocated) to clean zero state.
 *     Safe on arbitrary uninitialized memory; never reads fields before zeroing.
 *     Sets lifecycle_state = RUDY_LFM3_STATE_INITIALIZED.
 *     If desc was previously LOADED, caller MUST explicitly call rudy_lfm3_descriptor_free(desc)
 *     prior to re-init to ensure previous memory mappings and OS handles are released.
 * - rudy_lfm3_descriptor_load(path, desc):
 *     Requires desc to be previously initialized via rudy_lfm3_descriptor_init (or FREED).
 *     If desc is currently LOADED, performs a checked reload by safely freeing the previous
 *     model resources first. If desc is uninitialized or in an invalid state, fails closed (returns false).
 * - rudy_lfm3_descriptor_reload(path, desc):
 *     Convenience wrapper for checked reload. Requires an initialized/loaded descriptor.
 * - rudy_lfm3_descriptor_free(desc):
 *     Releases mapped file and registry resources if in LOADED state (or open).
 *     Zeroes the descriptor struct and transitions lifecycle_state to RUDY_LFM3_STATE_FREED.
 *     Safe idempotent no-op on already-freed or initialized descriptors.
 *     Calling free on uninitialized memory without prior init is invalid usage.
 */
void rudy_lfm3_descriptor_init(RudyLFM3ModelDescriptor* desc);
bool rudy_lfm3_descriptor_load(const char* path, RudyLFM3ModelDescriptor* desc);
bool rudy_lfm3_descriptor_reload(const char* path, RudyLFM3ModelDescriptor* desc);
void rudy_lfm3_descriptor_free(RudyLFM3ModelDescriptor* desc);

/* Explicit Architecture Validation (fail-closed) */
bool rudy_lfm3_descriptor_validate(const RudyLFM3ModelDescriptor* desc);
bool rudy_lfm3_validate_metadata(const RudyLFM3ModelDescriptor* desc);
bool rudy_lfm3_validate_inventory(const RudyLFM3ModelDescriptor* desc);
bool rudy_lfm3_validate_layer_topology(const RudyLFM3ModelDescriptor* desc);

/* In-memory metadata parser (bounded buffer / zero-TOCTOU) */
bool rudy_lfm3_parse_metadata_buffer(const void* buf, size_t size, RudyLFM3ModelDescriptor* desc);

/* Human-readable diagnostic dump */
bool rudy_lfm3_descriptor_diagnostics(const RudyLFM3ModelDescriptor* desc, char* out_buf, size_t buf_size);

/* ChatML message struct for LFM3 chat templating */
typedef struct RudyLFM3ChatMessage {
    const char* role;       /* "system", "user", "assistant" */
    const char* content;    /* Main message content */
    const char* thinking;   /* Optional thinking/reasoning content (or NULL) */
} RudyLFM3ChatMessage;

/* Phase R8-C Native First-Party LFM3 Tokenizer & ChatML API */
bool rudy_lfm3_tokenizer_load(const char* gguf_path, RudyNativeTokenizer* out_tok);
bool rudy_lfm3_tokenizer_load_descriptor(const RudyLFM3ModelDescriptor* desc, RudyNativeTokenizer* out_tok);
bool rudy_lfm3_apply_chat_template(const RudyLFM3ChatMessage* messages,
                                  size_t message_count,
                                  bool add_generation_prompt,
                                  bool enable_thinking,
                                  char* out_buf,
                                  size_t out_cap,
                                  size_t* out_len);
bool rudy_lfm3_format_generation_prompt(char* out_buf,
                                       size_t out_cap,
                                       size_t* out_len,
                                       bool enable_thinking);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_NATIVE_LFM3_H */

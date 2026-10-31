#ifndef RUDY_AI_NATIVE_BITNET_H
#define RUDY_AI_NATIVE_BITNET_H

#include "rudy/ai/native/model.h"
#include "rudy/ai/native/tensor.h"
#include "rudy/ai/native/cpu/scalar.h"

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_BITNET_LAYER_COUNT 30
#define RUDY_BITNET_EMBEDDING_DIM 2560
#define RUDY_BITNET_FFN_DIM 6912
#define RUDY_BITNET_HEAD_COUNT 20
#define RUDY_BITNET_KV_HEAD_COUNT 5
#define RUDY_BITNET_HEAD_DIM 128
#define RUDY_BITNET_CONTEXT_LENGTH 4096
#define RUDY_BITNET_VOCAB_SIZE 128256
#define RUDY_BITNET_RMS_EPS 1e-5f
#define RUDY_BITNET_ROPE_FREQ_BASE 500000.0f

#define RUDY_BITNET_KV_ELEMENTS_PER_TOKEN ((uint64_t)RUDY_BITNET_LAYER_COUNT * RUDY_BITNET_KV_HEAD_COUNT * RUDY_BITNET_HEAD_DIM) /* 19,200 floats */
#define RUDY_BITNET_KV_BYTES_PER_TOKEN (RUDY_BITNET_KV_ELEMENTS_PER_TOKEN * sizeof(float) * 2) /* 153,600 bytes */
#define RUDY_BITNET_KV_MAX_BUDGET_BYTES ((uint64_t)RUDY_BITNET_CONTEXT_LENGTH * RUDY_BITNET_KV_BYTES_PER_TOKEN) /* 629,145,600 bytes (~600 MiB) */
#define RUDY_BITNET_KV_DEFAULT_BUDGET_BYTES ((uint64_t)512 * RUDY_BITNET_KV_BYTES_PER_TOKEN) /* 78,643,200 bytes (~75 MiB) */
#define RUDY_BITNET_KV_DEFAULT_PROCESS_QUOTA_BYTES ((uint64_t)4 * RUDY_BITNET_KV_MAX_BUDGET_BYTES) /* 2,516,582,400 bytes (~2.34 GiB) */

/* BitLinear execution mode */
typedef enum RudyBitLinearMode {
    RUDY_BITLINEAR_F32 = 0,    /* Exact scalar F32 dot product (oracle parity) */
    RUDY_BITLINEAR_I8_S = 1    /* BitNet 8-bit activation quantization with scale */
} RudyBitLinearMode;

/* Immutable layer weights and pre-extracted scales for one BitNet transformer block */
typedef struct RudyBitNetLayerWeights {
    uint32_t layer_idx;

    // 11 tensor views per layer
    RudyNativeTensorView attn_norm;      // F32, [2560]
    RudyNativeTensorView attn_q;         // I2_S, [2560, 2560]
    RudyNativeTensorView attn_k;         // I2_S, [2560, 640]
    RudyNativeTensorView attn_v;         // I2_S, [2560, 640]
    RudyNativeTensorView attn_sub_norm;  // F32, [2560]
    RudyNativeTensorView attn_output;    // I2_S, [2560, 2560]
    RudyNativeTensorView ffn_norm;       // F32, [2560]
    RudyNativeTensorView ffn_gate;       // I2_S, [2560, 6912]
    RudyNativeTensorView ffn_up;         // I2_S, [2560, 6912]
    RudyNativeTensorView ffn_sub_norm;   // F32, [6912]
    RudyNativeTensorView ffn_down;       // I2_S, [6912, 2560]

    // 7 pre-extracted validated scales
    float scale_q;
    float scale_k;
    float scale_v;
    float scale_output;
    float scale_gate;
    float scale_up;
    float scale_down;

    bool is_valid;
} RudyBitNetLayerWeights;

/* Full 30-layer BitNet 2B4T model */
typedef struct RudyBitNetModel {
    RudyNativeModelBinding base;
    RudyBitNetLayerWeights layers[RUDY_BITNET_LAYER_COUNT];
    bool is_fully_bound;
} RudyBitNetModel;

/* KV cache buffer for 30 layers up to max_seq_len with configurable memory budget cap */
typedef struct RudyBitNetKVCache {
    float* k_data;        /* 30 * max_seq_len * 640 */
    float* v_data;        /* 30 * max_seq_len * 640 */
    uint64_t max_seq_len;
    uint64_t current_len;
    uint64_t allocated_bytes;
    uint64_t max_budget_bytes;
    bool is_allocated;
} RudyBitNetKVCache;

/* Zero-malloc scratchpad for transformer execution */
typedef struct RudyBitNetScratchpad {
    float hidden_in[RUDY_BITNET_EMBEDDING_DIM];
    float norm_attn[RUDY_BITNET_EMBEDDING_DIM];
    float q[RUDY_BITNET_EMBEDDING_DIM];
    float k[RUDY_BITNET_KV_HEAD_COUNT * RUDY_BITNET_HEAD_DIM];
    float v[RUDY_BITNET_KV_HEAD_COUNT * RUDY_BITNET_HEAD_DIM];
    float attn_ctx[RUDY_BITNET_EMBEDDING_DIM];
    float sub_norm_attn[RUDY_BITNET_EMBEDDING_DIM];
    float attn_out[RUDY_BITNET_EMBEDDING_DIM];
    float ffn_inp[RUDY_BITNET_EMBEDDING_DIM];
    float norm_ffn[RUDY_BITNET_EMBEDDING_DIM];
    float gate[RUDY_BITNET_FFN_DIM];
    float up[RUDY_BITNET_FFN_DIM];
    float ffn_act[RUDY_BITNET_FFN_DIM];
    float sub_norm_ffn[RUDY_BITNET_FFN_DIM];
    float ffn_out[RUDY_BITNET_EMBEDDING_DIM];
    float l_out[RUDY_BITNET_EMBEDDING_DIM];
    float final_norm[RUDY_BITNET_EMBEDDING_DIM];
    float ping_pong[RUDY_BITNET_EMBEDDING_DIM];
    float attn_scores[RUDY_BITNET_CONTEXT_LENGTH];
    int8_t q_act_2560[RUDY_BITNET_EMBEDDING_DIM];
    int8_t q_act_6912[RUDY_BITNET_FFN_DIM];
} RudyBitNetScratchpad;

/* Intermediate outputs captured during a layer forward pass (for audit & testing) */
typedef struct RudyBitNetLayerDiagnostics {
    float norm_attn_norm;     // Euclidean norm of post-attention RMSNorm
    float q_norm;             // Euclidean norm of Q projection
    float k_norm;             // Euclidean norm of K projection
    float v_norm;             // Euclidean norm of V projection
    float attn_ctx_norm;      // Euclidean norm of attention context
    float sub_norm_attn_norm; // Euclidean norm of attention subnorm
    float attn_out_norm;      // Euclidean norm of attention output projection
    float ffn_inp_norm;       // Euclidean norm of post-attention residual
    float norm_ffn_norm;      // Euclidean norm of post-FFN RMSNorm
    float gate_norm;          // Euclidean norm of gate projection
    float up_norm;            // Euclidean norm of up projection
    float ffn_act_norm;       // Euclidean norm of ReLU² gating
    float sub_norm_ffn_norm;  // Euclidean norm of FFN subnorm
    float ffn_out_norm;       // Euclidean norm of FFN down projection
    float l_out_norm;         // Euclidean norm of final layer output
} RudyBitNetLayerDiagnostics;

/* Model lifecycle: explicit initialization, first-load, reload, dynamic allocation & ownership (P0-R1 / R4.2) */
void rudy_bitnet_model_init(RudyBitNetModel* model);
bool rudy_bitnet_model_load(const char* path, RudyBitNetModel* model);
bool rudy_bitnet_model_reload(const char* path, RudyBitNetModel* model);
void rudy_bitnet_model_free(RudyBitNetModel* model);
bool rudy_bitnet_model_free_checked(RudyBitNetModel* model);
RudyBitNetModel* rudy_bitnet_model_create(void);
void rudy_bitnet_model_destroy(RudyBitNetModel* model);
bool rudy_bitnet_model_destroy_checked(RudyBitNetModel* model);
bool rudy_bitnet_model_is_live(const RudyBitNetModel* model);
bool rudy_bitnet_model_borrow(const RudyBitNetModel* model);
void rudy_bitnet_model_unborrow(const RudyBitNetModel* model);

/* KV Cache lifecycle: first-init, reinit, reset, truncate, dynamic allocation & ownership (P0-R1 / R4.2) */
void rudy_bitnet_kv_cache_zero(RudyBitNetKVCache* kv);
bool rudy_bitnet_kv_cache_zero_checked(RudyBitNetKVCache* kv);
bool rudy_bitnet_kv_cache_init_budget(RudyBitNetKVCache* kv, uint64_t max_seq_len, uint64_t max_budget_bytes);
bool rudy_bitnet_kv_cache_init(RudyBitNetKVCache* kv, uint64_t max_seq_len);
bool rudy_bitnet_kv_cache_reinit_budget(RudyBitNetKVCache* kv, uint64_t max_seq_len, uint64_t max_budget_bytes);
bool rudy_bitnet_kv_cache_reinit(RudyBitNetKVCache* kv, uint64_t max_seq_len);
void rudy_bitnet_kv_cache_free(RudyBitNetKVCache* kv);
bool rudy_bitnet_kv_cache_free_checked(RudyBitNetKVCache* kv);
void rudy_bitnet_kv_cache_clear(RudyBitNetKVCache* kv);
bool rudy_bitnet_kv_cache_reset(RudyBitNetKVCache* kv);
bool rudy_bitnet_kv_cache_truncate(RudyBitNetKVCache* kv, uint64_t new_len);
RudyBitNetKVCache* rudy_bitnet_kv_cache_create(uint64_t max_seq_len);
RudyBitNetKVCache* rudy_bitnet_kv_cache_create_budget(uint64_t max_seq_len, uint64_t max_budget_bytes);
void rudy_bitnet_kv_cache_destroy(RudyBitNetKVCache* kv);
bool rudy_bitnet_kv_cache_destroy_checked(RudyBitNetKVCache* kv);
bool rudy_bitnet_kv_cache_is_live(const RudyBitNetKVCache* kv);
bool rudy_bitnet_kv_cache_acquire(RudyBitNetKVCache* kv);
void rudy_bitnet_kv_cache_release(RudyBitNetKVCache* kv);

/* Process-wide aggregate KV memory admission and quota accounting (P1-N6 / P1-R3) */
uint64_t rudy_bitnet_get_process_kv_allocated_bytes(void);
bool rudy_bitnet_set_process_kv_quota_bytes(uint64_t quota_bytes);
uint64_t rudy_bitnet_get_process_kv_quota_bytes(void);
uint64_t rudy_bitnet_get_process_kv_active_cache_count(void);
bool rudy_bitnet_reset_process_kv_accounting(void);

/* Scratchpad initialization */
bool rudy_bitnet_scratchpad_init(RudyBitNetScratchpad* scratch);

/* Checked BitLinear matrix-vector multiplication with explicit capacities & fail-closed validation (P1-N2) */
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
                                   size_t q_act_capacity);

/* Single transformer layer forward pass */
bool rudy_bitnet_forward_layer(const RudyBitNetModel* model,
                               uint32_t layer_idx,
                               const float* x_in,
                               float* x_out,
                               uint64_t pos,
                               RudyBitNetKVCache* kv,
                               RudyBitNetScratchpad* scratch,
                               RudyBitLinearMode mode,
                               RudyBitNetLayerDiagnostics* diag);

/* Single token full model forward pass (all 30 layers) */
bool rudy_bitnet_forward_token(const RudyBitNetModel* model,
                               uint64_t token_id,
                               uint64_t pos,
                               RudyBitNetKVCache* kv,
                               RudyBitNetScratchpad* scratch,
                               float* out_logits,
                               RudyBitLinearMode mode);

/* Full prompt prefill (processes prompt tokens sequentially through all 30 layers) */
bool rudy_bitnet_forward_prefill(const RudyBitNetModel* model,
                                 const int32_t* tokens,
                                 uint64_t n_tokens,
                                 RudyBitNetKVCache* kv,
                                 RudyBitNetScratchpad* scratch,
                                 float* out_logits,
                                 RudyBitLinearMode mode);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_NATIVE_BITNET_H */

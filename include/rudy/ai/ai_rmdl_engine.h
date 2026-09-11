#ifndef RUDY_AI_RMDL_ENGINE_H
#define RUDY_AI_RMDL_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#include <stdint.h>
#include <stdbool.h>
#include "rudy/ai/ai_rmdl_lora.h"

#define RMDL_MAX_LAYERS 64
#define RMDL_DEFAULT_MAX_SEQ 2048

typedef struct {
    ObjTensor* attn_norm;
    ObjTensor* q_proj;
    ObjTensor* k_proj;
    ObjTensor* v_proj;
    ObjTensor* qkv_proj;
    ObjTensor* out_proj;
    ObjTensor* q_norm;      /* Per-head Q RMSNorm [head_dim] */
    ObjTensor* k_norm;      /* Per-head K RMSNorm [head_dim] */
    ObjTensor* attn_gate;   /* Qwen3 gated attention gate projection */
    ObjTensor* ffn_norm;
    ObjTensor* gate_proj;
    ObjTensor* up_proj;
    ObjTensor* down_proj;

    /* SSM / Mamba hybrid layer weights (Qwen3.8 hybrid) */
    ObjTensor* ssm_conv1d;
    ObjTensor* ssm_a;
    ObjTensor* ssm_out;
    ObjTensor* ssm_alpha;   /* SSM recurrent alpha weight */
    ObjTensor* ssm_beta;    /* SSM input mixing weight */
    ObjTensor* ssm_dt;      /* SSM delta-time bias */
    ObjTensor* ssm_norm;    /* SSM pre-projection norm weight */

    /* Pre-dequantized static SSM weights */
    float* ssm_conv1d_f;    /* [4 * 8192 = 32768 floats] */
    float  ssm_a_f[32];
    float  ssm_dt_f[32];
    float  ssm_norm_f[128];
} RmdlLayerWeights;

typedef struct {
    int64_t dim;
    int64_t vocab_size;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;     /* GQA KV head count (Qwen3.8 = 4) */
    int64_t head_dim;
    int64_t kv_dim;         /* n_kv_heads * head_dim */
    int64_t rope_dim;       /* RoPE rotary dimension (Qwen3.8 = 64) */
    int64_t intermediate_dim;
    int32_t max_seq_len;
    float rope_theta;
    float norm_eps;
    bool has_q_gate;

    ObjTensor* embd_weight;
    ObjTensor* out_norm;
    ObjTensor* lm_head_weight;

    RmdlLayerWeights layers[RMDL_MAX_LAYERS];

    /* KV Cache: [n_layers * max_seq_len * kv_dim] (GQA-correct sizing) */
    float* k_cache;
    float* v_cache;

    /* SSM / Recurrent states (Qwen3.8 hybrid Linear Attention) */
    float* ssm_conv_state;      /* [n_layers * 3 * 8192] */
    float* ssm_recurrent_state; /* [n_layers * 32 * 128 * 128] */

    /* Preallocated working buffers (zero-allocation per-token forward pass) */
    float* h_buf;
    float* norm_buf;
    float* norm_weight_buf; /* heap buffer for dequantized norm weights */
    float* q_buf;           /* [n_heads * head_dim] */
    float* k_buf;           /* [n_kv_heads * head_dim] */
    float* v_buf;           /* [n_kv_heads * head_dim] */
    float* attn_out_buf;    /* [dim] = [n_heads * head_dim] */
    float* gate_buf;
    float* up_buf;
    float* ffn_out_buf;
    float* logits_buf;

    /* GDN working buffers */
    float* ssm_qkv_buf;     /* [8192] */
    float* ssm_conv_buf;    /* [8192] */
    float* ssm_z_buf;       /* [4096] */
    float* ssm_alpha_buf;   /* [32] */
    float* ssm_beta_buf;    /* [32] */

    int current_pos;
    struct RmdlVocab* vocab;
    RmdlLoraAdapter* lora;
} RmdlTransformerContext;

// Engine Lifecycle & Autoregressive API
RmdlTransformerContext* rmdlTransformerCreate(ObjDict* modelDict, int maxSeqLen);
void rmdlTransformerFree(RmdlTransformerContext* ctx);
void rmdlTransformerClearKV(RmdlTransformerContext* ctx);
void rmdlTransformerAttachLora(RmdlTransformerContext* ctx, RmdlLoraAdapter* lora);
bool rmdlTransformerForwardToken(RmdlTransformerContext* ctx, int64_t tokenId, int pos, float* outLogits);
ObjString* rmdlTransformerGenerate(ObjDict* modelDict, const char* prompt, int maxTokens,
                                  double temp, double top_p, int top_k,
                                  ObjDict* tokDict, bool isChat);

#endif // RUDY_AI_RMDL_ENGINE_H

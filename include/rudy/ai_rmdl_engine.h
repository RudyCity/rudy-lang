#ifndef RUDY_AI_RMDL_ENGINE_H
#define RUDY_AI_RMDL_ENGINE_H

#include "rudy/common.h"
#include "rudy/object.h"
#include "rudy/value.h"

#include <stdint.h>
#include <stdbool.h>

#define RMDL_MAX_LAYERS 64
#define RMDL_DEFAULT_MAX_SEQ 2048

typedef struct {
    ObjTensor* attn_norm;
    ObjTensor* q_proj;
    ObjTensor* k_proj;
    ObjTensor* v_proj;
    ObjTensor* qkv_proj;
    ObjTensor* out_proj;
    ObjTensor* ffn_norm;
    ObjTensor* gate_proj;
    ObjTensor* up_proj;
    ObjTensor* down_proj;

    // Optional SSM / Recurrent weights for hybrid architectures
    ObjTensor* ssm_conv1d;
    ObjTensor* ssm_a;
    ObjTensor* ssm_out;
} RmdlLayerWeights;

typedef struct {
    int64_t dim;
    int64_t vocab_size;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int64_t head_dim;
    int64_t intermediate_dim;
    int32_t max_seq_len;
    float rope_theta;
    float norm_eps;

    ObjTensor* embd_weight;
    ObjTensor* out_norm;
    ObjTensor* lm_head_weight;

    RmdlLayerWeights layers[RMDL_MAX_LAYERS];

    // KV Cache buffers: [n_layers * max_seq_len * n_kv_heads * head_dim]
    float* k_cache;
    float* v_cache;

    // Preallocated working buffers for zero-allocation token forward passes
    float* h_buf;
    float* norm_buf;
    float* q_buf;
    float* k_buf;
    float* v_buf;
    float* attn_out_buf;
    float* gate_buf;
    float* up_buf;
    float* ffn_out_buf;
    float* logits_buf;

    int current_pos;
    struct RmdlVocab* vocab;
} RmdlTransformerContext;

// Engine Lifecycle & Autoregressive API
RmdlTransformerContext* rmdlTransformerCreate(ObjDict* modelDict, int maxSeqLen);
void rmdlTransformerFree(RmdlTransformerContext* ctx);
void rmdlTransformerClearKV(RmdlTransformerContext* ctx);
bool rmdlTransformerForwardToken(RmdlTransformerContext* ctx, int64_t tokenId, int pos, float* outLogits);
ObjString* rmdlTransformerGenerate(ObjDict* modelDict, const char* prompt, int maxTokens,
                                  double temp, double top_p, int top_k,
                                  ObjDict* tokDict, bool isChat);

#endif // RUDY_AI_RMDL_ENGINE_H

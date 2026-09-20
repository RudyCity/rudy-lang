#ifndef RUDY_AI_RMDL_ENGINE_H
#define RUDY_AI_RMDL_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

#include <stdint.h>
#include <stdbool.h>
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/ai/ai_rmdl_topic_index.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/ai_rmdl_mmap.h"
#include "rudy/ai/ai_rmdl_kvcache.h"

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

    /* Pre-dequantized static norm weights for zero runtime dequant overhead */
    float* attn_norm_f;
    float* ffn_norm_f;
    float* q_norm_f;
    float* k_norm_f;

    /* SSM / Mamba hybrid layer weights (Qwen3.8 hybrid) */
    ObjTensor* ssm_conv1d;
    ObjTensor* ssm_a;
    ObjTensor* ssm_out;
    ObjTensor* ssm_alpha;   /* SSM recurrent alpha weight */
    ObjTensor* ssm_beta;    /* SSM input mixing weight */
    ObjTensor* ssm_dt;      /* SSM delta-time bias */
    ObjTensor* ssm_norm;    /* SSM pre-projection norm weight */

    /* Pre-dequantized static SSM weights */
    float* ssm_conv1d_f;    /* [4 * ssm_conv_channels floats] */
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
    float scale_embd;       /* MiniCPM scale_emb (12.0f default) */
    float scale_res;        /* MiniCPM residual_scale (1.4 / sqrt(n_layers)) */
    float scale_lmhead;     /* MiniCPM logit_scale (256.0 / dim) */
    bool has_q_gate;

    ObjTensor* embd_weight;
    ObjTensor* out_norm;
    ObjTensor* lm_head_weight;
    float* out_norm_f;      /* Pre-dequantized final output norm [dim] */

    /* Dynamic SSM / GDN geometry */
    int64_t ssm_qkv_dim;
    int64_t ssm_z_dim;
    int32_t ssm_num_heads;
    int32_t ssm_head_dim;
    int64_t ssm_conv_channels;

    RmdlLayerWeights layers[RMDL_MAX_LAYERS];

    /* KV Cache: [n_layers * max_seq_len * kv_dim] (GQA-correct sizing) */
    float* k_cache;
    float* v_cache;
    RmdlQuantKvCache* qkv_cache; /* Optional INT8 dynamic quantized KV cache */
    bool use_quant_kv;

    /* SSM / Recurrent states (Qwen3.8 / MiniCPM hybrid Linear Attention) */
    float* ssm_conv_state;      /* [n_layers * 3 * ssm_conv_channels] */
    float* ssm_recurrent_state; /* [n_layers * ssm_num_heads * 128 * 128] */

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
    float* ssm_qkv_buf;     /* [ssm_qkv_dim] */
    float* ssm_conv_buf;    /* [ssm_conv_channels] */
    float* ssm_z_buf;       /* [ssm_z_dim] */
    float* ssm_alpha_buf;   /* [ssm_num_heads] */
    float* ssm_beta_buf;    /* [ssm_num_heads] */

    int current_pos;
    struct RmdlVocab* vocab;
    RmdlLoraAdapter* lora;
    RmdlTopicIndex* topic_index;
    uint8_t* active_neuron_mask; /* [intermediate_dim] active neuron mask */
    RmdlMmapFile* mmap_file;
    RmdlNeuronCache* neuron_cache;
    bool has_dendritic;
    int num_dendrites;
    bool router_trained;  /* false => untrained (hash-noise) router: run dense FFN */
    int n_gpu_tensors;    // Q4_0/Q8_0 weights resident in CUDA VRAM
    int n_cpu_tensors;    // remaining weights served from CPU (AVX2/OpenMP)
    bool gpu_resident;    // activations stay in VRAM between GEMVs (needs new DLL)
    bool gpu_fallback_cpu; // resident path failed mid-flight -> use CPU GEMV
    bool logits_buf_is_pinned; // logits_buf is zero-copy pinned GPU staging memory

    /* Prefix Prompt Cache: reuse KV cache for shared multi-turn prefix tokens */
    int32_t* prev_prompt_tokens;
    int32_t  n_prev_prompt;
    int32_t  prev_prompt_cap;

    /* Passive-Active Dense Architecture Controls */
    float neuron_sparsity;
    uint64_t layer_skip_mask;
    int32_t layer_skip_interval;
    int32_t early_exit_layer;
} RmdlTransformerContext;

// Engine Lifecycle & Autoregressive API
RmdlTransformerContext* rmdlTransformerCreate(ObjDict* modelDict, int maxSeqLen);
void rmdlTransformerFree(RmdlTransformerContext* ctx);
void rmdlTransformerClearKV(RmdlTransformerContext* ctx);
void rmdlTransformerAttachLora(RmdlTransformerContext* ctx, RmdlLoraAdapter* lora);
bool rmdlTransformerForwardToken(RmdlTransformerContext* ctx, int64_t tokenId, int pos, float* outLogits);
bool rmdlTransformerPrefillSequence(RmdlTransformerContext* ctx, const int64_t* tokenIds, int count, int startPos, float* outLogits);
ObjString* rmdlTransformerGenerate(ObjDict* modelDict, const char* prompt, int maxTokens,
                                  double temp, double top_p, int top_k,
                                  ObjDict* tokDict, bool isChat);

// Biologically Inspired Dendritic SwiGLU Kernels
void rmdlDendriticSwiglu(float* gateBuf, const float* upBuf, int64_t ffnDim, int numDendrites);
void rmdlSparseDendriticSwiglu(float* gateBuf, const float* upBuf, int64_t ffnDim, const uint8_t* activeMask, float activeGain, float inactiveGain, int numDendrites);

#endif // RUDY_AI_RMDL_ENGINE_H

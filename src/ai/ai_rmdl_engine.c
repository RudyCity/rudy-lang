#include "rudy/ai/ai_rmdl_engine.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/ai_rmdl_vocab.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_pure_engine.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(_WIN32)
#include <windows.h>
static double rmdl_now_ms(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double rmdl_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

static ObjTensor* findTensorByName(ObjDict* stateDict, const char* name) {
    if (!stateDict || !name) return NULL;
    Value val;
    if (dictGetByCString(stateDict, name, &val) && IS_TENSOR(val)) {
        return AS_TENSOR(val);
    }
    return NULL;
}

static ObjTensor* findLayerTensor(ObjDict* stateDict, int layer, const char* suffix) {
    char nameBuf[128];
    snprintf(nameBuf, sizeof(nameBuf), "blk.%d.%s", layer, suffix);
    return findTensorByName(stateDict, nameBuf);
}

static float* allocDequant(ObjTensor* t, int64_t n) {
    if (!t || n <= 0) return NULL;
    float* p = (float*)malloc((size_t)n * sizeof(float));
    if (p) dequantize1DToFloat(t, p, n);
    return p;
}

static inline float stable_sigmoid(float x) {
    if (x <= -80.0f) return 0.0f;
    if (x >= 80.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

static inline float stable_silu(float x) {
    if (x <= -80.0f) return 0.0f;
    if (x >= 80.0f) return x;
    return x / (1.0f + expf(-x));
}

static int64_t getDictInt(ObjDict* d, const char* k, int64_t def) {
    Value v;
    if (!dictGetByCString(d, k, &v)) return def;
    if (IS_INT(v)) return AS_INT(v);
    if (IS_NUMBER(v)) return (int64_t)AS_NUMBER(v);
    if (IS_STRING(v)) return atoll(AS_CSTRING(v));
    return def;
}
static double getDictDouble(ObjDict* d, const char* k, double def) {
    Value v;
    if (!dictGetByCString(d, k, &v)) return def;
    if (IS_NUMBER(v)) return AS_NUMBER(v);
    if (IS_INT(v)) return (double)AS_INT(v);
    if (IS_STRING(v)) return atof(AS_CSTRING(v));
    return def;
}

/* ========================================================================
 * 1. Engine Lifecycle (Context Create, Reset KV, Free)
 * ======================================================================== */

static void ensureCpuKvCache(RmdlTransformerContext* ctx) {
    if (!ctx) return;
    if (!ctx->k_cache || !ctx->v_cache) {
        size_t kvCacheSize = (size_t)ctx->n_layers * (size_t)ctx->max_seq_len * (size_t)ctx->kv_dim * sizeof(float);
        if (!ctx->k_cache) ctx->k_cache = (float*)calloc(1, kvCacheSize);
        if (!ctx->v_cache) ctx->v_cache = (float*)calloc(1, kvCacheSize);
    }
}

/* Closer thunk: VmResourceCloser is void(*)(void*), rmdlTransformerFree takes
 * RmdlTransformerContext* (calling through the cast type is UB, UBSan-flagged). */
static void closeTransformerResource(void* resource) {
    rmdlTransformerFree((RmdlTransformerContext*)resource);
}
RmdlTransformerContext* rmdlTransformerCreate(ObjDict* modelDict, int maxSeqLen) {
    if (modelDict == NULL) return NULL;

    ObjDict* stateDict = NULL;
    Value sdVal;
    if (dictGetByCString(modelDict, "state_dict", &sdVal) && IS_DICT(sdVal)) {
        stateDict = AS_DICT(sdVal);
    } else {
        stateDict = modelDict;
    }

    RmdlTransformerContext* ctx = (RmdlTransformerContext*)calloc(1, sizeof(RmdlTransformerContext));
    if (!ctx) return NULL;
    ctx->n_gpu_tensors = 0;
    ctx->n_cpu_tensors = -1; // unknown until GPU offload pass runs

    /* 1. Extract Architectural Hyperparameters */
    int64_t dim = 896;
    int32_t nLayers = 24, nHeads = 32, nKvHeads = 8;
    int64_t vocabSize = 32000, intermediateDim = 8192;
    int32_t headDimOverride = 0, ropeDimOverride = 0;

    if (maxSeqLen <= 0) maxSeqLen = RMDL_DEFAULT_MAX_SEQ;
    ctx->max_seq_len = maxSeqLen;
    ctx->norm_eps = 1e-6f;
    ctx->rope_theta = 10000.0f; /* default; overridden by GGUF arch params */

    dim = getDictInt(modelDict, "dim", dim);
    nLayers = (int32_t)getDictInt(modelDict, "layers", nLayers);
    if (nLayers == 33) nLayers = 32;
    nHeads = (int32_t)getDictInt(modelDict, "heads", nHeads);
    nKvHeads = (int32_t)getDictInt(modelDict, "kv_heads", nKvHeads);
    headDimOverride = (int32_t)getDictInt(modelDict, "head_dim", headDimOverride);
    ropeDimOverride = (int32_t)getDictInt(modelDict, "rope_dim", ropeDimOverride);
    vocabSize = getDictInt(modelDict, "vocab_size", vocabSize);
    intermediateDim = getDictInt(modelDict, "intermediate_dim", intermediateDim);
    double rTheta = getDictDouble(modelDict, "rope_theta", 0.0);
    if (rTheta > 0.0) ctx->rope_theta = (float)rTheta;

    RmdlArchParams ap;
    memset(&ap, 0, sizeof(ap));
    const char* modelArch = "llama";
    Value archVal;
    if (dictGetByCString(modelDict, "architecture", &archVal) && IS_STRING(archVal)) modelArch = AS_CSTRING(archVal);

    if (getDictInt(modelDict, "kv_heads", 0) > 0) {
        fprintf(stderr, "[RMDL Arch] arch=%s dim=%lld layers=%d heads=%d kv_heads=%d "
                "head_dim=%d rope_dim=%d rope_theta=%.0f ffn=%lld vocab=%lld (Standalone Native RMDL)\n",
                modelArch, (long long)dim, nLayers, nHeads, nKvHeads, headDimOverride, ropeDimOverride,
                ctx->rope_theta, (long long)intermediateDim, (long long)vocabSize);
    } else {
        Value fpVal2; const char* modelPath2 = NULL;
        if ((dictGetByCString(modelDict, "__filepath__", &fpVal2) || dictGetByCString(modelDict, "filepath", &fpVal2) ||
             dictGetByCString(modelDict, "source_gguf", &fpVal2)) && IS_STRING(fpVal2)) modelPath2 = AS_CSTRING(fpVal2);
        if (modelPath2) {
            ap = rmdlLoadArchFromGguf(modelPath2);
            if (ap.valid) {
                if (ap.dim > 0) dim = ap.dim;
                if (ap.n_layers > 0) nLayers = ap.n_layers;
                if (ap.n_heads > 0) nHeads = ap.n_heads;
                if (ap.n_kv_heads > 0) nKvHeads = ap.n_kv_heads;
                if (ap.intermediate_dim > 0) intermediateDim = ap.intermediate_dim;
                if (ap.vocab_size > 0) vocabSize = ap.vocab_size;
                if (ap.head_dim > 0) headDimOverride = ap.head_dim;
                if (ap.rope_dim > 0) ropeDimOverride = ap.rope_dim;
                if (ap.rope_theta > 0.0f) ctx->rope_theta = ap.rope_theta;
                fprintf(stderr, "[RMDL Arch] arch=%s dim=%lld layers=%d heads=%d kv_heads=%d "
                        "head_dim=%d rope_dim=%d rope_theta=%.0f ffn=%lld vocab=%lld\n",
                        ap.arch[0] ? ap.arch : "default", (long long)dim, nLayers, nHeads, nKvHeads,
                        headDimOverride, ropeDimOverride, ctx->rope_theta,
                        (long long)intermediateDim, (long long)vocabSize);
            }
        }
    }

    /* 1c. Commit hyperparameters to context */
    ctx->dim = dim;
    ctx->vocab_size = vocabSize;
    ctx->n_layers = (nLayers > RMDL_MAX_LAYERS) ? RMDL_MAX_LAYERS : nLayers;
    ctx->n_heads = nHeads;
    ctx->n_kv_heads = (nKvHeads > 0) ? nKvHeads : 1;
    ctx->head_dim = (headDimOverride > 0) ? headDimOverride : ((nHeads > 0) ? (int64_t)(dim / nHeads) : 128);
    ctx->kv_dim = (int64_t)ctx->n_kv_heads * ctx->head_dim;
    ctx->rope_dim = (ropeDimOverride > 0) ? ropeDimOverride : ctx->head_dim;
    ctx->intermediate_dim = intermediateDim;

    /* 1d. Architecture scaling: only active for models exported with native minicpm arch */
    bool isMiniCPM = false;
    if (ap.valid && strcmp(ap.arch, "minicpm") == 0) isMiniCPM = true;
    if (strcmp(modelArch, "minicpm") == 0) isMiniCPM = true;
    if (isMiniCPM) {
        ctx->scale_embd = 12.0f;
        int origLayers = (int)getDictInt(modelDict, "orig_layers", ctx->n_layers);
        if (origLayers <= 0) origLayers = ctx->n_layers;
        double metaScaleRes = getDictDouble(modelDict, "scale_res", 0.0);
        if (metaScaleRes > 0.0) {
            ctx->scale_res = (float)metaScaleRes;
        } else {
            ctx->scale_res = 1.4f / sqrtf((float)origLayers);
        }
        ctx->scale_lmhead = 256.0f / (float)ctx->dim;
        fprintf(stderr, "[RMDL Arch] MiniCPM scaling active: scale_embd=%.1f, scale_res=%.4f (orig_layers=%d), scale_lmhead=%.4f\n",
                ctx->scale_embd, ctx->scale_res, origLayers, ctx->scale_lmhead);
    } else {
        ctx->scale_embd = 1.0f; ctx->scale_res = 1.0f; ctx->scale_lmhead = 1.0f;
    }

    /* Passive-Active Dense Architecture Controls */
    ctx->neuron_sparsity = (float)getDictDouble(modelDict, "neuron_sparsity", 0.0);
    if (ctx->neuron_sparsity == 0.0f) {
        ctx->neuron_sparsity = (float)getDictDouble(modelDict, "sparsity_threshold", 0.0);
    }
    ctx->layer_skip_mask = (uint64_t)getDictInt(modelDict, "layer_skip_mask", 0);
    ctx->layer_skip_interval = (int32_t)getDictInt(modelDict, "layer_skip_interval", 0);
    if (ctx->layer_skip_interval == 0) {
        ctx->layer_skip_interval = (int32_t)getDictInt(modelDict, "layer_skip", 0);
    }
    ctx->early_exit_layer = (int32_t)getDictInt(modelDict, "early_exit_layer", 0);

    /* 2. Resolve Global Tensors */
    ctx->embd_weight = findTensorByName(stateDict, "token_embd.weight");
    ctx->out_norm = findTensorByName(stateDict, "output_norm.weight");
    ctx->lm_head_weight = findTensorByName(stateDict, "output.weight");
    if (!ctx->lm_head_weight) ctx->lm_head_weight = findTensorByName(stateDict, "lm_head.weight");

    /* 3. Resolve Per-Layer Tensors (Qwen3.8 hybrid SSM + Attention weights) */
    bool hasSsm = false;
    for (int32_t i = 0; i < nLayers; i++) {
        RmdlLayerWeights* lw = &ctx->layers[i];
        lw->attn_norm = findLayerTensor(stateDict, i, "attn_norm.weight"); lw->qkv_proj = findLayerTensor(stateDict, i, "attn_qkv.weight");
        lw->q_proj = findLayerTensor(stateDict, i, "attn_q.weight"); lw->k_proj = findLayerTensor(stateDict, i, "attn_k.weight");
        lw->v_proj = findLayerTensor(stateDict, i, "attn_v.weight"); lw->q_norm = findLayerTensor(stateDict, i, "attn_q_norm.weight");
        lw->k_norm = findLayerTensor(stateDict, i, "attn_k_norm.weight"); lw->out_proj = findLayerTensor(stateDict, i, "attn_output.weight");
        lw->attn_gate = findLayerTensor(stateDict, i, "attn_gate.weight"); lw->gate_proj = findLayerTensor(stateDict, i, "ffn_gate.weight");
        lw->ffn_norm = findLayerTensor(stateDict, i, "post_attention_norm.weight");
        if (!lw->ffn_norm) lw->ffn_norm = findLayerTensor(stateDict, i, "ffn_norm.weight");
        lw->up_proj = findLayerTensor(stateDict, i, "ffn_up.weight"); lw->down_proj = findLayerTensor(stateDict, i, "ffn_down.weight");
        lw->ssm_out = findLayerTensor(stateDict, i, "ssm_out.weight"); lw->ssm_conv1d = findLayerTensor(stateDict, i, "ssm_conv1d.weight");
        lw->ssm_a = findLayerTensor(stateDict, i, "ssm_a"); lw->ssm_alpha = findLayerTensor(stateDict, i, "ssm_alpha.weight");
        lw->ssm_beta = findLayerTensor(stateDict, i, "ssm_beta.weight"); lw->ssm_norm = findLayerTensor(stateDict, i, "ssm_norm.weight");
        lw->ssm_dt = findLayerTensor(stateDict, i, "ssm_dt.bias");
        if (!lw->ssm_dt) lw->ssm_dt = findLayerTensor(stateDict, i, "ssm_dt.weight");

        if (lw->ssm_conv1d != NULL || lw->ssm_a != NULL || lw->ssm_out != NULL) {
            hasSsm = true;
        }

        if (lw->ssm_conv1d != NULL) {
            int64_t convElems = (lw->ssm_conv1d->totalElements > 0) ? lw->ssm_conv1d->totalElements : 32768;
            lw->ssm_conv1d_f = (float*)calloc((size_t)convElems, sizeof(float));
            if (lw->ssm_conv1d_f) dequantize1DToFloat(lw->ssm_conv1d, lw->ssm_conv1d_f, convElems);
        }
        if (lw->ssm_a) dequantize1DToFloat(lw->ssm_a, lw->ssm_a_f, 32);
        if (lw->ssm_dt) dequantize1DToFloat(lw->ssm_dt, lw->ssm_dt_f, 32);
        if (lw->ssm_norm) dequantize1DToFloat(lw->ssm_norm, lw->ssm_norm_f, 128);

        lw->attn_norm_f = allocDequant(lw->attn_norm, dim);
        lw->ffn_norm_f  = allocDequant(lw->ffn_norm, dim);
    }

    ctx->out_norm_f = allocDequant(ctx->out_norm, dim);

    /* Dynamically inspect layer 0 tensors to confirm/refine architecture dims */
    RmdlLayerWeights* lw0 = &ctx->layers[0];
    int64_t qOutDim = (lw0->q_proj && lw0->q_proj->ndim >= 2) ?
        ((lw0->q_proj->shape[0] == dim) ? lw0->q_proj->shape[1] : lw0->q_proj->shape[0]) : 0;
    int64_t kOutDim = (lw0->k_proj && lw0->k_proj->ndim >= 2) ?
        ((lw0->k_proj->shape[0] == dim) ? lw0->k_proj->shape[1] : lw0->k_proj->shape[0]) : 0;
    /* Refine intermediate_dim from actual gate_proj shape (more reliable than metadata) */
    if (lw0->gate_proj && lw0->gate_proj->ndim >= 2) {
        intermediateDim = (lw0->gate_proj->shape[0] != dim) ? lw0->gate_proj->shape[0] : lw0->gate_proj->shape[1];
        ctx->intermediate_dim = intermediateDim;
    }

    /* Detect Qwen3-style gated attention: attn_gate weight OR Q-out shape = nHeads*512 */
    bool hasQGate = (lw0->attn_gate != NULL && lw0->q_proj != NULL) ||
                    (qOutDim > 0 && qOutDim == (int64_t)nHeads * 512);
    ctx->has_q_gate = hasQGate;

    if (hasQGate) {
        /* Qwen3.8 gated attention: fixed 256-dim heads, 4 KV heads, 64-dim RoPE */
        ctx->head_dim = 256;
        ctx->n_kv_heads = 4;
        ctx->kv_dim = 1024;
        ctx->rope_dim = 64;
    } else {
        /* Standard LLaMA/MiniCPM/Qwen2 attention: use GGUF-derived values */
        if (ctx->head_dim <= 0) ctx->head_dim = (nHeads > 0) ? (int64_t)(dim / nHeads) : 128;
        if (ctx->head_dim <= 0) ctx->head_dim = 128;
        /* If GGUF gave us explicit kv_dim via kOutDim, trust that */
        if (kOutDim > 0 && (int32_t)(kOutDim / ctx->head_dim) > 0) {
            ctx->n_kv_heads = (int32_t)(kOutDim / ctx->head_dim);
            ctx->kv_dim = kOutDim;
        } else {
            ctx->kv_dim = (int64_t)ctx->n_kv_heads * ctx->head_dim;
        }
        if (ctx->n_kv_heads <= 0) ctx->n_kv_heads = 1;
        /* rope_dim: use GGUF value if valid, otherwise equal head_dim */
        if (ctx->rope_dim <= 0 || ctx->rope_dim > (int32_t)ctx->head_dim) {
            ctx->rope_dim = (int32_t)ctx->head_dim;
        }
    }

    /* Pre-dequantize per-head Q/K norm weights once */
    for (int32_t i = 0; i < nLayers; i++) {
        ctx->layers[i].q_norm_f = allocDequant(ctx->layers[i].q_norm, ctx->head_dim);
        ctx->layers[i].k_norm_f = allocDequant(ctx->layers[i].k_norm, ctx->head_dim);
    }

    /* Dynamic SSM / GDN geometry (MiniCPM-V-4.6 vs Qwen3.8) */
    int64_t ssmQkvDim = (lw0->qkv_proj && lw0->qkv_proj->ndim >= 2) ? lw0->qkv_proj->shape[0] : 8192;
    int64_t ssmZDim   = (lw0->attn_gate && lw0->attn_gate->ndim >= 2) ? lw0->attn_gate->shape[0] : 4096;
    int32_t ssmHeads  = (lw0->ssm_a && lw0->ssm_a->ndim >= 1) ? (int32_t)lw0->ssm_a->shape[0] : 32;
    if (ssmHeads <= 0) ssmHeads = 32;
    int32_t ssmHDim   = (ssmHeads > 0 && ssmZDim > 0) ? (int32_t)(ssmZDim / ssmHeads) : 128;
    if (ssmHDim <= 0) ssmHDim = 128;
    int64_t ssmConvCh = (lw0->ssm_conv1d && lw0->ssm_conv1d->ndim >= 2) ? lw0->ssm_conv1d->shape[0] : ssmQkvDim;

    ctx->ssm_qkv_dim = ssmQkvDim;
    ctx->ssm_z_dim = ssmZDim;
    ctx->ssm_num_heads = ssmHeads;
    ctx->ssm_head_dim = ssmHDim;
    ctx->ssm_conv_channels = ssmConvCh;

    /* Auto-detect GPU offload capability early for memory management & KV-cache allocation */
    Value gpuVal;
    bool useGpu = false;
    bool gpuExplicitlyDisabled = false;
    if (getenv("RUDY_NO_GPU") != NULL || (getenv("CUDA_VISIBLE_DEVICES") != NULL && strcmp(getenv("CUDA_VISIBLE_DEVICES"), "-1") == 0)) {
        gpuExplicitlyDisabled = true;
    }
    if (dictGetByCString(modelDict, "use_gpu", &gpuVal) || dictGetByCString(modelDict, "gpu", &gpuVal)) {
        if ((IS_BOOL(gpuVal) && !AS_BOOL(gpuVal)) || (IS_STRING(gpuVal) && (strcmp(AS_CSTRING(gpuVal), "false") == 0 || strcmp(AS_CSTRING(gpuVal), "0") == 0))) {
            gpuExplicitlyDisabled = true;
            useGpu = false;
        } else if ((IS_BOOL(gpuVal) && AS_BOOL(gpuVal)) || (IS_STRING(gpuVal) && (strcmp(AS_CSTRING(gpuVal), "true") == 0 || strcmp(AS_CSTRING(gpuVal), "1") == 0))) {
            useGpu = true;
        }
    }
    if (!gpuExplicitlyDisabled && !useGpu && rmdlCudaIsAvailable()) {
        useGpu = true;
    }

    /* 4. Allocate KV-Cache: [n_layers * max_seq_len * kv_dim] (GQA-correct) */
    if (useGpu && rmdlCudaFullResidentAvailable()) {
        /* In 100% GPU Resident mode, KV-cache resides in GPU VRAM (d_k_cache, d_v_cache).
         * Skip ~176 MB host allocation; lazily allocated via ensureCpuKvCache() if CPU fallback triggers. */
        ctx->k_cache = NULL;
        ctx->v_cache = NULL;
    } else {
        size_t kvCacheSize = (size_t)nLayers * (size_t)maxSeqLen * (size_t)ctx->kv_dim * sizeof(float);
        ctx->k_cache = (float*)calloc(1, kvCacheSize);
        ctx->v_cache = (float*)calloc(1, kvCacheSize);
    }
    if (getDictInt(modelDict, "quant_kv", 0) != 0) {
        ctx->qkv_cache = rmdlQuantKvCacheCreate(nLayers, maxSeqLen, ctx->kv_dim, nKvHeads);
        ctx->use_quant_kv = (ctx->qkv_cache != NULL);
    }

    /* 5. Allocate SSM / GDN States (only when model contains SSM/recurrent layers) */
    if (hasSsm) {
        size_t ssmConvSize = (size_t)nLayers * 3 * (size_t)ctx->ssm_conv_channels * sizeof(float);
        size_t ssmRecSize  = (size_t)nLayers * (size_t)ctx->ssm_num_heads * (size_t)ctx->ssm_head_dim * (size_t)ctx->ssm_head_dim * sizeof(float);
        ctx->ssm_conv_state = (float*)calloc(1, ssmConvSize);
        ctx->ssm_recurrent_state = (float*)calloc(1, ssmRecSize);
    } else {
        ctx->ssm_conv_state = NULL;
        ctx->ssm_recurrent_state = NULL;
    }

    /* 6. Preallocate Working Activation Buffers */
    size_t normCap = (size_t)dim;
    if ((size_t)ctx->intermediate_dim > normCap) normCap = (size_t)ctx->intermediate_dim;
    if ((size_t)ctx->head_dim > normCap) normCap = (size_t)ctx->head_dim;

    size_t qCap = (size_t)nHeads * (size_t)ctx->head_dim;
    if (ctx->has_q_gate && qCap < 8192) qCap = 8192;
    if (qCap < (size_t)dim) qCap = (size_t)dim;

    size_t kvCap = (size_t)ctx->kv_dim;
    if (kvCap < 1024) kvCap = 1024;

    size_t attnOutCap = (size_t)nHeads * (size_t)ctx->head_dim;
    if (attnOutCap < (size_t)ctx->ssm_z_dim) attnOutCap = (size_t)ctx->ssm_z_dim;
    if (attnOutCap < (size_t)dim) attnOutCap = (size_t)dim;

    ctx->h_buf = (float*)calloc(1, (size_t)dim * sizeof(float)); ctx->norm_buf = (float*)calloc(1, (size_t)dim * sizeof(float));
    ctx->norm_weight_buf = (float*)calloc(1, normCap * sizeof(float));
    ctx->q_buf = (float*)calloc(1, qCap * sizeof(float));
    ctx->k_buf = (float*)calloc(1, kvCap * sizeof(float)); ctx->v_buf = (float*)calloc(1, kvCap * sizeof(float));
    ctx->attn_out_buf    = (float*)calloc(1, attnOutCap * sizeof(float));
    ctx->gate_buf        = (float*)calloc(1, ((size_t)ctx->intermediate_dim > qCap ? (size_t)ctx->intermediate_dim : qCap) * sizeof(float));
    ctx->up_buf          = (float*)calloc(1, (size_t)ctx->intermediate_dim * sizeof(float));
    ctx->ffn_out_buf     = (float*)calloc(1, ((size_t)dim > (size_t)ctx->intermediate_dim ? (size_t)dim : (size_t)ctx->intermediate_dim) * sizeof(float));
    ctx->logits_buf      = (float*)calloc(1, (size_t)ctx->vocab_size * sizeof(float));
    if (hasSsm) {
        ctx->ssm_qkv_buf     = (float*)calloc(1, (size_t)ctx->ssm_qkv_dim * sizeof(float));
        ctx->ssm_conv_buf    = (float*)calloc(1, (size_t)ctx->ssm_conv_channels * sizeof(float));
        ctx->ssm_z_buf       = (float*)calloc(1, (size_t)ctx->ssm_z_dim * sizeof(float));
        ctx->ssm_alpha_buf   = (float*)calloc(1, (size_t)ctx->ssm_num_heads * sizeof(float));
        ctx->ssm_beta_buf    = (float*)calloc(1, (size_t)ctx->ssm_num_heads * sizeof(float));
    } else {
        ctx->ssm_qkv_buf     = NULL;
        ctx->ssm_conv_buf    = NULL;
        ctx->ssm_z_buf       = NULL;
        ctx->ssm_alpha_buf   = NULL;
        ctx->ssm_beta_buf    = NULL;
    }
    ctx->current_pos = 0;

    Value mmapVal;
    if (dictGetByCString(modelDict, "__rmdl_mmap__", &mmapVal) && IS_INT(mmapVal)) ctx->mmap_file = (RmdlMmapFile*)(uintptr_t)AS_INT(mmapVal);
    Value fpVal;
    if ((dictGetByCString(modelDict, "__filepath__", &fpVal) || dictGetByCString(modelDict, "filepath", &fpVal) || dictGetByCString(modelDict, "source_gguf", &fpVal)) && IS_STRING(fpVal)) {
        if (ctx->mmap_file && ctx->mmap_file->addr) {
            const RmdlHeader* mh = (const RmdlHeader*)ctx->mmap_file->addr;
            if (mh->vocabCount > 0 && mh->vocabLen > 0) {
                size_t vOff = sizeof(RmdlHeader) + (size_t)mh->metadataLen + (size_t)mh->graphLen + (size_t)mh->weightsLen;
                if (vOff + mh->vocabLen <= ctx->mmap_file->size) {
                    ctx->vocab = rmdlVocabDeserializeFromMemory((const uint8_t*)ctx->mmap_file->addr + vOff, mh->vocabCount, mh->vocabLen);
                }
                if (!ctx->vocab && ctx->mmap_file->size > (size_t)(mh->vocabLen + 4)) {
                    size_t trailerOff = ctx->mmap_file->size - 4 - (size_t)mh->vocabLen;
                    ctx->vocab = rmdlVocabDeserializeFromMemory((const uint8_t*)ctx->mmap_file->addr + trailerOff, mh->vocabCount, mh->vocabLen);
                }
            }
        }
        if (!ctx->vocab) ctx->vocab = rmdlVocabLoad(AS_CSTRING(fpVal));
        if (ctx->vocab) {
            if (ctx->vocab->n_merges == 0) {
                rmdlVocabLoadMergesCompanion(ctx->vocab, AS_CSTRING(fpVal));
            }
            fprintf(stderr, "[RMDL Vocab] Loaded vocabulary (%d tokens, %d merges, Standalone Native RMDL)\n",
                    ctx->vocab->count, ctx->vocab->n_merges);
        }
    }
    Value loraVal;
    if (dictGetByCString(modelDict, "lora", &loraVal)) {
        if (IS_INT(loraVal)) {
            ctx->lora = (RmdlLoraAdapter*)(uintptr_t)AS_INT(loraVal);
        } else if (IS_STRING(loraVal)) {
            const char* lp = AS_CSTRING(loraVal);
            if (lp && strlen(lp) > 0) {
                RmdlLoraAdapter* loadedLora = rmdlLoraLoad(lp);
                if (loadedLora) {
                    /* Geometry check happens in AttachLora; a rejected adapter
                     * is freed there and ctx->lora stays NULL. */
                    rmdlTransformerAttachLora(ctx, loadedLora);
                }
                if (ctx->lora) {
                    fprintf(stderr, "[RMDL LoRA] Attached dynamic LoRA adapter: '%s' (rank=%d, alpha=%.1f, layers=%d)\n",
                            lp, ctx->lora->rank, ctx->lora->alpha, ctx->lora->n_layers);
                } else {
                    fprintf(stderr, "[RMDL LoRA] Warning: Failed to load a usable LoRA adapter from '%s'\n", lp);
                }
            }
        }
    }
    if (!ctx->lora) {
        // Auto-detect companion sidecar: <modelPath>.lora
        Value fpSidecar;
        if ((dictGetByCString(modelDict, "__filepath__", &fpSidecar) ||
             dictGetByCString(modelDict, "filepath", &fpSidecar) ||
             dictGetByCString(modelDict, "source_gguf", &fpSidecar)) && IS_STRING(fpSidecar)) {
            char sidecarPath[512];
            snprintf(sidecarPath, sizeof(sidecarPath), "%s.lora", AS_CSTRING(fpSidecar));
            FILE* sf = fopen(sidecarPath, "rb");
            if (sf) {
                fclose(sf);
                RmdlLoraAdapter* sidecarLora = rmdlLoraLoad(sidecarPath);
                if (sidecarLora) rmdlTransformerAttachLora(ctx, sidecarLora);
                if (ctx->lora) {
                    fprintf(stderr, "[RMDL LoRA] Auto-detected companion adapter: '%s' (rank=%d, alpha=%.1f)\n",
                            sidecarPath, ctx->lora->rank, ctx->lora->alpha);
                }
            }
        }
    }
    int64_t cacheMb = getDictInt(modelDict, "nvme_cache", 0);
    if (cacheMb <= 0) cacheMb = getDictInt(modelDict, "neuron_cache", 0);
    if (cacheMb > 0) {
        int maxE = (int)((cacheMb * 1024 * 1024) / 512);
        ctx->neuron_cache = rmdlNeuronCacheCreate(maxE < 128 ? 128 : maxE, 512);
    }

    if (!useGpu && ctx->mmap_file && ctx->mmap_file->addr) {
        size_t coreBytes = ctx->mmap_file->size / 4;
        if (coreBytes > 0) rmdlMmapLockCore(ctx->mmap_file, 0, coreBytes);
    }

    /* Attach Optional Semantic Topic Index (Sparse FFN) */
    Value tiVal;
    bool hasTopic = false;
    if (dictGetByCString(modelDict, "topic_index", &tiVal)) {
        if ((IS_STRING(tiVal) && strcmp(AS_CSTRING(tiVal), "true") == 0) || (IS_BOOL(tiVal) && AS_BOOL(tiVal))) hasTopic = true;
    }
    if (!hasTopic && (getDictInt(modelDict, "flags", 0) & (RMDL_FLAG_TOPIC_INDEXED | RMDL_FLAG_CEREBELLUM))) hasTopic = true;
    /* Honesty guard: sparse routing only makes sense with a TRAINED router.
     * Converted GGUF/MLX models carry hash-noise routers until they are
     * distilled, and they are tagged `router_trained=false`. The topic-index and
     * cerebellum structures are still created (so context introspection and
     * downstream tooling keep working), but the FFN compute path stays dense
     * until the router has genuinely been trained. Absent metadata defaults to
     * trained = true, so existing trained models are unaffected. */
    ctx->router_trained = true;
    {
        Value rtVal;
        if (dictGetByCString(modelDict, "router_trained", &rtVal)) {
            if (IS_BOOL(rtVal) && !AS_BOOL(rtVal)) ctx->router_trained = false;
            else if (IS_STRING(rtVal)) {
                const char* rt = AS_CSTRING(rtVal);
                if (strcmp(rt, "false") == 0 || strcmp(rt, "0") == 0) ctx->router_trained = false;
            }
        }
    }
    if (hasTopic) {
        int numTopics = (int)getDictInt(modelDict, "num_topics", 8);
        float coreRatio = 0.25f;
        Value crVal;
        if (dictGetByCString(modelDict, "core_ratio", &crVal)) {
            coreRatio = IS_NUMBER(crVal) ? (float)AS_NUMBER(crVal) : (IS_STRING(crVal) ? (float)atof(AS_CSTRING(crVal)) : 0.25f);
        }
        ctx->topic_index = rmdlTopicIndexCreate(ctx->dim, ctx->intermediate_dim, numTopics, coreRatio);
        if (ctx->topic_index) {
            Value tkVal, thVal, cbVal;
            if (dictGetByCString(modelDict, "top_k", &tkVal)) ctx->topic_index->topK = IS_INT(tkVal) ? (int)AS_INT(tkVal) : atoi(AS_CSTRING(tkVal));
            if (dictGetByCString(modelDict, "threshold", &thVal)) ctx->topic_index->threshold = IS_NUMBER(thVal) ? (float)AS_NUMBER(thVal) : (float)atof(AS_CSTRING(thVal));
            bool hasCb = (getDictInt(modelDict, "flags", 0) & RMDL_FLAG_CEREBELLUM) != 0;
            if (!hasCb && dictGetByCString(modelDict, "cerebellum", &cbVal)) hasCb = (IS_STRING(cbVal) && strcmp(AS_CSTRING(cbVal), "true") == 0) || (IS_BOOL(cbVal) && AS_BOOL(cbVal));
            if (hasCb) {
                int rank = (int)getDictInt(modelDict, "gate_rank", RMDL_CEREBELLUM_DEFAULT_RANK);
                RmdlCerebellumGate* cb = rmdlCerebellumCreate(ctx->dim, ctx->intermediate_dim, rank, ctx->topic_index->threshold);
                if (cb) rmdlTopicIndexAttachCerebellum(ctx->topic_index, cb);
            }
            ctx->active_neuron_mask = (uint8_t*)calloc(1, (size_t)ctx->intermediate_dim);
            /* Load trained router weights (written by `rudy train-router`).
             * Falls back to hash-noise init when absent (router_trained=false
             * keeps the compute path dense via the honesty guard). */
            {
                Value sdVal2, rcVal, rpVal, cbaVal, cbbVal;
                if (dictGetByCString(modelDict, "state_dict", &sdVal2) && IS_DICT(sdVal2)) {
                    ObjDict* sd2 = AS_DICT(sdVal2);
                    if (dictGetByCString(sd2, "router_centroids", &rcVal) && IS_TENSOR(rcVal)) {
                        ObjTensor* rtc = AS_TENSOR(rcVal);
                        const double* cd = tensorGetDataOrDequant(rtc);
                        if (cd && rtc->ndim >= 2) {
                            int64_t rows = rtc->shape[0], cols = rtc->shape[1];
                            if (rows > ctx->topic_index->numTopics) rows = ctx->topic_index->numTopics;
                            if (cols > ctx->topic_index->centroidDim) cols = ctx->topic_index->centroidDim;
                            for (int64_t t = 0; t < rows; t++)
                                for (int64_t j = 0; j < cols; j++)
                                    ctx->topic_index->categories[t].centroid[j] =
                                        (float)cd[t * rtc->shape[1] + j];
                        }
                    }
                    if (dictGetByCString(sd2, "router_proj", &rpVal) && IS_TENSOR(rpVal)) {
                        ObjTensor* rtp = AS_TENSOR(rpVal);
                        const double* pd = tensorGetDataOrDequant(rtp);
                        if (pd && rtp->ndim >= 2 && ctx->topic_index->projMatrix) {
                            int64_t rows = rtp->shape[0], cols = rtp->shape[1];
                            if (rows > ctx->topic_index->hiddenDim) rows = ctx->topic_index->hiddenDim;
                            if (cols > ctx->topic_index->centroidDim) cols = ctx->topic_index->centroidDim;
                            for (int64_t i = 0; i < rows; i++)
                                for (int64_t j = 0; j < cols; j++)
                                    ctx->topic_index->projMatrix[i * ctx->topic_index->centroidDim + j] =
                                        (float)pd[i * rtp->shape[1] + j];
                        }
                    }
                    if (ctx->topic_index->cerebellum &&
                        dictGetByCString(sd2, "cb_weightA", &cbaVal) && IS_TENSOR(cbaVal) &&
                        dictGetByCString(sd2, "cb_weightB", &cbbVal) && IS_TENSOR(cbbVal)) {
                        RmdlCerebellumGate* cb2 = ctx->topic_index->cerebellum;
                        ObjTensor* tA = AS_TENSOR(cbaVal);
                        ObjTensor* tB = AS_TENSOR(cbbVal);
                        const double* dA = tensorGetDataOrDequant(tA);
                        const double* dB = tensorGetDataOrDequant(tB);
                        if (dA && tA->ndim >= 2) {
                            int64_t rows = tA->shape[0], cols = tA->shape[1];
                            if (rows > cb2->hiddenDim) rows = cb2->hiddenDim;
                            if (cols > cb2->rank) cols = cb2->rank;
                            for (int64_t i = 0; i < rows; i++)
                                for (int64_t r = 0; r < cols; r++)
                                    cb2->weightA[i * cb2->rank + r] =
                                        (float)dA[i * tA->shape[1] + r];
                        }
                        if (dB && tB->ndim >= 2) {
                            int64_t rows = tB->shape[0], cols = tB->shape[1];
                            if (rows > cb2->numBlocks) rows = cb2->numBlocks;
                            if (cols > cb2->rank) cols = cb2->rank;
                            for (int64_t b = 0; b < rows; b++)
                                for (int64_t r = 0; r < cols; r++)
                                    cb2->weightB[b * cb2->rank + r] =
                                        (float)dB[b * tB->shape[1] + r];
                        }
                    }
                }
            }
        }
    }

    /* Attach Optional Dendritic Micro-Neuron Architecture */
    Value denVal;
    bool hasDendritic = false;
    if (dictGetByCString(modelDict, "dendritic", &denVal)) {
        if ((IS_STRING(denVal) && strcmp(AS_CSTRING(denVal), "true") == 0) || (IS_BOOL(denVal) && AS_BOOL(denVal))) hasDendritic = true;
    }
    if (hasDendritic) {
        ctx->has_dendritic = true;
        ctx->num_dendrites = (int)getDictInt(modelDict, "num_dendrites", 8);
        if (ctx->num_dendrites < 1) ctx->num_dendrites = 8;
    }

    /* 7. CUDA GPU Offload */
    if (useGpu && rmdlCudaIsAvailable()) {
        int uploaded = 0, skipped = 0;
        for (int32_t i = 0; i < ctx->n_layers; i++) {
            RmdlLayerWeights* lw = &ctx->layers[i];
            if (lw->q_proj) { if (rmdlTensorUploadToGpu(lw->q_proj)) uploaded++; else skipped++; }
            if (lw->k_proj) { if (rmdlTensorUploadToGpu(lw->k_proj)) uploaded++; else skipped++; }
            if (lw->v_proj) { if (rmdlTensorUploadToGpu(lw->v_proj)) uploaded++; else skipped++; }
            if (lw->out_proj) { if (rmdlTensorUploadToGpu(lw->out_proj)) uploaded++; else skipped++; }
            if (lw->qkv_proj) { if (rmdlTensorUploadToGpu(lw->qkv_proj)) uploaded++; else skipped++; }
            if (lw->gate_proj) { if (rmdlTensorUploadToGpu(lw->gate_proj)) uploaded++; else skipped++; }
            if (lw->up_proj) { if (rmdlTensorUploadToGpu(lw->up_proj)) uploaded++; else skipped++; }
            if (lw->down_proj) { if (rmdlTensorUploadToGpu(lw->down_proj)) uploaded++; else skipped++; }
            if (lw->attn_gate) { if (rmdlTensorUploadToGpu(lw->attn_gate)) uploaded++; else skipped++; }
#ifdef _WIN32
            // Paced working-set eviction: periodically flush mmap staging pages every 2 layers (~14 tensors)
            if ((i % 2) == 1) {
                SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
            }
#endif
        }
        if (ctx->embd_weight) {
            if (rmdlTensorUploadToGpu(ctx->embd_weight)) uploaded++; else skipped++;
        }
        if (ctx->lm_head_weight && ctx->lm_head_weight != ctx->embd_weight) {
            if (rmdlTensorUploadToGpu(ctx->lm_head_weight)) uploaded++; else skipped++;
        }
        /* Wait for all asynchronous DMA tensor uploads to finish before layer registration */
        rmdlCudaUploadSync();
#ifdef _WIN32
        // Flush transient embd/lm_head staging pages immediately after DMA upload
        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif

        ctx->n_gpu_tensors = uploaded;
        ctx->n_cpu_tensors = skipped;
        ctx->gpu_resident = (rmdlCudaResidentAvailable() && ctx->n_gpu_tensors > 0 && skipped == 0);
        ctx->gpu_fallback_cpu = (skipped > 0);

        if (skipped > 0) {
            ensureCpuKvCache(ctx);
        }

        // Initialize 100% VRAM Resident Pipeline if available
        if (rmdlCudaFullResidentAvailable() && ctx->n_gpu_tensors > 0 && skipped == 0) {
            if (rmdlCudaFullResidentInit(ctx->n_layers, ctx->max_seq_len, (int)ctx->dim,
                                         ctx->n_heads, ctx->n_kv_heads, (int)ctx->head_dim, (int)ctx->kv_dim,
                                         (int)ctx->rope_dim, (int)ctx->intermediate_dim, (int)ctx->vocab_size,
                                         ctx->norm_eps, ctx->rope_theta, ctx->scale_res, ctx->scale_embd, ctx->scale_lmhead)) {
                for (int32_t i = 0; i < ctx->n_layers; i++) {
                    RmdlLayerWeights* lw = &ctx->layers[i];
                    rmdlCudaFullResidentUploadLayerNorms(i, lw->attn_norm_f, lw->ffn_norm_f, lw->q_norm_f, lw->k_norm_f);
                    float dendAlpha = 0.0f;
                    if (ctx->has_dendritic) {
                        int nd = ctx->num_dendrites < 1 ? 8 : ctx->num_dendrites;
                        float ratio = (float)nd / 4.0f;
                        if (ratio < 0.25f) ratio = 0.25f;
                        dendAlpha = 0.05f * (1.0f + 0.02f * logf(ratio));
                        if (dendAlpha < 0.02f) dendAlpha = 0.02f;
                        if (dendAlpha > 0.08f) dendAlpha = 0.08f;
                    }
                    int is_out_q4 = (lw->out_proj && ((uint32_t)lw->out_proj->intParam1 & RMDL_FLAG_Q4_0)) ? 1 : 0;
                    int is_down_q4 = (lw->down_proj && ((uint32_t)lw->down_proj->intParam1 & RMDL_FLAG_Q4_0)) ? 1 : 0;
                    rmdlCudaFullResidentRegisterLayer(
                        i,
                        lw->q_proj ? lw->q_proj->gpuDevice : NULL,
                        lw->k_proj ? lw->k_proj->gpuDevice : NULL,
                        lw->v_proj ? lw->v_proj->gpuDevice : NULL,
                        lw->out_proj ? lw->out_proj->gpuDevice : NULL,
                        lw->gate_proj ? lw->gate_proj->gpuDevice : NULL,
                        lw->up_proj ? lw->up_proj->gpuDevice : NULL,
                        lw->down_proj ? lw->down_proj->gpuDevice : NULL,
                        dendAlpha, is_out_q4, is_down_q4);
                }
                if (ctx->out_norm_f) {
                    rmdlCudaFullResidentUploadOutNorm(ctx->out_norm_f);
                }
                ObjTensor* lmHead = ctx->lm_head_weight ? ctx->lm_head_weight : ctx->embd_weight;
                int is_lmhead_q4 = (lmHead && ((uint32_t)lmHead->intParam1 & RMDL_FLAG_Q4_0)) ? 1 : 0;
                ObjTensor* emb = ctx->embd_weight;
                int is_embd_q8 = (emb && ((uint32_t)emb->intParam1 & RMDL_FLAG_Q8_0)) ? 1 : 0;
                rmdlCudaFullResidentRegisterHead(
                    lmHead ? lmHead->gpuDevice : NULL,
                    is_lmhead_q4,
                    emb ? emb->gpuDevice : NULL,
                    is_embd_q8);
                ctx->gpu_resident = true;
#ifdef _WIN32
                // Trim transient DMA staging pages from host working set now that weights reside in VRAM
                SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#endif
                float* pinLogits = rmdlCudaFullResidentGetPinnedLogits();
                if (pinLogits != NULL) {
                    if (ctx->logits_buf && !ctx->logits_buf_is_pinned) {
                        free(ctx->logits_buf);
                    }
                    ctx->logits_buf = pinLogits;
                    ctx->logits_buf_is_pinned = true;
                }
                if (ctx->neuron_sparsity > 0.0f || ctx->layer_skip_mask > 0 ||
                    ctx->layer_skip_interval > 0 || ctx->early_exit_layer > 0) {
                    rmdlCudaFullResidentSetPassiveActive(
                        ctx->neuron_sparsity, ctx->layer_skip_mask,
                        ctx->layer_skip_interval, ctx->early_exit_layer);
                    fprintf(stderr, "[RMDL PASSIVE-ACTIVE] Configured GPU: neuron_sparsity=%.4f, layer_skip_mask=0x%llx, layer_skip_interval=%d, early_exit=%d\n",
                            ctx->neuron_sparsity, (unsigned long long)ctx->layer_skip_mask,
                            ctx->layer_skip_interval, ctx->early_exit_layer);
                }
                // Hardware warm-up turn to prime GPU instruction caches & eliminate 1st-turn cold slump
                if (ctx->gpu_resident && rmdlCudaFullResidentAvailable()) {
                    rmdlCudaFullResidentForwardToken(1, 0, ctx->logits_buf);
                    rmdlCudaFullResidentClearKv();
                }
            }
        }

        if (skipped > 0) {
            fprintf(stderr, "[RMDL CUDA] Uploaded %d quantized weight matrices to NVIDIA GPU VRAM (Q4_0/Q8_0); %d tensors stay on CPU (unsupported quant or mmap-shared)%s\n",
                    uploaded, skipped,
                    ctx->gpu_resident ? "; 100% Full VRAM Resident Pipeline ON" : "; resident VRAM activations OFF");
        } else {
            fprintf(stderr, "[RMDL CUDA] 100%% GPU Offload: Uploaded all %d quantized weight matrices to NVIDIA GPU VRAM (Q4_0/Q8_0)%s\n",
                    uploaded,
                    ctx->gpu_resident ? "; 100% Full VRAM Resident Pipeline ON" : "; resident VRAM activations OFF");
        }
    } else if (useGpu) {
        ctx->n_gpu_tensors = 0;
        ctx->n_cpu_tensors = -1; // unknown: CUDA backend missing
        fprintf(stderr, "[RMDL CUDA] GPU requested (--gpu) but rudy_cuda backend unavailable; running on CPU (AVX2/OpenMP)\n");
    }

    /* The context owns raw KV caches and work buffers invisible to the
     * GC; register it with the VM so a dropped model dict cannot leak
     * them past freeVM(). Explicit torch.close_model() unregisters on
     * its own; freeVM() drains anything still tracked at teardown. */
    trackVmResource(ctx, closeTransformerResource);
    return ctx;
}

/* Audit triage 1.1: a .lora adapter may declare any in_dim/out_dim, while
 * rmdlLoraApply() only knows the projection's own sizes and the engine strides
 * the model's activation buffers (q_buf/k_buf/v_buf/...). An oversized out_dim
 * therefore writes past those buffers on the first generated token. Reject an
 * adapter whose geometry does not match this model before it is attached. */
static bool rmdlEngineProjectionFits(const RmdlLoraProjection* proj, int64_t inDim, int64_t outDim) {
    if (!proj || !proj->a || !proj->b) return true;   /* projection absent: nothing to apply */
    if (proj->rank <= 0 || proj->rank > 4096) return false;
    if (proj->in_dim <= 0 || proj->out_dim <= 0) return false;
    if ((int64_t)proj->in_dim != inDim) return false;
    if (outDim >= 0 && (int64_t)proj->out_dim != outDim) return false;
    return true;
}

static bool rmdlEngineLoraFits(const RmdlTransformerContext* ctx, const RmdlLoraAdapter* lora) {
    if (!ctx || !lora) return false;
    if (lora->n_layers <= 0 || lora->n_layers > RMDL_LORA_MAX_LAYERS) return false;
    if (ctx->n_layers > 0 && lora->n_layers > ctx->n_layers) return false;

    const int64_t dim = ctx->dim;
    const int64_t qDim = (int64_t)ctx->n_heads * ctx->head_dim;
    const int64_t kvDim = ctx->kv_dim;
    const int64_t interDim = ctx->intermediate_dim;
    if (dim <= 0 || qDim <= 0 || kvDim <= 0 || interDim <= 0) return false;

    for (int32_t l = 0; l < lora->n_layers; l++) {
        const RmdlLoraLayer* lay = &lora->layers[l];
        /* The gated-attention layout packs q and gate in one 8192-column block,
         * so only the input width is comparable there. */
        if (!rmdlEngineProjectionFits(&lay->q_proj, dim, ctx->has_q_gate ? -1 : qDim)) return false;
        if (!rmdlEngineProjectionFits(&lay->k_proj, dim, kvDim)) return false;
        if (!rmdlEngineProjectionFits(&lay->v_proj, dim, kvDim)) return false;
        if (!rmdlEngineProjectionFits(&lay->out_proj, qDim, dim)) return false;
        if (!rmdlEngineProjectionFits(&lay->gate_proj, dim, interDim)) return false;
        if (!rmdlEngineProjectionFits(&lay->up_proj, dim, interDim)) return false;
        if (!rmdlEngineProjectionFits(&lay->down_proj, interDim, dim)) return false;
    }
    return true;
}

void rmdlTransformerAttachLora(RmdlTransformerContext* ctx, RmdlLoraAdapter* lora) {
    if (!ctx) return;
    if (lora != NULL && !rmdlEngineLoraFits(ctx, lora)) {
        fprintf(stderr,
                "[RMDL LoRA] Rejected adapter: its projection geometry does not match this "
                "model (dim=%lld, q_dim=%lld, kv_dim=%lld, intermediate=%lld, layers=%d)\n",
                (long long)ctx->dim, (long long)((int64_t)ctx->n_heads * ctx->head_dim),
                (long long)ctx->kv_dim, (long long)ctx->intermediate_dim, (int)lora->n_layers);
        rmdlLoraFree(lora);
        return;
    }
    if (ctx->lora && ctx->lora != lora) rmdlLoraFree(ctx->lora);
    ctx->lora = lora;
}

void rmdlTransformerClearKV(RmdlTransformerContext* ctx) {
    if (!ctx) return;
    if (ctx->gpu_resident && rmdlCudaFullResidentAvailable()) {
        rmdlCudaFullResidentClearKv();
    }
    if (ctx->k_cache && ctx->v_cache) {
        size_t kvCacheSize = (size_t)ctx->n_layers * (size_t)ctx->max_seq_len * (size_t)ctx->kv_dim * sizeof(float);
        memset(ctx->k_cache, 0, kvCacheSize); memset(ctx->v_cache, 0, kvCacheSize);
    }
    if (ctx->qkv_cache) {
        int32_t nKvH = (ctx->n_kv_heads > 0) ? ctx->n_kv_heads : 1;
        rmdlQuantKvCacheReset(ctx->qkv_cache, ctx->n_layers, ctx->max_seq_len, ctx->kv_dim, nKvH);
    }
    if (ctx->ssm_conv_state) memset(ctx->ssm_conv_state, 0, (size_t)ctx->n_layers * 3 * (size_t)ctx->ssm_conv_channels * sizeof(float));
    if (ctx->ssm_recurrent_state) memset(ctx->ssm_recurrent_state, 0, (size_t)ctx->n_layers * (size_t)ctx->ssm_num_heads * (size_t)ctx->ssm_head_dim * (size_t)ctx->ssm_head_dim * sizeof(float));
    ctx->current_pos = 0;
}

void rmdlTransformerFree(RmdlTransformerContext* ctx) {
    if (!ctx) return;
    /* Explicit close (torch.close_model): drop the teardown-registry
     * node so freeVM() will not free this context a second time. */
    untrackVmResource(ctx);
    if (ctx->gpu_resident && rmdlCudaFullResidentAvailable()) {
        rmdlCudaFullResidentFree();
    }
    if (ctx->vocab) { rmdlVocabFree(ctx->vocab); ctx->vocab = NULL; }
    if (ctx->lora)  { rmdlLoraFree(ctx->lora); ctx->lora = NULL; }
    if (ctx->topic_index) { rmdlTopicIndexFree(ctx->topic_index); ctx->topic_index = NULL; }
    if (ctx->neuron_cache) { rmdlNeuronCacheFree(ctx->neuron_cache); ctx->neuron_cache = NULL; }
    if (ctx->active_neuron_mask) { free(ctx->active_neuron_mask); ctx->active_neuron_mask = NULL; }
    if (ctx->qkv_cache) { rmdlQuantKvCacheFree(ctx->qkv_cache); ctx->qkv_cache = NULL; }
    for (int32_t i = 0; i < ctx->n_layers; i++) {
        RmdlLayerWeights* lw = &ctx->layers[i];
        if (lw->q_proj && lw->q_proj->gpuDevice) { rmdlCudaFreeWeights(lw->q_proj->gpuDevice); lw->q_proj->gpuDevice = NULL; }
        if (lw->k_proj && lw->k_proj->gpuDevice) { rmdlCudaFreeWeights(lw->k_proj->gpuDevice); lw->k_proj->gpuDevice = NULL; }
        if (lw->v_proj && lw->v_proj->gpuDevice) { rmdlCudaFreeWeights(lw->v_proj->gpuDevice); lw->v_proj->gpuDevice = NULL; }
        if (lw->out_proj && lw->out_proj->gpuDevice) { rmdlCudaFreeWeights(lw->out_proj->gpuDevice); lw->out_proj->gpuDevice = NULL; }
        if (lw->qkv_proj && lw->qkv_proj->gpuDevice) { rmdlCudaFreeWeights(lw->qkv_proj->gpuDevice); lw->qkv_proj->gpuDevice = NULL; }
        if (lw->gate_proj && lw->gate_proj->gpuDevice) { rmdlCudaFreeWeights(lw->gate_proj->gpuDevice); lw->gate_proj->gpuDevice = NULL; }
        if (lw->up_proj && lw->up_proj->gpuDevice) { rmdlCudaFreeWeights(lw->up_proj->gpuDevice); lw->up_proj->gpuDevice = NULL; }
        if (lw->down_proj && lw->down_proj->gpuDevice) { rmdlCudaFreeWeights(lw->down_proj->gpuDevice); lw->down_proj->gpuDevice = NULL; }
        if (lw->attn_gate && lw->attn_gate->gpuDevice) { rmdlCudaFreeWeights(lw->attn_gate->gpuDevice); lw->attn_gate->gpuDevice = NULL; }
        free(lw->attn_norm_f); free(lw->ffn_norm_f);
        free(lw->q_norm_f); free(lw->k_norm_f);
        free(lw->ssm_conv1d_f);
    }
    if (ctx->embd_weight && ctx->embd_weight->gpuDevice) {
        rmdlCudaFreeWeights(ctx->embd_weight->gpuDevice);
        ctx->embd_weight->gpuDevice = NULL;
    }
    if (ctx->lm_head_weight && ctx->lm_head_weight->gpuDevice && ctx->lm_head_weight != ctx->embd_weight) {
        rmdlCudaFreeWeights(ctx->lm_head_weight->gpuDevice);
        ctx->lm_head_weight->gpuDevice = NULL;
    }
    free(ctx->out_norm_f);
    free(ctx->k_cache); free(ctx->v_cache);
    free(ctx->ssm_conv_state); free(ctx->ssm_recurrent_state);
    free(ctx->h_buf); free(ctx->norm_buf); free(ctx->norm_weight_buf);
    free(ctx->q_buf); free(ctx->k_buf); free(ctx->v_buf);
    free(ctx->attn_out_buf); free(ctx->gate_buf); free(ctx->up_buf);
    free(ctx->ffn_out_buf);
    if (!ctx->logits_buf_is_pinned) free(ctx->logits_buf);
    free(ctx->ssm_qkv_buf); free(ctx->ssm_conv_buf);
    free(ctx->ssm_z_buf); free(ctx->ssm_alpha_buf); free(ctx->ssm_beta_buf);
    if (ctx->prev_prompt_tokens) free(ctx->prev_prompt_tokens);
    free(ctx);
}

/* ========================================================================
 * Dendritic Micro-Neuron Compartmental SwiGLU Kernels
 * ======================================================================== */

void rmdlDendriticSwiglu(float* gateBuf, const float* upBuf, int64_t ffnDim, int numDendrites) {
    if (!gateBuf || !upBuf) return;
    if (numDendrites < 1) numDendrites = 8;
    float ratio = (float)numDendrites / 4.0f;
    if (ratio < 0.25f) ratio = 0.25f;
    float alpha = 0.05f * (1.0f + 0.02f * logf(ratio));
    if (alpha < 0.02f) alpha = 0.02f;
    if (alpha > 0.08f) alpha = 0.08f;

    for (int64_t d = 0; d < ffnDim; d++) {
        float g = gateBuf[d];
        float silu_g = (g < -10.0f) ? 0.0f : ((g > 10.0f) ? g : (g / (1.0f + expf(-g))));
        float z = silu_g * upBuf[d];
        float dendMod = 1.0f + alpha * tanhf(z);
        gateBuf[d] = z * dendMod;
    }
}

void rmdlSparseDendriticSwiglu(float* gateBuf, const float* upBuf, int64_t ffnDim, const uint8_t* activeMask,
                               float activeGain, float inactiveGain, int numDendrites) {
    if (!gateBuf || !upBuf) return;
    if (activeGain <= 0.0f) activeGain = 1.0f;
    if (numDendrites < 1) numDendrites = 8;
    float ratio = (float)numDendrites / 4.0f;
    if (ratio < 0.25f) ratio = 0.25f;
    float alpha = 0.15f * (1.0f + 0.05f * logf(ratio));
    if (alpha < 0.05f) alpha = 0.05f;
    if (alpha > 0.35f) alpha = 0.35f;

    if (activeMask != NULL) {
        for (int64_t d = 0; d < ffnDim; d++) {
            float g = gateBuf[d];
            float silu_g = (g < -10.0f) ? 0.0f : ((g > 10.0f) ? g : (g / (1.0f + expf(-g))));
            float z = silu_g * upBuf[d];
            float dendMod = 1.0f + alpha * tanhf(z);
            gateBuf[d] = (z * dendMod) * (activeMask[d] ? activeGain : inactiveGain);
        }
    } else {
        rmdlDendriticSwiglu(gateBuf, upBuf, ffnDim, numDendrites);
    }
}

/* ========================================================================
 * 2. Forward Single Token (Hybrid Qwen3Next Architecture)
 * ======================================================================== */

bool rmdlTransformerPrefillSequence(RmdlTransformerContext* ctx, const int64_t* tokenIds, int count, int startPos, float* outLogits) {
    if (!ctx || !tokenIds || count <= 0) return false;
    double t0 = 0;
    bool do_prof = (getenv("RMDL_PROFILE") != NULL);
    if (do_prof) t0 = rmdl_now_ms();

    bool ok = false;
    if (count == 1) {
        ok = rmdlTransformerForwardToken(ctx, tokenIds[0], startPos, outLogits);
    } else if (ctx->gpu_resident && rmdlCudaFullResidentAvailable() && !ctx->lora && !ctx->has_q_gate &&
        ctx->layers[0].q_proj && ctx->layers[0].q_proj->gpuDevice) {
        ObjTensor* emb = ctx->embd_weight;
        if (emb && emb->gpuDevice && ((uint32_t)emb->intParam1 & RMDL_FLAG_Q8_0)) {
            // Hardware Zero-Host-Sync Native Batch Prefill Sequence Pipeline
            ok = rmdlCudaFullResidentPrefillSequence(tokenIds, count, startPos, outLogits);
        }
    }

    if (!ok && count > 1) {
        // Fallback: sequential token-by-token
        for (int i = 0; i < count; i++) {
            if (!rmdlTransformerForwardToken(ctx, tokenIds[i], startPos + i, (i == count - 1) ? outLogits : NULL)) {
                return false;
            }
        }
        ok = true;
    }

    if (do_prof) {
        double dur = rmdl_now_ms() - t0;
        fprintf(stderr, "[RMDL_PREFILL_PROFILE count=%d startPos=%d] Total prefill: %.2f ms (%.1f tok/s)\n",
                count, startPos, dur, (count > 0 && dur > 0) ? (count / (dur / 1000.0)) : 0.0);
    }
    return ok;
}

bool rmdlTransformerForwardToken(RmdlTransformerContext* ctx, int64_t tokenId, int pos, float* outLogits) {
    if (!ctx) return false;
    int64_t dim = ctx->dim;
    int32_t nLayers = ctx->n_layers;

    bool do_prof = (getenv("RMDL_PROFILE") != NULL);
    double t_start = 0, t0 = 0;
    double t_embd = 0, t_qkv = 0, t_attn = 0, t_out = 0, t_ffn = 0, t_lmhead = 0;
    if (do_prof) t_start = rmdl_now_ms();

    if (ctx->gpu_resident && rmdlCudaFullResidentAvailable() && !ctx->lora && !ctx->has_q_gate &&
        ctx->layers[0].q_proj && ctx->layers[0].q_proj->gpuDevice) {
        // Fast 100% VRAM Resident Pipeline (Zero intermediate CPU-GPU syncs, Single-Dispatch Token Forward)
        if (do_prof) t0 = rmdl_now_ms();

        ObjTensor* emb = ctx->embd_weight;
        if (!(emb && emb->gpuDevice && ((uint32_t)emb->intParam1 & RMDL_FLAG_Q8_0))) {
            if (tokenId < 0 || (ctx->vocab_size > 0 && tokenId >= ctx->vocab_size)) tokenId = 0;
            rmdlDequantizeEmbeddingRow(emb, tokenId, ctx->h_buf, dim);
            if (ctx->scale_embd > 0.0f && ctx->scale_embd != 1.0f) {
                for (int64_t d = 0; d < dim; d++) ctx->h_buf[d] *= ctx->scale_embd;
            }
            rmdlCudaFullResidentStageH(ctx->h_buf);
        }

        bool ok = rmdlCudaFullResidentForwardToken(tokenId, pos, outLogits);

        if (do_prof && outLogits != NULL) {
            double total_ms = rmdl_now_ms() - t_start;
            static int prof_count = 0;
            if ((prof_count++ % 10) == 0) {
                fprintf(stderr, "[RMDL_RESIDENT_PROFILE pos=%d] Total forward: %.2f ms (Single-Dispatch Full GPU Pipeline)\n",
                        pos, total_ms);
            }
        }
        return ok;
    }

    /* Fallback / Standard CPU execution path: lazily allocate host KV-cache if not yet present */
    ensureCpuKvCache(ctx);

    /* 1. Token Embedding Lookup */
    if (do_prof) t0 = rmdl_now_ms();
    if (ctx->embd_weight) {
        if (tokenId < 0 || (ctx->vocab_size > 0 && tokenId >= ctx->vocab_size)) {
            tokenId = 0;
        }
        rmdlDequantizeEmbeddingRow(ctx->embd_weight, tokenId, ctx->h_buf, dim);
        if (ctx->scale_embd > 0.0f && ctx->scale_embd != 1.0f) {
            for (int64_t d = 0; d < dim; d++) ctx->h_buf[d] *= ctx->scale_embd;
        }
    } else {
        memset(ctx->h_buf, 0, (size_t)dim * sizeof(float));
    }
    if (do_prof) t_embd += (rmdl_now_ms() - t0);

    // Grouped-GEMV VRAM path: norms/attention/act-fns run on CPU staging
    // buffers while GEMV weights stay resident in VRAM. GEMVs sharing one
    // input (q/k/v, gate/up, ...) are batched: one H2D upload + N device
    // kernels + one sync per group. See rmdlCudaGroupGemv().

    /* Triage 1.1: real capacities (in floats) of the activation buffers below,
     * mirroring the allocations in rmdlTransformerCreate(). An adapter declares
     * its own in_dim/out_dim, so every LoRA application is bounds-checked
     * against the buffer it targets. */
    int64_t loraQCap = (int64_t)ctx->n_heads * ctx->head_dim;
    if (ctx->has_q_gate && loraQCap < 8192) loraQCap = 8192;
    if (loraQCap < dim) loraQCap = dim;
    int64_t loraKvCap = ctx->kv_dim;
    if (loraKvCap < 1024) loraKvCap = 1024;
    int64_t loraAttnOutCap = (int64_t)ctx->n_heads * ctx->head_dim;
    if (loraAttnOutCap < ctx->ssm_z_dim) loraAttnOutCap = ctx->ssm_z_dim;
    if (loraAttnOutCap < dim) loraAttnOutCap = dim;
    int64_t loraGateCap = ((int64_t)ctx->intermediate_dim > loraQCap) ? (int64_t)ctx->intermediate_dim : loraQCap;
    int64_t loraFfnOutCap = ((int64_t)dim > ctx->intermediate_dim) ? (int64_t)dim : ctx->intermediate_dim;

    /* 2. Layer-by-Layer Forward Pass */
    for (int32_t l = 0; l < nLayers; l++) {
        /* Passive-Active Layer Skipping on CPU */
        bool is_passive = false;
        if (ctx->early_exit_layer > 0 && l >= ctx->early_exit_layer) {
            break;
        } else if (ctx->layer_skip_mask != 0 && (l < 64) && ((ctx->layer_skip_mask & (1ULL << l)) != 0)) {
            is_passive = true;
        } else if (ctx->layer_skip_interval > 1 && (l % ctx->layer_skip_interval) == 1 && l != 0 && l != nLayers - 1) {
            is_passive = true;
        }
        if (is_passive) continue;

        RmdlLayerWeights* lw = &ctx->layers[l];

        /* Input RMSNorm */
        rmdlRMSNorm(ctx->h_buf, lw->attn_norm_f, ctx->norm_buf, dim, ctx->norm_eps);

        bool isAttn = (lw->q_proj != NULL);

        if (isAttn) {
            /* ----------------------------------------------------------------
             * Type A: Standard Multi-Head Attention with Q-Gate and GQA
             * ---------------------------------------------------------------- */
            int64_t hDim = ctx->head_dim;
            int32_t nHeads = ctx->n_heads;
            int32_t nKvHeads = ctx->n_kv_heads;
            int64_t kvDim = ctx->kv_dim;

            if (do_prof) t0 = rmdl_now_ms();
            if (ctx->has_q_gate) {
                /* Q & Gate Projection (Qwen3.8 Gated Attention) */
                rmdlDispatchGemv(ctx->norm_buf, lw->q_proj, ctx->attn_out_buf, dim, 8192);
                if (ctx->lora && l < ctx->lora->n_layers) {
                    rmdlLoraApplyBounded(&ctx->lora->layers[l].q_proj, ctx->norm_buf, ctx->attn_out_buf, dim, loraAttnOutCap);
                }
                for (int32_t h = 0; h < nHeads; h++) {
                    const float* srcHead = ctx->attn_out_buf + (int64_t)h * 512;
                    memcpy(ctx->q_buf + (int64_t)h * hDim, srcHead, (size_t)hDim * sizeof(float));
                    memcpy(ctx->gate_buf + (int64_t)h * hDim, srcHead + 256, (size_t)hDim * sizeof(float));
                }
            } else {
                /* Standard Multi-Head / Grouped-Query Attention (LLaMA / MiniCPM) */
                int64_t qDim = (int64_t)nHeads * hDim;
                ObjTensor* qkvW[3] = { lw->q_proj, lw->k_proj, lw->v_proj };
                float* qkvO[3] = { ctx->q_buf, ctx->k_buf, ctx->v_buf };
                int64_t qkvD[3] = { qDim, kvDim, kvDim };
                if (!rmdlCudaGroupGemv(ctx->norm_buf, dim, qkvW, qkvO, qkvD, NULL, 3)) {
                    rmdlDispatchGemv(ctx->norm_buf, lw->q_proj, ctx->q_buf, dim, qDim);
                    rmdlDispatchGemv(ctx->norm_buf, lw->k_proj, ctx->k_buf, dim, kvDim);
                    rmdlDispatchGemv(ctx->norm_buf, lw->v_proj, ctx->v_buf, dim, kvDim);
                }
                if (ctx->lora && l < ctx->lora->n_layers) {
                    rmdlLoraApplyBounded(&ctx->lora->layers[l].q_proj, ctx->norm_buf, ctx->q_buf, dim, loraQCap);
                }
            }

            /* K & V Projections (Q-gate path only; standard path already grouped above) */
            if (ctx->has_q_gate) {
                ObjTensor* kvW[2] = { lw->k_proj, lw->v_proj };
                float* kvO[2] = { ctx->k_buf, ctx->v_buf };
                int64_t kvD[2] = { kvDim, kvDim };
                if (!rmdlCudaGroupGemv(ctx->norm_buf, dim, kvW, kvO, kvD, NULL, 2)) {
                    rmdlDispatchGemv(ctx->norm_buf, lw->k_proj, ctx->k_buf, dim, kvDim);
                    rmdlDispatchGemv(ctx->norm_buf, lw->v_proj, ctx->v_buf, dim, kvDim);
                }
            }
            if (ctx->lora && l < ctx->lora->n_layers) {
                rmdlLoraApplyBounded(&ctx->lora->layers[l].k_proj, ctx->norm_buf, ctx->k_buf, dim, loraKvCap);
                rmdlLoraApplyBounded(&ctx->lora->layers[l].v_proj, ctx->norm_buf, ctx->v_buf, dim, loraKvCap);
            }
            if (do_prof) t_qkv += (rmdl_now_ms() - t0);

            if (do_prof) t0 = rmdl_now_ms();

            /* Per-Head Q & K RMSNorm */
            if (lw->q_norm_f) {
                for (int32_t h = 0; h < nHeads; h++) {
                    float* qHead = ctx->q_buf + (int64_t)h * hDim;
                    rmdlRMSNorm(qHead, lw->q_norm_f, qHead, hDim, ctx->norm_eps);
                }
            }
            if (lw->k_norm_f) {
                for (int32_t h = 0; h < nKvHeads; h++) {
                    float* kHead = ctx->k_buf + (int64_t)h * hDim;
                    rmdlRMSNorm(kHead, lw->k_norm_f, kHead, hDim, ctx->norm_eps);
                }
            }

            /* RoPE Rotary Embedding */
            rmdlApplyRoPE(ctx->q_buf, ctx->k_buf, pos, hDim, ctx->rope_dim, nHeads, nKvHeads, ctx->rope_theta);

            /* Store in KV Cache (Quantized INT8 or Full FP32) */
            int safePos = (pos >= ctx->max_seq_len) ? (ctx->max_seq_len - 1) : pos;
            if (ctx->use_quant_kv && ctx->qkv_cache) {
                rmdlQuantKvCacheStoreToken(ctx->qkv_cache, l, safePos, ctx->max_seq_len, kvDim, nKvHeads, hDim, ctx->k_buf, ctx->v_buf);
            } else {
                size_t kvOff = ((size_t)l * (size_t)ctx->max_seq_len + (size_t)safePos) * (size_t)kvDim;
                memcpy(ctx->k_cache + kvOff, ctx->k_buf, (size_t)kvDim * sizeof(float));
                memcpy(ctx->v_cache + kvOff, ctx->v_buf, (size_t)kvDim * sizeof(float));
            }

            /* FlashAttention-2 Online Softmax Multi-Head Attention (arbitrary context length, zero scratch allocations) */
            float qkScale = 1.0f / sqrtf((float)hDim);
            int evalLen = pos + 1;
            if (evalLen > ctx->max_seq_len) evalLen = ctx->max_seq_len;
            int gqaRatio = (nKvHeads > 0) ? (nHeads / nKvHeads) : 1;
            if (gqaRatio <= 0) gqaRatio = 1;
            size_t layerKvOffset = (size_t)l * (size_t)ctx->max_seq_len * (size_t)kvDim;
            int32_t h;
#if defined(_OPENMP)
            if (evalLen > 512) {
#pragma omp parallel for schedule(static)
                for (h = 0; h < nHeads; h++) {
                    int32_t kvHead = h / gqaRatio;
                    const float* qH = ctx->q_buf + (int64_t)h * hDim;
                    float* outH = ctx->attn_out_buf + (int64_t)h * hDim;

                    if (ctx->use_quant_kv && ctx->qkv_cache) {
                        rmdlFlashAttentionOnlineSoftmaxI8(qH, ctx->qkv_cache, l, evalLen, ctx->max_seq_len, kvDim, kvHead, hDim, qkScale, outH);
                    } else {
                        rmdlFlashAttentionOnlineSoftmaxF32(qH, ctx->k_cache, ctx->v_cache, evalLen, ctx->max_seq_len, kvDim, kvHead, hDim, qkScale, layerKvOffset, outH);
                    }
                }
            } else {
                for (h = 0; h < nHeads; h++) {
                    int32_t kvHead = h / gqaRatio;
                    const float* qH = ctx->q_buf + (int64_t)h * hDim;
                    float* outH = ctx->attn_out_buf + (int64_t)h * hDim;

                    if (ctx->use_quant_kv && ctx->qkv_cache) {
                        rmdlFlashAttentionOnlineSoftmaxI8(qH, ctx->qkv_cache, l, evalLen, ctx->max_seq_len, kvDim, kvHead, hDim, qkScale, outH);
                    } else {
                        rmdlFlashAttentionOnlineSoftmaxF32(qH, ctx->k_cache, ctx->v_cache, evalLen, ctx->max_seq_len, kvDim, kvHead, hDim, qkScale, layerKvOffset, outH);
                    }
                }
            }
#else
            for (h = 0; h < nHeads; h++) {
                int32_t kvHead = h / gqaRatio;
                const float* qH = ctx->q_buf + (int64_t)h * hDim;
                float* outH = ctx->attn_out_buf + (int64_t)h * hDim;

                if (ctx->use_quant_kv && ctx->qkv_cache) {
                    rmdlFlashAttentionOnlineSoftmaxI8(qH, ctx->qkv_cache, l, evalLen, ctx->max_seq_len, kvDim, kvHead, hDim, qkScale, outH);
                } else {
                    rmdlFlashAttentionOnlineSoftmaxF32(qH, ctx->k_cache, ctx->v_cache, evalLen, ctx->max_seq_len, kvDim, kvHead, hDim, qkScale, layerKvOffset, outH);
                }
            }
#endif
            if (do_prof) t_attn += (rmdl_now_ms() - t0);

            if (do_prof) t0 = rmdl_now_ms();
            if (ctx->has_q_gate) {
                /* Elementwise Gating: attn_out *= sigmoid(gate) */
                for (int64_t d = 0; d < 4096; d++) {
                    ctx->attn_out_buf[d] *= stable_sigmoid(ctx->gate_buf[d]);
                }

                /* Output Projection */
                rmdlDispatchGemv(ctx->attn_out_buf, lw->out_proj, ctx->ffn_out_buf, 4096, dim);
            } else {
                int64_t attnOutDim = (int64_t)nHeads * hDim;
                rmdlDispatchGemv(ctx->attn_out_buf, lw->out_proj, ctx->ffn_out_buf, attnOutDim, dim);
            }

            if (ctx->lora && l < ctx->lora->n_layers) {
                rmdlLoraApplyBounded(&ctx->lora->layers[l].out_proj, ctx->attn_out_buf, ctx->ffn_out_buf, loraAttnOutCap, loraFfnOutCap);
            }
            if (ctx->scale_res > 0.0f && ctx->scale_res != 1.0f) {
                for (int64_t d = 0; d < dim; d++) ctx->h_buf[d] += ctx->ffn_out_buf[d] * ctx->scale_res;
            } else {
                for (int64_t d = 0; d < dim; d++) ctx->h_buf[d] += ctx->ffn_out_buf[d];
            }
            if (do_prof) t_out += (rmdl_now_ms() - t0);
        } else if (ctx->ssm_conv_state != NULL && ctx->ssm_qkv_buf != NULL) {
            /* ----------------------------------------------------------------
             * Type B: Gated Delta Net (GDN / Linear Attention / SSM)
             * ---------------------------------------------------------------- */
            int64_t qkvDim = ctx->ssm_qkv_dim > 0 ? ctx->ssm_qkv_dim : 8192;
            int64_t zDim   = ctx->ssm_z_dim > 0 ? ctx->ssm_z_dim : 4096;
            int32_t ssmH   = ctx->ssm_num_heads > 0 ? ctx->ssm_num_heads : 32;
            int64_t convCh = ctx->ssm_conv_channels > 0 ? ctx->ssm_conv_channels : qkvDim;

            /* 1. Projections */
            if (lw->qkv_proj != NULL) {
                rmdlDispatchGemv(ctx->norm_buf, lw->qkv_proj, ctx->ssm_qkv_buf, dim, qkvDim);
                if (ctx->lora && l < ctx->lora->n_layers) {
                    rmdlLoraApplyBounded(&ctx->lora->layers[l].qkv_proj, ctx->norm_buf, ctx->ssm_qkv_buf, dim, ctx->ssm_qkv_dim);
                }
            } else {
                memset(ctx->ssm_qkv_buf, 0, (size_t)qkvDim * sizeof(float));
            }

            if (lw->attn_gate) rmdlDispatchGemv(ctx->norm_buf, lw->attn_gate, ctx->ssm_z_buf, dim, zDim);
            else memset(ctx->ssm_z_buf, 0, (size_t)zDim * sizeof(float));
            if (lw->ssm_alpha) rmdlDispatchGemv(ctx->norm_buf, lw->ssm_alpha, ctx->ssm_alpha_buf, dim, ssmH);
            else memset(ctx->ssm_alpha_buf, 0, (size_t)ssmH * sizeof(float));
            if (lw->ssm_beta)  rmdlDispatchGemv(ctx->norm_buf, lw->ssm_beta, ctx->ssm_beta_buf, dim, ssmH);
            else memset(ctx->ssm_beta_buf, 0, (size_t)ssmH * sizeof(float));

            /* 2. Causal 1D Depthwise Convolution (Kernel Size 4) on convCh Channels */
            float* conv_hist = ctx->ssm_conv_state + (size_t)l * 3 * (size_t)convCh;
            const float* W_conv = lw->ssm_conv1d_f;
            for (int64_t c = 0; c < convCh; c++) {
                float c0 = conv_hist[0 * convCh + c];
                float c1 = conv_hist[1 * convCh + c];
                float c2 = conv_hist[2 * convCh + c];
                float c3 = ctx->ssm_qkv_buf[c];
                float sum = c3;
                if (W_conv != NULL) {
                    sum = c0 * W_conv[c * 4 + 0] +
                          c1 * W_conv[c * 4 + 1] +
                          c2 * W_conv[c * 4 + 2] +
                          c3 * W_conv[c * 4 + 3];
                }
                ctx->ssm_conv_buf[c] = stable_silu(sum);
                conv_hist[0 * convCh + c] = c1;
                conv_hist[1 * convCh + c] = c2;
                conv_hist[2 * convCh + c] = c3;
            }

            /* 3. L2 Normalization on Q and K */
            int qkHeads = ssmH / 2;
            if (qkHeads <= 0) qkHeads = ssmH;
            int64_t qkHDim = 128;
            int64_t kOffset = (int64_t)qkHeads * qkHDim;
            for (int h = 0; h < qkHeads; h++) {
                float* q_h = ctx->ssm_conv_buf + h * qkHDim;
                float sum_sq_q = 0.0f;
                for (int i = 0; i < qkHDim; i++) sum_sq_q += q_h[i] * q_h[i];
                float scale_q = 1.0f / fmaxf(sqrtf(sum_sq_q), 1e-6f);
                for (int i = 0; i < qkHDim; i++) q_h[i] *= scale_q;

                float* k_h = ctx->ssm_conv_buf + kOffset + h * qkHDim;
                float sum_sq_k = 0.0f;
                for (int i = 0; i < qkHDim; i++) sum_sq_k += k_h[i] * k_h[i];
                float scale_k = 1.0f / fmaxf(sqrtf(sum_sq_k), 1e-6f);
                for (int i = 0; i < qkHDim; i++) k_h[i] *= scale_k;
            }

            /* 4. Recurrent Gated Delta Net Step across ssmH Heads */
            const float gdn_scale = 1.0f / sqrtf((float)qkHDim);
            float* rec_state_layer = ctx->ssm_recurrent_state + (size_t)l * (size_t)ssmH * 16384;
            int64_t vOffset = kOffset * 2;

            for (int h = 0; h < ssmH; h++) {
                float beta_val = stable_sigmoid(ctx->ssm_beta_buf[h]);
                float a_biased = ctx->ssm_alpha_buf[h] + lw->ssm_dt_f[h % 32];
                float a_softplus = (a_biased > 20.0f) ? a_biased : ((a_biased < -80.0f) ? 0.0f : logf(1.0f + expf(a_biased)));
                float gate_val = a_softplus * lw->ssm_a_f[h % 32];
                float decay = (gate_val < -80.0f) ? 0.0f : ((gate_val > 0.0f) ? 1.0f : expf(gate_val));
                float* Sh = rec_state_layer + (size_t)h * 16384;

                for (int elem = 0; elem < 16384; elem++) Sh[elem] *= decay;

                const float* q_ptr = ctx->ssm_conv_buf + (h % qkHeads) * qkHDim;
                const float* k_ptr = ctx->ssm_conv_buf + kOffset + (h % qkHeads) * qkHDim;
                const float* v_ptr = ctx->ssm_conv_buf + vOffset + h * qkHDim;

                float delta[128];
                for (int j = 0; j < 128; j++) {
                    float dot = 0.0f;
                    const float* row = Sh + j * 128;
                    for (int i = 0; i < 128; i++) dot += row[i] * k_ptr[i];
                    delta[j] = (v_ptr[j] - dot) * beta_val;
                }
                for (int j = 0; j < 128; j++) {
                    float d = delta[j];
                    float* row = Sh + j * 128;
                    for (int i = 0; i < 128; i++) row[i] += d * k_ptr[i];
                }
                float* out_h = ctx->attn_out_buf + h * 128;
                for (int j = 0; j < 128; j++) {
                    float dot = 0.0f;
                    const float* row = Sh + j * 128;
                    for (int i = 0; i < 128; i++) dot += row[i] * q_ptr[i];
                    out_h[j] = dot * gdn_scale;
                }
            }

            /* 5. Gated Normalization: RMSNorm per head + SiLU(z) gating */
            for (int h = 0; h < ssmH; h++) {
                float* out_h = ctx->attn_out_buf + h * 128;
                rmdlRMSNorm(out_h, lw->ssm_norm_f, out_h, 128, ctx->norm_eps);
            }
            for (int64_t d = 0; d < zDim; d++) {
                ctx->attn_out_buf[d] *= stable_silu(ctx->ssm_z_buf[d]);
            }

            /* 6. Output projection & residual */
            if (lw->ssm_out != NULL) {
                rmdlDispatchGemv(ctx->attn_out_buf, lw->ssm_out, ctx->ffn_out_buf, zDim, dim);
                if (ctx->lora && l < ctx->lora->n_layers) {
                    rmdlLoraApplyBounded(&ctx->lora->layers[l].ssm_out, ctx->attn_out_buf, ctx->ffn_out_buf, loraAttnOutCap, loraFfnOutCap);
                }
                for (int64_t d = 0; d < dim; d++) ctx->h_buf[d] += ctx->ffn_out_buf[d];
            }
        }

        /* Post-Attention FFN (SwiGLU) */
        if (do_prof) t0 = rmdl_now_ms();
        if (lw->ffn_norm_f) {
            rmdlRMSNorm(ctx->h_buf, lw->ffn_norm_f, ctx->norm_buf, dim, ctx->norm_eps);
        } else if (lw->ffn_norm) {
            dequantize1DToFloat(lw->ffn_norm, ctx->norm_weight_buf, dim);
            rmdlRMSNorm(ctx->h_buf, ctx->norm_weight_buf, ctx->norm_buf, dim, ctx->norm_eps);
        } else {
            rmdlRMSNorm(ctx->h_buf, NULL, ctx->norm_buf, dim, ctx->norm_eps);
        }

        if (lw->gate_proj && lw->up_proj && lw->down_proj) {
            int64_t ffnDim = ctx->intermediate_dim;
            float dendAlpha = 0.0f;
            if (ctx->has_dendritic) {
                int nd = ctx->num_dendrites < 1 ? 8 : ctx->num_dendrites;
                float ratio = (float)nd / 4.0f;
                if (ratio < 0.25f) ratio = 0.25f;
                dendAlpha = 0.05f * (1.0f + 0.02f * logf(ratio));
                if (dendAlpha < 0.02f) dendAlpha = 0.02f;
                if (dendAlpha > 0.08f) dendAlpha = 0.08f;
            }

            bool ffnFused = false;
            if (!ctx->lora && !(ctx->topic_index && ctx->active_neuron_mask && ctx->router_trained)) {
                ffnFused = rmdlCudaFfnQ4(ctx->norm_buf, lw->gate_proj, lw->up_proj, lw->down_proj,
                                         ctx->ffn_out_buf, dim, ffnDim, dendAlpha);
            }

            if (!ffnFused) {
                if (ctx->topic_index && ctx->active_neuron_mask && ctx->router_trained) {
                    if (l == 0 || (l % 7 == 0)) rmdlTopicIndexRoute(ctx->topic_index, ctx->norm_buf, ctx->active_neuron_mask, NULL);
                    if (ctx->mmap_file && (l + 1 < ctx->n_layers)) {
                        RmdlLayerWeights* nxt = &ctx->layers[l + 1];
                        if (nxt->gate_proj && nxt->gate_proj->gpuPointer) {
                            const uint8_t* nxtAddr = (const uint8_t*)nxt->gate_proj->gpuPointer;
                            const uint8_t* base = (const uint8_t*)ctx->mmap_file->addr;
                            if (nxtAddr >= base && nxtAddr < base + ctx->mmap_file->size) {
                                rmdlMmapPrefetchRange(ctx->mmap_file, (size_t)(nxtAddr - base), 4 * 1024 * 1024);
                            }
                        }
                    }
                    rmdlDispatchSparseGemv(ctx->norm_buf, lw->gate_proj, ctx->gate_buf, dim, ffnDim, ctx->active_neuron_mask);
                    rmdlDispatchSparseGemv(ctx->norm_buf, lw->up_proj, ctx->up_buf, dim, ffnDim, ctx->active_neuron_mask);
                    if (ctx->has_dendritic) {
                        rmdlSparseDendriticSwiglu(ctx->gate_buf, ctx->up_buf, ffnDim, ctx->active_neuron_mask,
                                                  ctx->topic_index->activeGain, ctx->topic_index->inactiveGain,
                                                  ctx->num_dendrites);
                    } else {
                        rmdlSparseSwiglu(ctx->gate_buf, ctx->up_buf, ffnDim, ctx->active_neuron_mask,
                                         ctx->topic_index->activeGain, ctx->topic_index->inactiveGain);
                    }
                } else {
                    ObjTensor* guW[2] = { lw->gate_proj, lw->up_proj };
                    float* guO[2] = { ctx->gate_buf, ctx->up_buf };
                    int64_t guD[2] = { ffnDim, ffnDim };
                    if (!rmdlCudaGroupGemv(ctx->norm_buf, dim, guW, guO, guD, NULL, 2)) {
                        rmdlDispatchGemv(ctx->norm_buf, lw->gate_proj, ctx->gate_buf, dim, ffnDim);
                        rmdlDispatchGemv(ctx->norm_buf, lw->up_proj, ctx->up_buf, dim, ffnDim);
                    }
                    if (ctx->has_dendritic) {
                        rmdlDendriticSwiglu(ctx->gate_buf, ctx->up_buf, ffnDim, ctx->num_dendrites);
                    } else {
                        for (int64_t d = 0; d < ffnDim; d++) ctx->gate_buf[d] = stable_silu(ctx->gate_buf[d]) * ctx->up_buf[d];
                    }
                    if (ctx->neuron_sparsity > 0.0f) {
                        for (int64_t d = 0; d < ffnDim; d++) {
                            if (fabsf(ctx->gate_buf[d]) < ctx->neuron_sparsity) ctx->gate_buf[d] = 0.0f;
                        }
                    }
                }
                if (ctx->lora && l < ctx->lora->n_layers) {
                    rmdlLoraApplyBounded(&ctx->lora->layers[l].gate_proj, ctx->norm_buf, ctx->gate_buf, dim, loraGateCap);
                    rmdlLoraApplyBounded(&ctx->lora->layers[l].up_proj, ctx->norm_buf, ctx->up_buf, dim, ctx->intermediate_dim);
                }
                rmdlDispatchGemv(ctx->gate_buf, lw->down_proj, ctx->ffn_out_buf, ffnDim, dim);
                if (ctx->lora && l < ctx->lora->n_layers) rmdlLoraApplyBounded(&ctx->lora->layers[l].down_proj, ctx->gate_buf, ctx->ffn_out_buf, loraGateCap, loraFfnOutCap);
            }
            float rScale = (ctx->scale_res > 0.0f && ctx->scale_res != 1.0f) ? ctx->scale_res : 1.0f;
            for (int64_t d = 0; d < dim; d++) ctx->h_buf[d] += ctx->ffn_out_buf[d] * rScale;
        }
        if (do_prof) t_ffn += (rmdl_now_ms() - t0);
    }

    /* Final Output RMSNorm & LM Head */
    if (do_prof) t0 = rmdl_now_ms();
    rmdlRMSNorm(ctx->h_buf, ctx->out_norm_f, ctx->norm_buf, dim, ctx->norm_eps);
    if (outLogits != NULL) {
        ObjTensor* lmHead = ctx->lm_head_weight ? ctx->lm_head_weight : ctx->embd_weight;
        if (lmHead) {
            rmdlDispatchGemv(ctx->norm_buf, lmHead, outLogits, dim, ctx->vocab_size);
            if (ctx->scale_lmhead > 0.0f && ctx->scale_lmhead != 1.0f) {
                for (int64_t v = 0; v < ctx->vocab_size; v++) outLogits[v] *= ctx->scale_lmhead;
            }
        }
    }
    if (do_prof) {
        t_lmhead += (rmdl_now_ms() - t0);
        double total_ms = rmdl_now_ms() - t_start;
        static int prof_count = 0;
        if ((prof_count++ % 10) == 0) {
            fprintf(stderr, "[RMDL_PROFILE pos=%d] Total: %.2f ms | Embd: %.2f | QKV: %.2f | Attn(CPU): %.2f | OutProj: %.2f | FFN: %.2f | LMHead: %.2f\n",
                    pos, total_ms, t_embd, t_qkv, t_attn, t_out, t_ffn, t_lmhead);
        }
    }

    return true;
}

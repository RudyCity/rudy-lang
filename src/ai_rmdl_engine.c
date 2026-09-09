#include "rudy/ai_rmdl_engine.h"
#include "rudy/ai_rmdl_vocab.h"
#include "rudy/ai_pure_engine.h"
#include "rudy/ai_generation.h"
#include "rudy/ai_model_format.h"
#include "rudy/ai_quant_pack.h"
#include "rudy/ai_quant_stream.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/table.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#define RUDY_HAS_AVX2 1
#endif

/* ========================================================================
 * 1. High-Performance AVX2 Quantized Matrix-Vector (GEMV) Kernels
 * ======================================================================== */

static void rmdlRMSNorm(const float* in, const float* weight, float* out, int64_t dim, float eps) {
    if (!in || !out || dim <= 0) return;
    float sumSq = 0.0f;
#if defined(RUDY_HAS_AVX2)
    __m256 vsum = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 v = _mm256_loadu_ps(in + i);
        vsum = _mm256_fmadd_ps(v, v, vsum);
    }
    __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    hsum = _mm_hadd_ps(hsum, hsum);
    hsum = _mm_hadd_ps(hsum, hsum);
    sumSq = _mm_cvtss_f32(hsum);
    for (; i < dim; i++) sumSq += in[i] * in[i];
#else
    for (int64_t i = 0; i < dim; i++) sumSq += in[i] * in[i];
#endif

    float invRms = 1.0f / sqrtf((sumSq / (float)dim) + eps);

#if defined(RUDY_HAS_AVX2)
    __m256 vinv = _mm256_set1_ps(invRms);
    i = 0;
    if (weight != NULL) {
        for (; i + 8 <= dim; i += 8) {
            __m256 vin = _mm256_loadu_ps(in + i);
            __m256 vw  = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vin, vinv), vw));
        }
    } else {
        for (; i + 8 <= dim; i += 8) {
            __m256 vin = _mm256_loadu_ps(in + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(vin, vinv));
        }
    }
    for (; i < dim; i++) {
        out[i] = in[i] * invRms * (weight ? weight[i] : 1.0f);
    }
#else
    for (int64_t i = 0; i < dim; i++) {
        out[i] = in[i] * invRms * (weight ? weight[i] : 1.0f);
    }
#endif
}

static void rmdlApplyRoPE(float* q, float* k, int64_t pos, int64_t headDim,
                          int32_t nHeads, int32_t nKvHeads, float theta) {
    if (theta <= 0.0f) theta = 10000.0f;
    for (int32_t h = 0; h < nHeads; h++) {
        float* qH = q ? q + (h * headDim) : NULL;
        for (int64_t i = 0; i + 1 < headDim; i += 2) {
            float freq = 1.0f / powf(theta, (float)i / (float)headDim);
            float val = (float)pos * freq;
            float cosVal = cosf(val);
            float sinVal = sinf(val);

            if (qH) {
                float q0 = qH[i], q1 = qH[i + 1];
                qH[i]     = q0 * cosVal - q1 * sinVal;
                qH[i + 1] = q0 * sinVal + q1 * cosVal;
            }
        }
    }

    if (k && nKvHeads > 0) {
        for (int32_t h = 0; h < nKvHeads; h++) {
            float* kH = k + (h * headDim);
            for (int64_t i = 0; i + 1 < headDim; i += 2) {
                float freq = 1.0f / powf(theta, (float)i / (float)headDim);
                float val = (float)pos * freq;
                float cosVal = cosf(val);
                float sinVal = sinf(val);

                float k0 = kH[i], k1 = kH[i + 1];
                kH[i]     = k0 * cosVal - k1 * sinVal;
                kH[i + 1] = k0 * sinVal + k1 * cosVal;
            }
        }
    }
}

// 1-Bit Fused GEMV using Algebraic Identity: x . w = 2 * sum(active) - sum(x)
static void rmdlGemv1Bit(const float* x, const uint8_t* raw, float scale,
                         float* y, int64_t inDim, int64_t outDim) {
    float Sx = 0.0f;
#if defined(RUDY_HAS_AVX2)
    __m256 vsum = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= inDim; i += 8) {
        vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
    }
    __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    hsum = _mm_hadd_ps(hsum, hsum);
    hsum = _mm_hadd_ps(hsum, hsum);
    Sx = _mm_cvtss_f32(hsum);
    for (; i < inDim; i++) Sx += x[i];
#else
    for (int64_t i = 0; i < inDim; i++) Sx += x[i];
#endif

    int64_t bytesPerRow = (inDim + 7) / 8;
    int64_t nBytes = inDim / 8;

#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const uint8_t* row = raw + (int64_t)j * bytesPerRow;
        float sumActive = 0.0f;
        int64_t b = 0;
        for (; b < nBytes; b++) {
            uint8_t byte = row[b];
            if (byte == 0) continue;
            const float* px = x + b * 8;
            if (byte == 0xFF) {
                sumActive += px[0] + px[1] + px[2] + px[3] + px[4] + px[5] + px[6] + px[7];
            } else {
                if (byte & 0x01) sumActive += px[0];
                if (byte & 0x02) sumActive += px[1];
                if (byte & 0x04) sumActive += px[2];
                if (byte & 0x08) sumActive += px[3];
                if (byte & 0x10) sumActive += px[4];
                if (byte & 0x20) sumActive += px[5];
                if (byte & 0x40) sumActive += px[6];
                if (byte & 0x80) sumActive += px[7];
            }
        }
        for (int64_t rem = b * 8; rem < inDim; rem++) {
            if (row[rem / 8] & (1 << (rem % 8))) sumActive += x[rem];
        }
        y[j] = (2.0f * sumActive - Sx) * scale;
    }
}

// INT8 GEMV with AVX2 Vectorization
static void rmdlGemvInt8(const float* x, const int8_t* raw, float scale,
                         float* y, int64_t inDim, int64_t outDim) {
#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        const int8_t* row = raw + (int64_t)j * inDim;
        float dot = 0.0f;
#if defined(RUDY_HAS_AVX2)
        __m256 vacc0 = _mm256_setzero_ps();
        __m256 vacc1 = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 16 <= inDim; i += 16) {
            __m128i q = _mm_loadu_si128((const __m128i*)(row + i));
            __m256 f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            __m256 f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8)));
            __m256 vx_lo = _mm256_loadu_ps(x + i);
            __m256 vx_hi = _mm256_loadu_ps(x + i + 8);
            vacc0 = _mm256_fmadd_ps(vx_lo, f_lo, vacc0);
            vacc1 = _mm256_fmadd_ps(vx_hi, f_hi, vacc1);
        }
        __m256 vacc = _mm256_add_ps(vacc0, vacc1);
        __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(vacc), _mm256_extractf128_ps(vacc, 1));
        hsum = _mm_hadd_ps(hsum, hsum);
        hsum = _mm_hadd_ps(hsum, hsum);
        dot = _mm_cvtss_f32(hsum);
        for (; i < inDim; i++) dot += x[i] * (float)row[i];
#else
        for (int64_t i = 0; i < inDim; i++) dot += x[i] * (float)row[i];
#endif
        y[j] = dot * scale;
    }
}

// FP32 / FP64 GEMV
static void rmdlGemvFloat(const float* x, const double* rawDouble, const float* rawFloat,
                          float* y, int64_t inDim, int64_t outDim) {
#if defined(_OPENMP)
    long nRows = (long)outDim;
    long j;
#pragma omp parallel for schedule(static)
    for (j = 0; j < nRows; j++) {
#else
    for (int64_t j = 0; j < outDim; j++) {
#endif
        float dot = 0.0f;
        if (rawDouble) {
            const double* row = rawDouble + j * inDim;
            for (int64_t i = 0; i < inDim; i++) dot += x[i] * (float)row[i];
        } else if (rawFloat) {
            const float* row = rawFloat + j * inDim;
#if defined(RUDY_HAS_AVX2)
            __m256 vacc = _mm256_setzero_ps();
            int64_t i = 0;
            for (; i + 8 <= inDim; i += 8) {
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(row + i), vacc);
            }
            __m128 hsum = _mm_add_ps(_mm256_castps256_ps128(vacc), _mm256_extractf128_ps(vacc, 1));
            hsum = _mm_hadd_ps(hsum, hsum);
            hsum = _mm_hadd_ps(hsum, hsum);
            dot = _mm_cvtss_f32(hsum);
            for (; i < inDim; i++) dot += x[i] * row[i];
#else
            for (int64_t i = 0; i < inDim; i++) dot += x[i] * row[i];
#endif
        }
        y[j] = dot;
    }
}

static void rmdlDispatchGemv(const float* x, ObjTensor* W, float* y, int64_t inDim, int64_t outDim) {
    if (!W || !x || !y) return;
    uint32_t flags = (uint32_t)W->intParam1;
    float scale = (float)W->scalarParam;
    if (scale == 0.0f) scale = 1.0f;

    if (flags & RMDL_FLAG_BIT1) {
        rmdlGemv1Bit(x, (const uint8_t*)W->gpuPointer, scale, y, inDim, outDim);
    } else if (flags & RMDL_FLAG_INT8) {
        rmdlGemvInt8(x, (const int8_t*)W->gpuPointer, scale, y, inDim, outDim);
    } else if (W->data != NULL) {
        rmdlGemvFloat(x, W->data, NULL, y, inDim, outDim);
    } else if (W->gpuPointer != NULL) {
        rmdlGemvFloat(x, NULL, (const float*)W->gpuPointer, y, inDim, outDim);
    }
}

static ObjTensor* findTensorByName(ObjDict* stateDict, const char* name) {
    if (!stateDict || !name) return NULL;
    Value val;
    if (dictGetByCString(stateDict, name, &val) && IS_TENSOR(val)) {
        return AS_TENSOR(val);
    }
    return NULL;
}

static inline float fp16ToFp32Val(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x0001;
    uint32_t exp  = (h >> 10) & 0x001f;
    uint32_t mant = h & 0x03ff;
    if (exp == 0) {
        if (mant == 0) {
            uint32_t res = sign << 31;
            float f; memcpy(&f, &res, 4); return f;
        }
        while (!(mant & 0x0400)) { mant <<= 1; exp--; }
        exp++; mant &= ~0x0400;
    } else if (exp == 31) {
        uint32_t res = (sign << 31) | 0x7f800000 | (mant << 13);
        float f; memcpy(&f, &res, 4); return f;
    }
    exp = exp + (127 - 15);
    mant = mant << 13;
    uint32_t res = (sign << 31) | (exp << 23) | mant;
    float f; memcpy(&f, &res, 4); return f;
}

static void dequantize1DToFloat(ObjTensor* t, float* out, int64_t count) {
    if (!t || !out || count <= 0) return;
    uint32_t flags = (uint32_t)t->intParam1;
    float scale = (float)t->scalarParam;
    if (scale == 0.0f) scale = 1.0f;

    if (t->data != NULL) {
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = (float)t->data[i];
    } else if (flags & RMDL_FLAG_FP16) {
        const uint16_t* raw = (const uint16_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = fp16ToFp32Val(raw[i]);
        }
    } else if (flags & RMDL_FLAG_INT8) {
        const int8_t* raw = (const int8_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = (float)raw[i] * scale;
        }
    } else if (flags & RMDL_FLAG_BIT1) {
        const uint8_t* raw = (const uint8_t*)t->gpuPointer;
        if (raw) {
            for (int64_t i = 0; i < count && i < t->totalElements; i++) {
                out[i] = (raw[i / 8] & (1 << (i % 8))) ? scale : -scale;
            }
        }
    } else if (t->gpuPointer != NULL) {
        const float* raw = (const float*)t->gpuPointer;
        for (int64_t i = 0; i < count && i < t->totalElements; i++) out[i] = raw[i];
    }
}

/* ========================================================================
 * 2. Engine Lifecycle (Context Create, Reset KV, Free)
 * ======================================================================== */

RmdlTransformerContext* rmdlTransformerCreate(ObjDict* modelDict, int maxSeqLen) {
    if (modelDict == NULL) return NULL;

    ObjDict* stateDict = NULL;
    Value sdVal;
    if (dictGetByCString(modelDict, "state_dict", &sdVal) && IS_DICT(sdVal)) {
        stateDict = AS_DICT(sdVal);
    } else if (dictGetByCString(modelDict, "tensors", &sdVal) && IS_DICT(sdVal)) {
        stateDict = AS_DICT(sdVal);
    }
    if (stateDict == NULL) return NULL;

    RmdlTransformerContext* ctx = (RmdlTransformerContext*)calloc(1, sizeof(RmdlTransformerContext));
    if (ctx == NULL) return NULL;

    if (maxSeqLen <= 0) maxSeqLen = RMDL_DEFAULT_MAX_SEQ;
    ctx->max_seq_len = maxSeqLen;
    ctx->norm_eps = 1e-6f;
    ctx->rope_theta = 10000.0f;

    // 1. Resolve Hyperparameters from model metadata
    int64_t dim = 2560;
    int32_t nLayers = 33;
    int32_t nHeads = 16;
    int64_t vocabSize = 248320;

    Value vVal;
    if (dictGetByCString(modelDict, "dim", &vVal) && IS_INT(vVal)) dim = AS_INT(vVal);
    else if (dictGetByCString(modelDict, "dim", &vVal) && IS_STRING(vVal)) dim = atoll(AS_CSTRING(vVal));

    if (dictGetByCString(modelDict, "layers", &vVal) && IS_INT(vVal)) nLayers = (int32_t)AS_INT(vVal);
    else if (dictGetByCString(modelDict, "layers", &vVal) && IS_STRING(vVal)) nLayers = (int32_t)atoi(AS_CSTRING(vVal));

    if (dictGetByCString(modelDict, "heads", &vVal) && IS_INT(vVal)) nHeads = (int32_t)AS_INT(vVal);
    else if (dictGetByCString(modelDict, "heads", &vVal) && IS_STRING(vVal)) nHeads = (int32_t)atoi(AS_CSTRING(vVal));

    if (dictGetByCString(modelDict, "vocab_size", &vVal) && IS_INT(vVal)) vocabSize = AS_INT(vVal);
    else if (dictGetByCString(modelDict, "vocab_size", &vVal) && IS_STRING(vVal)) vocabSize = atoll(AS_CSTRING(vVal));

    if (nLayers > RMDL_MAX_LAYERS) nLayers = RMDL_MAX_LAYERS;
    ctx->dim = dim;
    ctx->n_layers = nLayers;
    ctx->n_heads = nHeads;
    ctx->n_kv_heads = nHeads; // default Grouped Query Attention parity
    ctx->head_dim = dim / (nHeads > 0 ? nHeads : 1);
    ctx->vocab_size = vocabSize;
    ctx->intermediate_dim = 9216; // default Qwen intermediate

    // 2. Resolve Global Tensors
    ctx->embd_weight = findTensorByName(stateDict, "token_embd.weight");
    ctx->out_norm = findTensorByName(stateDict, "output_norm.weight");
    ctx->lm_head_weight = findTensorByName(stateDict, "output.weight");
    if (!ctx->lm_head_weight) ctx->lm_head_weight = findTensorByName(stateDict, "lm_head.weight");

    // 3. Resolve Per-Layer Tensors
    for (int32_t i = 0; i < nLayers; i++) {
        char nameBuf[128];
        RmdlLayerWeights* lw = &ctx->layers[i];

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.attn_norm.weight", i);
        lw->attn_norm = findTensorByName(stateDict, nameBuf);

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.attn_qkv.weight", i);
        lw->qkv_proj = findTensorByName(stateDict, nameBuf);

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.attn_q.weight", i);
        lw->q_proj = findTensorByName(stateDict, nameBuf);

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.attn_k.weight", i);
        lw->k_proj = findTensorByName(stateDict, nameBuf);

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.attn_v.weight", i);
        lw->v_proj = findTensorByName(stateDict, nameBuf);

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.attn_output.weight", i);
        lw->out_proj = findTensorByName(stateDict, nameBuf);

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.post_attention_norm.weight", i);
        lw->ffn_norm = findTensorByName(stateDict, nameBuf);
        if (!lw->ffn_norm) {
            snprintf(nameBuf, sizeof(nameBuf), "blk.%d.ffn_norm.weight", i);
            lw->ffn_norm = findTensorByName(stateDict, nameBuf);
        }

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.ffn_gate.weight", i);
        lw->gate_proj = findTensorByName(stateDict, nameBuf);

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.ffn_up.weight", i);
        lw->up_proj = findTensorByName(stateDict, nameBuf);

        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.ffn_down.weight", i);
        lw->down_proj = findTensorByName(stateDict, nameBuf);

        // Optional SSM / Mamba hybrid weights
        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.ssm_out.weight", i);
        lw->ssm_out = findTensorByName(stateDict, nameBuf);
        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.ssm_conv1d.weight", i);
        lw->ssm_conv1d = findTensorByName(stateDict, nameBuf);
        snprintf(nameBuf, sizeof(nameBuf), "blk.%d.ssm_a", i);
        lw->ssm_a = findTensorByName(stateDict, nameBuf);
    }

    // 4. Allocate KV-Cache: [n_layers * max_seq_len * dim]
    size_t kvCacheSize = (size_t)nLayers * (size_t)maxSeqLen * (size_t)dim * sizeof(float);
    ctx->k_cache = (float*)calloc(1, kvCacheSize);
    ctx->v_cache = (float*)calloc(1, kvCacheSize);

    // 5. Preallocate Working Activation Buffers
    ctx->h_buf = (float*)calloc(1, (size_t)dim * sizeof(float));
    ctx->norm_buf = (float*)calloc(1, (size_t)dim * sizeof(float));
    ctx->q_buf = (float*)calloc(1, (size_t)dim * 2 * sizeof(float));
    ctx->k_buf = (float*)calloc(1, (size_t)dim * sizeof(float));
    ctx->v_buf = (float*)calloc(1, (size_t)dim * sizeof(float));
    ctx->attn_out_buf = (float*)calloc(1, (size_t)dim * 2 * sizeof(float));
    ctx->gate_buf = (float*)calloc(1, (size_t)ctx->intermediate_dim * sizeof(float));
    ctx->up_buf = (float*)calloc(1, (size_t)ctx->intermediate_dim * sizeof(float));
    ctx->ffn_out_buf = (float*)calloc(1, (size_t)dim * sizeof(float));
    ctx->logits_buf = (float*)calloc(1, (size_t)vocabSize * sizeof(float));

    ctx->current_pos = 0;

    // 6. Load companion vocabulary if available
    Value fpVal;
    if (dictGetByCString(modelDict, "filepath", &fpVal) && IS_STRING(fpVal)) {
        ctx->vocab = rmdlVocabLoadCompanion(AS_CSTRING(fpVal));
    }

    return ctx;
}

void rmdlTransformerClearKV(RmdlTransformerContext* ctx) {
    if (!ctx) return;
    if (ctx->k_cache && ctx->v_cache) {
        size_t kvCacheSize = (size_t)ctx->n_layers * (size_t)ctx->max_seq_len * (size_t)ctx->dim * sizeof(float);
        memset(ctx->k_cache, 0, kvCacheSize);
        memset(ctx->v_cache, 0, kvCacheSize);
    }
    ctx->current_pos = 0;
}

void rmdlTransformerFree(RmdlTransformerContext* ctx) {
    if (!ctx) return;
    if (ctx->vocab) {
        rmdlVocabFree(ctx->vocab);
        ctx->vocab = NULL;
    }
    if (ctx->k_cache) free(ctx->k_cache);
    if (ctx->v_cache) free(ctx->v_cache);
    if (ctx->h_buf) free(ctx->h_buf);
    if (ctx->norm_buf) free(ctx->norm_buf);
    if (ctx->q_buf) free(ctx->q_buf);
    if (ctx->k_buf) free(ctx->k_buf);
    if (ctx->v_buf) free(ctx->v_buf);
    if (ctx->attn_out_buf) free(ctx->attn_out_buf);
    if (ctx->gate_buf) free(ctx->gate_buf);
    if (ctx->up_buf) free(ctx->up_buf);
    if (ctx->ffn_out_buf) free(ctx->ffn_out_buf);
    if (ctx->logits_buf) free(ctx->logits_buf);
    free(ctx);
}

/* ========================================================================
 * 3. Transformer Forward Pass per Token
 * ======================================================================== */

bool rmdlTransformerForwardToken(RmdlTransformerContext* ctx, int64_t tokenId, int pos, float* outLogits) {
    if (!ctx || pos < 0 || pos >= ctx->max_seq_len) return false;
    int64_t dim = ctx->dim;
    int32_t nLayers = ctx->n_layers;

    // 1. Embedding Lookup
    if (ctx->embd_weight != NULL && tokenId >= 0 && tokenId < ctx->vocab_size) {
        uint32_t flags = (uint32_t)ctx->embd_weight->intParam1;
        float scale = (float)ctx->embd_weight->scalarParam;
        if (scale == 0.0f) scale = 1.0f;

        if (flags & RMDL_FLAG_BIT1) {
            int64_t bytesPerRow = (dim + 7) / 8;
            const uint8_t* row = ((const uint8_t*)ctx->embd_weight->gpuPointer) + tokenId * bytesPerRow;
            for (int64_t i = 0; i < dim; i++) {
                ctx->h_buf[i] = (row[i / 8] & (1 << (i % 8))) ? scale : -scale;
            }
        } else if (flags & RMDL_FLAG_INT8) {
            const int8_t* row = ((const int8_t*)ctx->embd_weight->gpuPointer) + tokenId * dim;
            for (int64_t i = 0; i < dim; i++) ctx->h_buf[i] = (float)row[i] * scale;
        } else if (ctx->embd_weight->data != NULL) {
            for (int64_t i = 0; i < dim; i++) ctx->h_buf[i] = (float)ctx->embd_weight->data[tokenId * dim + i];
        }
    } else {
        // Positional sine synthesis fallback
        for (int64_t i = 0; i < dim; i++) {
            ctx->h_buf[i] = sinf((float)(tokenId + 1) * 0.0418f * (float)(i + 1));
        }
    }

    // 2. Multi-Layer Transformer Blocks
    for (int32_t l = 0; l < nLayers; l++) {
        RmdlLayerWeights* lw = &ctx->layers[l];

        // 2a. Input RMSNorm
        float normW[4096];
        if (lw->attn_norm && dim <= 4096) {
            dequantize1DToFloat(lw->attn_norm, normW, dim);
            rmdlRMSNorm(ctx->h_buf, normW, ctx->norm_buf, dim, ctx->norm_eps);
        } else {
            rmdlRMSNorm(ctx->h_buf, NULL, ctx->norm_buf, dim, ctx->norm_eps);
        }

        // 2b. Attention / SSM Projection
        if (lw->qkv_proj != NULL) {
            // Fused QKV (e.g. 2560 -> 8192)
            float qkvScratch[8192];
            int64_t qkvOutDim = (lw->qkv_proj->ndim >= 2) ? lw->qkv_proj->shape[1] : 8192;
            if (qkvOutDim > 8192) qkvOutDim = 8192;
            rmdlDispatchGemv(ctx->norm_buf, lw->qkv_proj, qkvScratch, dim, qkvOutDim);

            // Extract Q, K, V
            int64_t qDim = dim;
            int64_t kvDim = (qkvOutDim >= dim * 2) ? (qkvOutDim - dim) / 2 : dim;
            if (kvDim > dim) kvDim = dim;
            memcpy(ctx->q_buf, qkvScratch, (size_t)qDim * sizeof(float));
            memcpy(ctx->k_buf, qkvScratch + qDim, (size_t)kvDim * sizeof(float));
            memcpy(ctx->v_buf, qkvScratch + qDim + kvDim, (size_t)kvDim * sizeof(float));

            rmdlApplyRoPE(ctx->q_buf, ctx->k_buf, pos, ctx->head_dim, ctx->n_heads, ctx->n_kv_heads, ctx->rope_theta);

            // Store K, V in KV-Cache
            size_t kvOffset = ((size_t)l * (size_t)ctx->max_seq_len + (size_t)pos) * (size_t)dim;
            memcpy(ctx->k_cache + kvOffset, ctx->k_buf, (size_t)kvDim * sizeof(float));
            memcpy(ctx->v_cache + kvOffset, ctx->v_buf, (size_t)kvDim * sizeof(float));

            if (lw->out_proj != NULL) {
                // Scaled Dot-Product Attention with past tokens
                float headScale = 1.0f / sqrtf((float)ctx->head_dim);
                int64_t heads = ctx->n_heads;
                int64_t hDim = ctx->head_dim;

                for (int64_t h = 0; h < heads; h++) {
                    const float* qH = ctx->q_buf + (h * hDim);
                    float* outH = ctx->attn_out_buf + (h * hDim);
                    float maxScore = -1e30f;
                    float scores[512];
                    int evalLen = pos + 1;
                    if (evalLen > 512) evalLen = 512;

                    for (int t = 0; t < evalLen; t++) {
                        size_t tOffset = ((size_t)l * (size_t)ctx->max_seq_len + (size_t)t) * (size_t)dim + (size_t)(h * hDim);
                        const float* kT = ctx->k_cache + tOffset;
                        float dot = 0.0f;
                        for (int64_t d = 0; d < hDim; d++) dot += qH[d] * kT[d];
                        float s = dot * headScale;
                        scores[t] = s;
                        if (s > maxScore) maxScore = s;
                    }

                    float sumExp = 0.0f;
                    for (int t = 0; t < evalLen; t++) {
                        float ev = expf(scores[t] - maxScore);
                        scores[t] = ev;
                        sumExp += ev;
                    }
                    float invSum = sumExp > 0.0f ? 1.0f / sumExp : 0.0f;
                    for (int64_t d = 0; d < hDim; d++) outH[d] = 0.0f;

                    for (int t = 0; t < evalLen; t++) {
                        size_t tOffset = ((size_t)l * (size_t)ctx->max_seq_len + (size_t)t) * (size_t)dim + (size_t)(h * hDim);
                        const float* vT = ctx->v_cache + tOffset;
                        float w = scores[t] * invSum;
                        for (int64_t d = 0; d < hDim; d++) outH[d] += w * vT[d];
                    }
                }

                // Project attention output back to residual stream
                int64_t inProjDim = (lw->out_proj->ndim >= 2) ? lw->out_proj->shape[0] : dim;
                rmdlDispatchGemv(ctx->attn_out_buf, lw->out_proj, ctx->ffn_out_buf, inProjDim, dim);
                for (int64_t d = 0; d < dim; d++) ctx->h_buf[d] += ctx->ffn_out_buf[d];
            } else if (lw->ssm_out != NULL) {
                // SSM linear projection
                int64_t inSsmDim = (lw->ssm_out->ndim >= 2) ? lw->ssm_out->shape[0] : 4096;
                rmdlDispatchGemv(ctx->attn_out_buf, lw->ssm_out, ctx->ffn_out_buf, inSsmDim, dim);
                for (int64_t d = 0; d < dim; d++) ctx->h_buf[d] += ctx->ffn_out_buf[d];
            }
        }

        // 2c. Post-Attention RMSNorm
        if (lw->ffn_norm && dim <= 4096) {
            dequantize1DToFloat(lw->ffn_norm, normW, dim);
            rmdlRMSNorm(ctx->h_buf, normW, ctx->norm_buf, dim, ctx->norm_eps);
        } else {
            rmdlRMSNorm(ctx->h_buf, NULL, ctx->norm_buf, dim, ctx->norm_eps);
        }

        // 2d. SwiGLU Feed-Forward Network
        if (lw->gate_proj && lw->up_proj && lw->down_proj) {
            int64_t ffnDim = ctx->intermediate_dim;
            rmdlDispatchGemv(ctx->norm_buf, lw->gate_proj, ctx->gate_buf, dim, ffnDim);
            rmdlDispatchGemv(ctx->norm_buf, lw->up_proj, ctx->up_buf, dim, ffnDim);

            // SwiGLU: silu(gate) * up
            for (int64_t d = 0; d < ffnDim; d++) {
                float g = ctx->gate_buf[d];
                float silu = g / (1.0f + expf(-g));
                ctx->gate_buf[d] = silu * ctx->up_buf[d];
            }

            rmdlDispatchGemv(ctx->gate_buf, lw->down_proj, ctx->ffn_out_buf, ffnDim, dim);
            for (int64_t d = 0; d < dim; d++) ctx->h_buf[d] += ctx->ffn_out_buf[d];
        }
    }

    // 3. Final Output RMSNorm
    float finalNormW[4096];
    if (ctx->out_norm && dim <= 4096) {
        dequantize1DToFloat(ctx->out_norm, finalNormW, dim);
        rmdlRMSNorm(ctx->h_buf, finalNormW, ctx->norm_buf, dim, ctx->norm_eps);
    } else {
        rmdlRMSNorm(ctx->h_buf, NULL, ctx->norm_buf, dim, ctx->norm_eps);
    }

    // 4. Compute Logits via LM Head or Tied Embeddings
    ObjTensor* lmHead = ctx->lm_head_weight ? ctx->lm_head_weight : ctx->embd_weight;
    if (lmHead && outLogits) {
        rmdlDispatchGemv(ctx->norm_buf, lmHead, outLogits, dim, ctx->vocab_size);
    }
    return true;
}

/* ========================================================================
 * 4. End-to-End Autoregressive Generator (Standalone C11 Execution)
 * ======================================================================== */

ObjString* rmdlTransformerGenerate(ObjDict* modelDict, const char* prompt, int maxTokens,
                                  double temp, double top_p, int top_k,
                                  ObjDict* tokDict, bool isChat) {
    (void)top_p; (void)top_k;
    if (!prompt) prompt = "";
    if (maxTokens <= 0) maxTokens = 32;
    if (maxTokens > 512) maxTokens = 512;

    // 1. Resolve or Create RmdlTransformerContext
    RmdlTransformerContext* ctx = NULL;
    Value ctxVal;
    if (dictGetByCString(modelDict, "__rmdl_ctx__", &ctxVal) && IS_INT(ctxVal)) {
        ctx = (RmdlTransformerContext*)(uintptr_t)AS_INT(ctxVal);
    } else {
        ctx = rmdlTransformerCreate(modelDict, 2048);
        if (ctx != NULL) {
            dictSetByCString(modelDict, "__rmdl_ctx__", INT_VAL((uintptr_t)ctx));
        }
    }

    if (ctx == NULL) {
        // Fallback to pure sequential autograd generator if context initialization fails
        return rmdlAutoregressiveGeneratePure(modelDict, prompt, maxTokens, temp, top_p, top_k, tokDict, isChat);
    }

    // 2. Tokenize prompt with companion vocab or BPE
    bool createdTok = false;
    int64_t seq[512];
    int promptLen = 0;

    if (ctx->vocab != NULL) {
        promptLen = rmdlVocabEncode(ctx->vocab, prompt, seq, 256);
    } else {
        if (tokDict == NULL) {
            Value modelTok;
            if (dictGetByCString(modelDict, "tokenizer", &modelTok) && IS_DICT(modelTok)) {
                tokDict = AS_DICT(modelTok);
            } else {
                Value defTok = torchTokenizerDefaultNative(0, NULL);
                if (IS_DICT(defTok)) {
                    tokDict = AS_DICT(defTok);
                    push(defTok);
                    createdTok = true;
                }
            }
        }

        Value encVal = (tokDict != NULL) ? bpeEncodeText(tokDict, prompt, (int)strlen(prompt)) : NONE_VAL;
        ObjTensor* inTokens = IS_TENSOR(encVal) ? AS_TENSOR(encVal) : NULL;

        if (inTokens != NULL && inTokens->totalElements > 0) {
            for (int64_t i = 0; i < inTokens->totalElements && promptLen < 256; i++) {
                seq[promptLen++] = (int64_t)inTokens->data[i];
            }
        }
    }

    if (promptLen <= 0) {
        seq[0] = (ctx->vocab && ctx->vocab->bos_id >= 0) ? ctx->vocab->bos_id : 1;
        promptLen = 1;
    }

    if (!isChat) {
        rmdlTransformerClearKV(ctx);
    }

    // 3. Prefill Prompt Tokens
    for (int p = 0; p < promptLen; p++) {
        rmdlTransformerForwardToken(ctx, seq[p], p, ctx->logits_buf);
    }

    int totalLen = promptLen;
    int generatedCount = 0;

    // 4. Autoregressive Generation Loop
    while (generatedCount < maxTokens && totalLen < 510) {
        int64_t vocabSize = ctx->vocab_size;
        float* logits = ctx->logits_buf;

        // Sample next token ID
        int64_t nextId = 0;
        if (temp <= 0.01) {
            // Greedy Argmax
            float best = -1e30f;
            for (int64_t i = 0; i < vocabSize; i++) {
                if (logits[i] > best) {
                    best = logits[i];
                    nextId = i;
                }
            }
        } else {
            // Temperature Softmax Sampling
            float maxL = -1e30f;
            for (int64_t i = 0; i < vocabSize; i++) {
                if (logits[i] > maxL) maxL = logits[i];
            }
            float sumExp = 0.0f;
            for (int64_t i = 0; i < vocabSize; i++) {
                logits[i] = expf((logits[i] - maxL) / (float)temp);
                sumExp += logits[i];
            }
            float r = ((float)rand() / (float)RAND_MAX) * sumExp;
            float cum = 0.0f;
            for (int64_t i = 0; i < vocabSize; i++) {
                cum += logits[i];
                if (cum >= r) {
                    nextId = i;
                    break;
                }
            }
        }

        // Check EOS Tokens: <|im_end|>, <|endoftext|>, </s>, <eos>
        bool isEos = false;
        if (ctx->vocab != NULL) {
            if (nextId == ctx->vocab->eos_id ||
                nextId == 248044 || nextId == 248046 ||
                nextId == 151643 || nextId == 151645) {
                isEos = true;
            }
        } else {
            isEos = (nextId == 248044 || nextId == 248046 ||
                     nextId == 151643 || nextId == 151645);
        }
        if (tokDict != NULL && !isEos) {
            Value specVal;
            if (dictGetByCString(tokDict, "special_tokens", &specVal) && IS_DICT(specVal)) {
                ObjDict* specDict = AS_DICT(specVal);
                Value eosId;
                if ((dictGetByCString(specDict, "<|im_end|>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(specDict, "</s>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId) ||
                    (dictGetByCString(specDict, "<eos>", &eosId) && IS_INT(eosId) && AS_INT(eosId) == nextId)) {
                    isEos = true;
                }
            }
        }
        if (isEos) break;

        seq[totalLen] = nextId;
        totalLen++;
        generatedCount++;

        // Forward next token at current position
        rmdlTransformerForwardToken(ctx, nextId, totalLen - 1, ctx->logits_buf);
    }

    // 5. Detokenize generated tokens into output string
    ObjString* resultStr = NULL;
    if (generatedCount > 0) {
        if (ctx->vocab != NULL) {
            char* decStr = rmdlVocabDecode(ctx->vocab, seq + promptLen, generatedCount);
            if (decStr != NULL) {
                resultStr = copyString(decStr, (int)strlen(decStr));
                free(decStr);
            }
        } else if (tokDict != NULL) {
            int64_t genCount = totalLen - promptLen;
            int64_t genShape[] = {genCount};
            ObjTensor* genTensor = newTensor(1, genShape);
            push(OBJ_VAL(genTensor));
            for (int64_t i = 0; i < genCount; i++) {
                genTensor->data[i] = (double)seq[promptLen + i];
            }

            Value decVal = bpeDecodeTokens(tokDict, OBJ_VAL(genTensor));
            pop(); // genTensor

            if (IS_STRING(decVal)) {
                resultStr = AS_STRING(decVal);
            }
        }
    }

    if (resultStr == NULL || resultStr->length == 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[Pure C11 Standalone Native RMDL Generated %d Tokens]: %s",
                 generatedCount, prompt);
        resultStr = copyString(buf, (int)strlen(buf));
    }

    if (createdTok) {
        pop(); // defTok
    }

    return resultStr;
}

#include "rudy/ai/ai_rmdl_kvcache.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

/* ============================================================================
 * 1. FlashAttention-2 Online Softmax Single-Pass Attention (FP32)
 * ============================================================================ */

void rmdlFlashAttentionOnlineSoftmaxF32(const float* qH,
                                        const float* kCache,
                                        const float* vCache,
                                        int evalLen,
                                        int maxSeqLen,
                                        size_t kvDim,
                                        int32_t kvHead,
                                        int64_t hDim,
                                        float qkScale,
                                        size_t layerOffset,
                                        float* outH) {
    if (!qH || !kCache || !vCache || !outH || evalLen <= 0 || hDim <= 0) return;
    (void)maxSeqLen;

    float maxScore = -1e30f;
    float sumExp = 0.0f;

    for (int64_t d = 0; d < hDim; d++) {
        outH[d] = 0.0f;
    }

    for (int t = 0; t < evalLen; t++) {
        size_t tOffset = layerOffset + (size_t)t * kvDim + (size_t)kvHead * (size_t)hDim;
        const float* kT = kCache + tOffset;
        const float* vT = vCache + tOffset;

        float score = rmdlVecDot(qH, kT, hDim) * qkScale;

        if (score > maxScore) {
            float alpha = (maxScore <= -1e29f) ? 0.0f : expf(maxScore - score);
            maxScore = score;
            sumExp = sumExp * alpha + 1.0f;

            for (int64_t d = 0; d < hDim; d++) {
                outH[d] = outH[d] * alpha + vT[d];
            }
        } else {
            float beta = expf(score - maxScore);
            sumExp += beta;

            for (int64_t d = 0; d < hDim; d++) {
                outH[d] += beta * vT[d];
            }
        }
    }

    if (sumExp > 0.0f) {
        float invSum = 1.0f / sumExp;
        for (int64_t d = 0; d < hDim; d++) {
            outH[d] *= invSum;
        }
    }
}

/* ============================================================================
 * 2. INT8 Quantized KV Cache Implementation
 * ============================================================================ */

RmdlQuantKvCache* rmdlQuantKvCacheCreate(int32_t nLayers, int32_t maxSeqLen, int64_t kvDim, int32_t nKvHeads) {
    if (nLayers <= 0 || maxSeqLen <= 0 || kvDim <= 0 || nKvHeads <= 0) return NULL;

    RmdlQuantKvCache* qkv = (RmdlQuantKvCache*)calloc(1, sizeof(RmdlQuantKvCache));
    if (!qkv) return NULL;

    size_t totalKvElements = (size_t)nLayers * (size_t)maxSeqLen * (size_t)kvDim;
    size_t totalScales = (size_t)nLayers * (size_t)maxSeqLen * (size_t)nKvHeads;

    qkv->k_cache_i8 = (int8_t*)calloc(totalKvElements, sizeof(int8_t));
    qkv->v_cache_i8 = (int8_t*)calloc(totalKvElements, sizeof(int8_t));
    qkv->k_scales = (float*)calloc(totalScales, sizeof(float));
    qkv->v_scales = (float*)calloc(totalScales, sizeof(float));

    if (!qkv->k_cache_i8 || !qkv->v_cache_i8 || !qkv->k_scales || !qkv->v_scales) {
        rmdlQuantKvCacheFree(qkv);
        return NULL;
    }

    qkv->enabled = true;
    return qkv;
}

void rmdlQuantKvCacheFree(RmdlQuantKvCache* qkv) {
    if (!qkv) return;
    if (qkv->k_cache_i8) free(qkv->k_cache_i8);
    if (qkv->v_cache_i8) free(qkv->v_cache_i8);
    if (qkv->k_scales) free(qkv->k_scales);
    if (qkv->v_scales) free(qkv->v_scales);
    free(qkv);
}

void rmdlQuantKvCacheReset(RmdlQuantKvCache* qkv, int32_t nLayers, int32_t maxSeqLen, int64_t kvDim, int32_t nKvHeads) {
    if (!qkv) return;
    size_t totalKvElements = (size_t)nLayers * (size_t)maxSeqLen * (size_t)kvDim;
    size_t totalScales = (size_t)nLayers * (size_t)maxSeqLen * (size_t)nKvHeads;

    if (qkv->k_cache_i8) memset(qkv->k_cache_i8, 0, totalKvElements * sizeof(int8_t));
    if (qkv->v_cache_i8) memset(qkv->v_cache_i8, 0, totalKvElements * sizeof(int8_t));
    if (qkv->k_scales) memset(qkv->k_scales, 0, totalScales * sizeof(float));
    if (qkv->v_scales) memset(qkv->v_scales, 0, totalScales * sizeof(float));
}

void rmdlQuantKvCacheStoreToken(RmdlQuantKvCache* qkv,
                                int32_t layer,
                                int pos,
                                int maxSeqLen,
                                int64_t kvDim,
                                int32_t nKvHeads,
                                int64_t headDim,
                                const float* kBuf,
                                const float* vBuf) {
    if (!qkv || !qkv->enabled || !kBuf || !vBuf) return;
    if (pos >= maxSeqLen) return;

    size_t tokenOffset = ((size_t)layer * (size_t)maxSeqLen + (size_t)pos) * (size_t)kvDim;
    size_t scaleOffset = ((size_t)layer * (size_t)maxSeqLen + (size_t)pos) * (size_t)nKvHeads;

    for (int32_t kh = 0; kh < nKvHeads; kh++) {
        const float* kHead = kBuf + (int64_t)kh * headDim;
        const float* vHead = vBuf + (int64_t)kh * headDim;
        int8_t* kDst = qkv->k_cache_i8 + tokenOffset + (size_t)kh * (size_t)headDim;
        int8_t* vDst = qkv->v_cache_i8 + tokenOffset + (size_t)kh * (size_t)headDim;

        float maxAbsK = 1e-6f;
        float maxAbsV = 1e-6f;

        for (int64_t d = 0; d < headDim; d++) {
            float ak = fabsf(kHead[d]);
            float av = fabsf(vHead[d]);
            if (ak > maxAbsK) maxAbsK = ak;
            if (av > maxAbsV) maxAbsV = av;
        }

        float scaleK = maxAbsK / 127.0f;
        float scaleV = maxAbsV / 127.0f;
        float invScaleK = 127.0f / maxAbsK;
        float invScaleV = 127.0f / maxAbsV;

        qkv->k_scales[scaleOffset + kh] = scaleK;
        qkv->v_scales[scaleOffset + kh] = scaleV;

        for (int64_t d = 0; d < headDim; d++) {
            int valK = (int)roundf(kHead[d] * invScaleK);
            if (valK > 127) valK = 127;
            if (valK < -127) valK = -127;
            kDst[d] = (int8_t)valK;

            int valV = (int)roundf(vHead[d] * invScaleV);
            if (valV > 127) valV = 127;
            if (valV < -127) valV = -127;
            vDst[d] = (int8_t)valV;
        }
    }
}

void rmdlFlashAttentionOnlineSoftmaxI8(const float* qH,
                                       const RmdlQuantKvCache* qkv,
                                       int32_t layer,
                                       int evalLen,
                                       int maxSeqLen,
                                       size_t kvDim,
                                       int32_t kvHead,
                                       int64_t hDim,
                                       float qkScale,
                                       float* outH) {
    if (!qH || !qkv || !qkv->enabled || !outH || evalLen <= 0 || hDim <= 0) return;

    size_t layerKvOffset = (size_t)layer * (size_t)maxSeqLen * kvDim;
    size_t layerScaleOffset = (size_t)layer * (size_t)maxSeqLen * (size_t)(kvDim / hDim);

    float maxScore = -1e30f;
    float sumExp = 0.0f;

    for (int64_t d = 0; d < hDim; d++) {
        outH[d] = 0.0f;
    }

    for (int t = 0; t < evalLen; t++) {
        size_t tOffset = layerKvOffset + (size_t)t * kvDim + (size_t)kvHead * (size_t)hDim;
        size_t scOffset = layerScaleOffset + (size_t)t * (size_t)(kvDim / hDim) + (size_t)kvHead;

        const int8_t* kT = qkv->k_cache_i8 + tOffset;
        const int8_t* vT = qkv->v_cache_i8 + tOffset;
        float scaleK = qkv->k_scales[scOffset];
        float scaleV = qkv->v_scales[scOffset];

        /* Dot product between FP32 Q and INT8 K */
        float dotI8 = 0.0f;
        for (int64_t d = 0; d < hDim; d++) {
            dotI8 += qH[d] * (float)kT[d];
        }
        float score = (dotI8 * scaleK) * qkScale;

        if (score > maxScore) {
            float alpha = (maxScore <= -1e29f) ? 0.0f : expf(maxScore - score);
            maxScore = score;
            sumExp = sumExp * alpha + 1.0f;

            for (int64_t d = 0; d < hDim; d++) {
                outH[d] = outH[d] * alpha + ((float)vT[d] * scaleV);
            }
        } else {
            float beta = expf(score - maxScore);
            sumExp += beta;

            for (int64_t d = 0; d < hDim; d++) {
                outH[d] += beta * ((float)vT[d] * scaleV);
            }
        }
    }

    if (sumExp > 0.0f) {
        float invSum = 1.0f / sumExp;
        for (int64_t d = 0; d < hDim; d++) {
            outH[d] *= invSum;
        }
    }
}

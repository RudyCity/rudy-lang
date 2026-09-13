#ifndef RUDY_AI_RMDL_KVCACHE_H
#define RUDY_AI_RMDL_KVCACHE_H

#include "rudy/common.h"
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * FlashAttention-2 Online Softmax Tiled Attention Engine
 *
 * Mathematically exact Online Softmax (Milakov & Gimelshein / FlashAttention-2):
 * Computes single-pass attention across arbitrary sequence lengths (up to 32k+)
 * without allocating or materializing any intermediate [SeqLen] score matrices.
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
                                        float* outH);

/* ============================================================================
 * INT8 Quantized KV Cache Structures & Operations
 * ============================================================================ */

typedef struct {
    int8_t* k_cache_i8;     /* [n_layers * max_seq_len * kv_dim] */
    int8_t* v_cache_i8;     /* [n_layers * max_seq_len * kv_dim] */
    float*  k_scales;       /* [n_layers * max_seq_len * n_kv_heads] */
    float*  v_scales;       /* [n_layers * max_seq_len * n_kv_heads] */
    bool    enabled;
} RmdlQuantKvCache;

RmdlQuantKvCache* rmdlQuantKvCacheCreate(int32_t nLayers, int32_t maxSeqLen, int64_t kvDim, int32_t nKvHeads);
void rmdlQuantKvCacheFree(RmdlQuantKvCache* qkv);
void rmdlQuantKvCacheReset(RmdlQuantKvCache* qkv, int32_t nLayers, int32_t maxSeqLen, int64_t kvDim, int32_t nKvHeads);

void rmdlQuantKvCacheStoreToken(RmdlQuantKvCache* qkv,
                                int32_t layer,
                                int pos,
                                int maxSeqLen,
                                int64_t kvDim,
                                int32_t nKvHeads,
                                int64_t headDim,
                                const float* kBuf,
                                const float* vBuf);

void rmdlFlashAttentionOnlineSoftmaxI8(const float* qH,
                                       const RmdlQuantKvCache* qkv,
                                       int32_t layer,
                                       int evalLen,
                                       int maxSeqLen,
                                       size_t kvDim,
                                       int32_t kvHead,
                                       int64_t hDim,
                                       float qkScale,
                                       float* outH);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_AI_RMDL_KVCACHE_H */

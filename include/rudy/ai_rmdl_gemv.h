#ifndef RUDY_AI_RMDL_GEMV_H
#define RUDY_AI_RMDL_GEMV_H

#include "rudy/common.h"
#include "rudy/object.h"
#include "rudy/value.h"
#include <stdint.h>
#include <stdbool.h>

void rmdlRMSNorm(const float* in, const float* weight, float* out, int64_t dim, float eps);
void rmdlApplyRoPE(float* q, float* k, int64_t pos, int64_t headDim, int64_t ropeDim,
                   int32_t nHeads, int32_t nKvHeads, float theta);
void rmdlDispatchGemv(const float* in, ObjTensor* t, float* out, int64_t inDim, int64_t outDim);
void rmdlGemvQ8_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void quantizeRowQ8_0(const float* x, void* y, int64_t k);
void rmdlGemvQ4_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void quantizeRowQ4_0(const float* x, void* y, int64_t k);
void dequantize1DToFloat(ObjTensor* t, float* out, int64_t maxCount);
void rmdlDequantizeEmbeddingRow(ObjTensor* emb, int64_t tokenId, float* out, int64_t dim);

#endif /* RUDY_AI_RMDL_GEMV_H */

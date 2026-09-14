#ifndef RUDY_AI_RMDL_GEMV_H
#define RUDY_AI_RMDL_GEMV_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include <stdint.h>
#include <stdbool.h>

void rmdlRMSNorm(const float* in, const float* weight, float* out, int64_t dim, float eps);
void rmdlApplyRoPE(float* q, float* k, int64_t pos, int64_t headDim, int64_t ropeDim,
                   int32_t nHeads, int32_t nKvHeads, float theta);

void rmdlDispatchGemv(const float* in, ObjTensor* t, float* out, int64_t inDim, int64_t outDim);
void rmdlDispatchGemvMasked(const float* in, ObjTensor* t, float* out, int64_t inDim, int64_t outDim, const uint8_t* rowMask);

// Block GEMV kernels
void rmdlGemvQ8_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ8_0_Masked(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim, const uint8_t* rowMask);
void rmdlGemvQ4_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ4_0_Masked(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim, const uint8_t* rowMask);
float rmdlVecDot(const float* a, const float* b, int64_t n);
void rmdlVecAddScaled(float* dst, const float* src, float scale, int64_t n);
void rmdlGemvQ3_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ2_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ1_58_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ1_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ05_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ025_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);

void rmdlGemvInt4(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvTernary(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvInt2(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvSubBit(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim, uint32_t flags);
void rmdlGemvFp16(const float* x, const uint16_t* raw, float* y, int64_t inDim, int64_t outDim);
void rmdlGemv1Bit(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim);

// CUDA GPU Acceleration
bool rmdlCudaIsAvailable(void);
bool rmdlTensorUploadToGpu(ObjTensor* t);
void rmdlCudaFreeWeights(void* devPtr);

// Resident-device grouped GEMV path: activations stay in VRAM between calls.
// One host upload per shared input (norm_buf, gate_buf, attn_out_buf),
// then N weight matrices stream through the same stream with one sync.
// Returns false when the new DLL symbols are unavailable (old rudy_cuda.dll).
bool rmdlCudaResidentAvailable(void);
bool rmdlCudaGroupGemv(const float* h_x, int64_t inDim,
                        ObjTensor** weights, float** h_outs,
                        int64_t* outDims, const uint8_t** masks, int n);

void dequantize1DToFloat(ObjTensor* t, float* out, int64_t maxCount);
void rmdlDequantizeEmbeddingRow(ObjTensor* emb, int64_t tokenId, float* out, int64_t dim);

#endif /* RUDY_AI_RMDL_GEMV_H */

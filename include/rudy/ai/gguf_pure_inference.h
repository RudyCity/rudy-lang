#ifndef RUDY_GGUF_PURE_INFERENCE_H
#define RUDY_GGUF_PURE_INFERENCE_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/ai/gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

// AVX2 SIMD-accelerated dot products for quantized GGUF weights
float ggufDotProductQ4_0_AVX2(const void* q4, const float* f32, int64_t k);
float ggufDotProductQ8_0_AVX2(const void* q8, const float* f32, int64_t k);

// Scaled dot-product FlashAttention-2 CPU kernel (numerically stable online softmax)
void ggufFlashAttention2Pure(const float* q, const float* kCache, const float* vCache,
                             float* out, int64_t seqLen, int64_t headDim, int64_t numHeads);

// Pure C11 autoregressive token generation for ObjGGUFModel
char* ggufModelGeneratePureC(ObjGGUFModel* model, const char* prompt, int maxTokens);

#ifdef __cplusplus
}
#endif

#endif // RUDY_GGUF_PURE_INFERENCE_H

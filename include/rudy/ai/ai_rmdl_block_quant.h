#ifndef RUDY_AI_RMDL_BLOCK_QUANT_H
#define RUDY_AI_RMDL_BLOCK_QUANT_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "rudy/ai/ai_model_format.h"

#ifdef __cplusplus
extern "C" {
#endif

// Q8_0 (32 weights per block, 34 bytes)
void quantizeRowQ8_0(const float* x, void* vy, int64_t k);
void dequantizeRowQ8_0(const RmdlBlockQ8_0* x, float* y, int64_t k);

// Q4_0 (32 weights per block, 18 bytes)
void quantizeRowQ4_0(const float* x, void* vy, int64_t k);
void dequantizeRowQ4_0(const RmdlBlockQ4_0* x, float* y, int64_t k);

// Q3_0 (32 weights per block, 14 bytes)
void quantizeRowQ3_0(const float* x, void* vy, int64_t k);
void dequantizeRowQ3_0(const RmdlBlockQ3_0* x, float* y, int64_t k);

// Q2_0 (32 weights per block, 10 bytes)
void quantizeRowQ2_0(const float* x, void* vy, int64_t k);
void dequantizeRowQ2_0(const RmdlBlockQ2_0* x, float* y, int64_t k);

// Q1_0 (32 weights per block, 6 bytes)
void quantizeRowQ1_0(const float* x, void* vy, int64_t k);
void dequantizeRowQ1_0(const RmdlBlockQ1_0* x, float* y, int64_t k);

// Q1_58_0 (32 weights per block, BitNet b1.58 Ternary, 10 bytes)
void quantizeRowQ1_58_0(const float* x, void* vy, int64_t k);
void dequantizeRowQ1_58_0(const RmdlBlockQ1_58_0* x, float* y, int64_t k);

// Q05_0 (64 weights per block, 6 bytes)
void quantizeRowQ05_0(const float* x, void* vy, int64_t k);
void dequantizeRowQ05_0(const RmdlBlockQ05_0* x, float* y, int64_t k);

// Q025_0 (128 weights per block, 6 bytes)
void quantizeRowQ025_0(const float* x, void* vy, int64_t k);
void dequantizeRowQ025_0(const RmdlBlockQ025_0* x, float* y, int64_t k);

// FP8 (E4M3 & E5M2) SOTA 8-bit floating point precision
uint8_t floatToFp8E4M3(float val);
float fp8E4M3ToFloat(uint8_t b);
uint8_t floatToFp8E5M2(float val);
float fp8E5M2ToFloat(uint8_t b);

void quantizeRowFp8E4M3(const float* x, uint8_t* y, int64_t k);
void dequantizeRowFp8E4M3(const uint8_t* x, float* y, int64_t k);
void quantizeRowFp8E5M2(const float* x, uint8_t* y, int64_t k);
void dequantizeRowFp8E5M2(const uint8_t* x, float* y, int64_t k);

// Unified row block quantizer / dequantizer dispatch
void quantizeRowBlock(uint32_t flags, const float* src, void* dst, int64_t k);
void dequantizeRowBlock(uint32_t flags, const void* src, float* dst, int64_t k);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_RMDL_BLOCK_QUANT_H

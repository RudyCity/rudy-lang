#ifndef RUDY_AI_MLX_DEQUANT_H
#define RUDY_AI_MLX_DEQUANT_H

#include "rudy/common.h"
#include "rudy/ai/ai_quant_pack.h"
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MLX_DTYPE_UNKNOWN = 0,
    MLX_DTYPE_F32,
    MLX_DTYPE_F16,
    MLX_DTYPE_BF16,
    MLX_DTYPE_U32,
    MLX_DTYPE_U8,
    MLX_DTYPE_I32,
    MLX_DTYPE_I8
} MlxDType;

static inline MlxDType mlxParseDType(const char* s) {
    if (!s) return MLX_DTYPE_UNKNOWN;
    if (strcmp(s, "F16") == 0) return MLX_DTYPE_F16;
    if (strcmp(s, "BF16") == 0) return MLX_DTYPE_BF16;
    if (strcmp(s, "F32") == 0) return MLX_DTYPE_F32;
    if (strcmp(s, "U32") == 0) return MLX_DTYPE_U32;
    if (strcmp(s, "U8") == 0) return MLX_DTYPE_U8;
    if (strcmp(s, "I32") == 0) return MLX_DTYPE_I32;
    if (strcmp(s, "I8") == 0) return MLX_DTYPE_I8;
    return MLX_DTYPE_UNKNOWN;
}

static inline float mlxDecodeFloatFast(const void* ptr, MlxDType dtype, size_t idx) {
    switch (dtype) {
        case MLX_DTYPE_F16:
            return rmdlFp16ToFloat(((const uint16_t*)ptr)[idx]);
        case MLX_DTYPE_BF16:
            return rmdlBf16ToFloat(((const uint16_t*)ptr)[idx]);
        case MLX_DTYPE_F32:
            return ((const float*)ptr)[idx];
        case MLX_DTYPE_U8:
            return (float)(((const uint8_t*)ptr)[idx]);
        case MLX_DTYPE_I8:
            return (float)(((const int8_t*)ptr)[idx]);
        case MLX_DTYPE_I32:
            return (float)(((const int32_t*)ptr)[idx]);
        default:
            return 0.0f;
    }
}

// Zero-division fast 4-bit packed affine dequantizer
// Dequantizes a single group of G elements from uint32s or uint8s with pre-decoded scale and bias
void mlxDequantGroup4BitU32(const uint32_t* u32Src, float* dst, int numElements, float scale, float bias);
void mlxDequantGroup4BitU8(const uint8_t* u8Src, float* dst, int numElements, float scale, float bias);
void mlxDequantGroup2BitU32(const uint32_t* u32Src, float* dst, int numElements, float scale, float bias);
void mlxDequantGroup8Bit(const uint8_t* u8Src, float* dst, int numElements, float scale, float bias);

// Dequantize an entire 2D affine quantized row
void mlxDequantRowAffine(const uint8_t* wRow, float* dstRow, uint32_t inFeatures,
                         const uint8_t* sRow, const uint8_t* bRow,
                         MlxDType wDType, MlxDType sDType, MlxDType bDType,
                         int quantBits, int groupSize);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_MLX_DEQUANT_H

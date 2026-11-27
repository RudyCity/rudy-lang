#include "rudy/ai/ai_mlx_dequant.h"

#include <limits.h>

void mlxDequantGroup4BitU32(const uint32_t* u32Src, float* dst, int numElements, float scale, float bias) {
    if (!u32Src || !dst || numElements <= 0) return;
    int u32Count = numElements / 8;
    int rem = numElements % 8;

    int i = 0;
    // Unroll 2x (16 elements = 2 uint32s per iteration) to maximize superscalar throughput
    for (; i + 1 < u32Count; i += 2) {
        uint32_t u0 = u32Src[i];
        uint32_t u1 = u32Src[i + 1];
        float* d0 = dst + (i * 8);
        float* d1 = dst + ((i + 1) * 8);

        d0[0] = (float)((u0      ) & 0x0F) * scale + bias;
        d0[1] = (float)((u0 >>  4) & 0x0F) * scale + bias;
        d0[2] = (float)((u0 >>  8) & 0x0F) * scale + bias;
        d0[3] = (float)((u0 >> 12) & 0x0F) * scale + bias;
        d0[4] = (float)((u0 >> 16) & 0x0F) * scale + bias;
        d0[5] = (float)((u0 >> 20) & 0x0F) * scale + bias;
        d0[6] = (float)((u0 >> 24) & 0x0F) * scale + bias;
        d0[7] = (float)((u0 >> 28) & 0x0F) * scale + bias;

        d1[0] = (float)((u1      ) & 0x0F) * scale + bias;
        d1[1] = (float)((u1 >>  4) & 0x0F) * scale + bias;
        d1[2] = (float)((u1 >>  8) & 0x0F) * scale + bias;
        d1[3] = (float)((u1 >> 12) & 0x0F) * scale + bias;
        d1[4] = (float)((u1 >> 16) & 0x0F) * scale + bias;
        d1[5] = (float)((u1 >> 20) & 0x0F) * scale + bias;
        d1[6] = (float)((u1 >> 24) & 0x0F) * scale + bias;
        d1[7] = (float)((u1 >> 28) & 0x0F) * scale + bias;
    }

    for (; i < u32Count; i++) {
        uint32_t u = u32Src[i];
        float* d = dst + (i * 8);
        d[0] = (float)((u      ) & 0x0F) * scale + bias;
        d[1] = (float)((u >>  4) & 0x0F) * scale + bias;
        d[2] = (float)((u >>  8) & 0x0F) * scale + bias;
        d[3] = (float)((u >> 12) & 0x0F) * scale + bias;
        d[4] = (float)((u >> 16) & 0x0F) * scale + bias;
        d[5] = (float)((u >> 20) & 0x0F) * scale + bias;
        d[6] = (float)((u >> 24) & 0x0F) * scale + bias;
        d[7] = (float)((u >> 28) & 0x0F) * scale + bias;
    }

    if (rem > 0) {
        uint32_t u = u32Src[u32Count];
        float* d = dst + (u32Count * 8);
        for (int j = 0; j < rem; j++) {
            d[j] = (float)((u >> (j * 4)) & 0x0F) * scale + bias;
        }
    }
}

void mlxDequantGroup4BitU8(const uint8_t* u8Src, float* dst, int numElements, float scale, float bias) {
    if (!u8Src || !dst || numElements <= 0) return;
    int byteCount = numElements / 2;
    int rem = numElements % 2;

    int i = 0;
    // Unroll 4x (8 elements = 4 bytes per iteration)
    for (; i + 3 < byteCount; i += 4) {
        uint8_t u0 = u8Src[i];
        uint8_t u1 = u8Src[i + 1];
        uint8_t u2 = u8Src[i + 2];
        uint8_t u3 = u8Src[i + 3];

        dst[i * 2 + 0] = (float)(u0 & 0x0F) * scale + bias;
        dst[i * 2 + 1] = (float)((u0 >> 4) & 0x0F) * scale + bias;
        dst[i * 2 + 2] = (float)(u1 & 0x0F) * scale + bias;
        dst[i * 2 + 3] = (float)((u1 >> 4) & 0x0F) * scale + bias;
        dst[i * 2 + 4] = (float)(u2 & 0x0F) * scale + bias;
        dst[i * 2 + 5] = (float)((u2 >> 4) & 0x0F) * scale + bias;
        dst[i * 2 + 6] = (float)(u3 & 0x0F) * scale + bias;
        dst[i * 2 + 7] = (float)((u3 >> 4) & 0x0F) * scale + bias;
    }

    for (; i < byteCount; i++) {
        uint8_t u = u8Src[i];
        dst[i * 2 + 0] = (float)(u & 0x0F) * scale + bias;
        dst[i * 2 + 1] = (float)((u >> 4) & 0x0F) * scale + bias;
    }

    if (rem > 0) {
        dst[byteCount * 2] = (float)(u8Src[byteCount] & 0x0F) * scale + bias;
    }
}

void mlxDequantGroup2BitU32(const uint32_t* u32Src, float* dst, int numElements, float scale, float bias) {
    if (!u32Src || !dst || numElements <= 0) return;
    int u32Count = numElements / 16;
    int rem = numElements % 16;

    for (int i = 0; i < u32Count; i++) {
        uint32_t u = u32Src[i];
        float* d = dst + (i * 16);
        for (int j = 0; j < 16; j++) {
            d[j] = (float)((u >> (j * 2)) & 0x03) * scale + bias;
        }
    }

    if (rem > 0) {
        uint32_t u = u32Src[u32Count];
        float* d = dst + (u32Count * 16);
        for (int j = 0; j < rem; j++) {
            d[j] = (float)((u >> (j * 2)) & 0x03) * scale + bias;
        }
    }
}

void mlxDequantGroup8Bit(const uint8_t* u8Src, float* dst, int numElements, float scale, float bias) {
    if (!u8Src || !dst || numElements <= 0) return;
    for (int i = 0; i < numElements; i++) {
        dst[i] = (float)u8Src[i] * scale + bias;
    }
}

void mlxDequantRowAffine(const uint8_t* wRow, float* dstRow, uint32_t inFeatures,
                         const uint8_t* sRow, const uint8_t* bRow,
                         MlxDType wDType, MlxDType sDType, MlxDType bDType,
                         int quantBits, int groupSize) {
    if (!wRow || !dstRow || inFeatures == 0 || groupSize <= 0) return;
    /* Every write below is dstRow[(size_t)wColOffset ...], and the loop cursor is
     * an int: refuse columns that cannot be addressed that way. */
    if (inFeatures > (uint32_t)INT_MAX) return;

    /* ceil(inFeatures / groupSize), in 64-bit so inFeatures + groupSize - 1 cannot
     * wrap. The caller is responsible for having at least this many scales/biases
     * in sRow/bRow (the converter checks ceil(cols / gSize) <= scalesCols). */
    uint64_t numGroups64 = ((uint64_t)inFeatures + (uint64_t)groupSize - 1) / (uint64_t)groupSize;
    if (numGroups64 == 0 || numGroups64 > (uint64_t)INT_MAX) return;
    int numGroups = (int)numGroups64;
    uint32_t wColOffset = 0;

    const uint16_t* sF16 = (sDType == MLX_DTYPE_F16) ? (const uint16_t*)sRow : NULL;
    const float* sF32 = (sDType == MLX_DTYPE_F32) ? (const float*)sRow : NULL;
    const uint16_t* sBF16 = (sDType == MLX_DTYPE_BF16) ? (const uint16_t*)sRow : NULL;

    const uint16_t* bF16 = (bDType == MLX_DTYPE_F16) ? (const uint16_t*)bRow : NULL;
    const float* bF32 = (bDType == MLX_DTYPE_F32) ? (const float*)bRow : NULL;
    const uint16_t* bBF16 = (bDType == MLX_DTYPE_BF16) ? (const uint16_t*)bRow : NULL;

    for (int g = 0; g < numGroups; g++) {
        /* Clamp the group to the remaining columns using 64-bit math: adding a
         * huge groupSize to a uint32 cursor can wrap and defeat the clamp. */
        int gElems = (int)(((uint64_t)wColOffset + (uint64_t)groupSize <= (uint64_t)inFeatures)
                               ? (uint64_t)groupSize
                               : (uint64_t)(inFeatures - wColOffset));

        float scale = 1.0f;
        if (sF16) scale = rmdlFp16ToFloat(sF16[g]);
        else if (sF32) scale = sF32[g];
        else if (sBF16) scale = rmdlBf16ToFloat(sBF16[g]);
        else if (sRow) scale = mlxDecodeFloatFast(sRow, sDType, (size_t)g);

        float bias = 0.0f;
        if (bF16) bias = rmdlFp16ToFloat(bF16[g]);
        else if (bF32) bias = bF32[g];
        else if (bBF16) bias = rmdlBf16ToFloat(bBF16[g]);
        else if (bRow) bias = mlxDecodeFloatFast(bRow, bDType, (size_t)g);

        float* dGroup = dstRow + wColOffset;

        if (quantBits == 4) {
            if (wDType == MLX_DTYPE_U32) {
                const uint32_t* u32Data = (const uint32_t*)wRow + (wColOffset / 8);
                mlxDequantGroup4BitU32(u32Data, dGroup, gElems, scale, bias);
            } else {
                const uint8_t* u8Data = wRow + (wColOffset / 2);
                mlxDequantGroup4BitU8(u8Data, dGroup, gElems, scale, bias);
            }
        } else if (quantBits == 2) {
            const uint32_t* u32Data = (const uint32_t*)wRow + (wColOffset / 16);
            mlxDequantGroup2BitU32(u32Data, dGroup, gElems, scale, bias);
        } else if (quantBits == 8) {
            const uint8_t* u8Data = wRow + wColOffset;
            mlxDequantGroup8Bit(u8Data, dGroup, gElems, scale, bias);
        } else {
            const uint32_t* u32Data = (const uint32_t*)wRow + (wColOffset / 8);
            mlxDequantGroup4BitU32(u32Data, dGroup, gElems, scale, bias);
        }

        wColOffset += (uint32_t)gElems;
    }
}

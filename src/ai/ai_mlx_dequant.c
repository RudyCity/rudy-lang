#include "rudy/ai/ai_mlx_dequant.h"

void mlxDequantGroup4BitU32(const uint32_t* u32Src, float* dst, int numElements, float scale, float bias) {
    int u32Count = numElements / 8;
    int rem = numElements % 8;

    for (int i = 0; i < u32Count; i++) {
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
    int byteCount = numElements / 2;
    int rem = numElements % 2;

    for (int i = 0; i < byteCount; i++) {
        uint8_t u = u8Src[i];
        dst[i * 2 + 0] = (float)(u & 0x0F) * scale + bias;
        dst[i * 2 + 1] = (float)((u >> 4) & 0x0F) * scale + bias;
    }

    if (rem > 0) {
        dst[byteCount * 2] = (float)(u8Src[byteCount] & 0x0F) * scale + bias;
    }
}

void mlxDequantGroup2BitU32(const uint32_t* u32Src, float* dst, int numElements, float scale, float bias) {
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
    for (int i = 0; i < numElements; i++) {
        dst[i] = (float)u8Src[i] * scale + bias;
    }
}

void mlxDequantRowAffine(const uint8_t* wRow, float* dstRow, uint32_t inFeatures,
                         const uint8_t* sRow, const uint8_t* bRow,
                         MlxDType wDType, MlxDType sDType, MlxDType bDType,
                         int quantBits, int groupSize) {
    if (!wRow || !dstRow || inFeatures == 0 || groupSize <= 0) return;

    int numGroups = (int)((inFeatures + (uint32_t)groupSize - 1) / (uint32_t)groupSize);
    uint32_t wColOffset = 0;

    for (int g = 0; g < numGroups; g++) {
        int gElems = groupSize;
        if (wColOffset + (uint32_t)gElems > inFeatures) {
            gElems = (int)(inFeatures - wColOffset);
        }

        float scale = sRow ? mlxDecodeFloatFast(sRow, sDType, (size_t)g) : 1.0f;
        float bias = bRow ? mlxDecodeFloatFast(bRow, bDType, (size_t)g) : 0.0f;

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
            // Default 4-bit U32 fallback
            const uint32_t* u32Data = (const uint32_t*)wRow + (wColOffset / 8);
            mlxDequantGroup4BitU32(u32Data, dGroup, gElems, scale, bias);
        }

        wColOffset += (uint32_t)gElems;
    }
}

/*
 * gguf_dequant.c — GGUF Block Dequantization Engine
 *
 * Implements proper dequantization from GGUF quantized block formats
 * to full FP32 precision for high-quality GGUF-to-RMDL conversion.
 *
 * Supported: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
 *            Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K
 */

#include "rudy/gguf_dequant.h"
#include <string.h>
#include <math.h>

/* ========================================================================
 * FP16 → FP32 helper (duplicated here to keep module self-contained)
 * ======================================================================== */

static inline float ggufFp16ToF32(uint16_t h) {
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

static inline float ggufBf16ToF32(uint16_t b) {
    uint32_t x = ((uint32_t)b) << 16;
    float f; memcpy(&f, &x, 4); return f;
}

/* ========================================================================
 * Block Size & Byte Size Lookups
 * ======================================================================== */

int ggufTypeBlockSize(uint32_t ggufType) {
    switch (ggufType) {
        case GGUF_QT_F32:    return 1;
        case GGUF_QT_F16:    return 1;
        case GGUF_QT_BF16:   return 1;
        case GGUF_QT_Q4_0:   return 32;
        case GGUF_QT_Q4_1:   return 32;
        case GGUF_QT_Q5_0:   return 32;
        case GGUF_QT_Q5_1:   return 32;
        case GGUF_QT_Q8_0:   return 32;
        case GGUF_QT_Q8_1:   return 32;
        case GGUF_QT_Q2_K:   return 256;
        case GGUF_QT_Q3_K:   return 256;
        case GGUF_QT_Q4_K:   return 256;
        case GGUF_QT_Q5_K:   return 256;
        case GGUF_QT_Q6_K:   return 256;
        case GGUF_QT_Q8_K:   return 256;
        case GGUF_QT_I8:     return 1;
        case GGUF_QT_I16:    return 1;
        case GGUF_QT_I32:    return 1;
        default:             return 1;
    }
}

/* Returns byte size per block for a given GGUF quant type */
static size_t ggufBlockBytes(uint32_t ggufType) {
    switch (ggufType) {
        case GGUF_QT_F32:    return 4;
        case GGUF_QT_F16:    return 2;
        case GGUF_QT_BF16:   return 2;
        case GGUF_QT_Q4_0:   return sizeof(GgufBlockQ4_0);   /* 18 */
        case GGUF_QT_Q4_1:   return sizeof(GgufBlockQ4_1);   /* 20 */
        case GGUF_QT_Q5_0:   return sizeof(GgufBlockQ5_0);   /* 22 */
        case GGUF_QT_Q5_1:   return sizeof(GgufBlockQ5_1);   /* 24 */
        case GGUF_QT_Q8_0:   return sizeof(GgufBlockQ8_0);   /* 34 */
        case GGUF_QT_Q8_1:   return sizeof(GgufBlockQ8_1);   /* 36 */
        case GGUF_QT_Q2_K:   return sizeof(GgufBlockQ2_K);   /* 84 */
        case GGUF_QT_Q3_K:   return sizeof(GgufBlockQ3_K);   /* 110 */
        case GGUF_QT_Q4_K:   return sizeof(GgufBlockQ4_K);   /* 144 */
        case GGUF_QT_Q5_K:   return sizeof(GgufBlockQ5_K);   /* 176 */
        case GGUF_QT_Q6_K:   return sizeof(GgufBlockQ6_K);   /* 210 */
        case GGUF_QT_Q8_K:   return sizeof(GgufBlockQ8_K);   /* 292 */
        case GGUF_QT_I8:     return 1;
        case GGUF_QT_I16:    return 2;
        case GGUF_QT_I32:    return 4;
        default:             return 1;
    }
}

size_t ggufTypeBytes(uint32_t ggufType, uint64_t numElements) {
    int bs = ggufTypeBlockSize(ggufType);
    if (bs <= 1) {
        return (size_t)(numElements * ggufBlockBytes(ggufType));
    }
    uint64_t numBlocks = (numElements + (uint64_t)bs - 1) / (uint64_t)bs;
    return (size_t)(numBlocks * ggufBlockBytes(ggufType));
}

bool ggufTypeIsBlockQuantized(uint32_t ggufType) {
    return ggufType >= GGUF_QT_Q4_0 && ggufType <= GGUF_QT_Q8_K
        && ggufType != GGUF_QT_I8 && ggufType != GGUF_QT_I16
        && ggufType != GGUF_QT_I32;
}

/* ========================================================================
 * Per-Type Dequantization Implementations
 * ======================================================================== */

/* --- Q4_0: 4-bit symmetric, block_size=32 --- */
static void dequantQ4_0(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ4_0* blocks = (const GgufBlockQ4_0*)src;
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        for (int i = 0; i < 16; i++) {
            uint8_t byte = blocks[b].qs[i];
            int v0 = (int)(byte & 0x0F) - 8;
            int v1 = (int)(byte >> 4) - 8;
            dst[b * 32 + i]      = (float)v0 * d;
            dst[b * 32 + i + 16] = (float)v1 * d;
        }
    }
}

/* --- Q4_1: 4-bit asymmetric, block_size=32 --- */
static void dequantQ4_1(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ4_1* blocks = (const GgufBlockQ4_1*)src;
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        float m = ggufFp16ToF32(blocks[b].m);
        for (int i = 0; i < 16; i++) {
            uint8_t byte = blocks[b].qs[i];
            int v0 = (int)(byte & 0x0F);
            int v1 = (int)(byte >> 4);
            dst[b * 32 + i]      = (float)v0 * d + m;
            dst[b * 32 + i + 16] = (float)v1 * d + m;
        }
    }
}

/* --- Q5_0: 5-bit symmetric, block_size=32 --- */
static void dequantQ5_0(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ5_0* blocks = (const GgufBlockQ5_0*)src;
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        uint32_t qh;
        memcpy(&qh, blocks[b].qh, 4);
        for (int i = 0; i < 16; i++) {
            uint8_t byte = blocks[b].qs[i];
            int v0 = (int)(byte & 0x0F) | (((qh >> i) & 1) << 4);
            int v1 = (int)(byte >> 4)    | (((qh >> (i + 16)) & 1) << 4);
            dst[b * 32 + i]      = (float)(v0 - 16) * d;
            dst[b * 32 + i + 16] = (float)(v1 - 16) * d;
        }
    }
}

/* --- Q5_1: 5-bit asymmetric, block_size=32 --- */
static void dequantQ5_1(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ5_1* blocks = (const GgufBlockQ5_1*)src;
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        float m = ggufFp16ToF32(blocks[b].m);
        uint32_t qh;
        memcpy(&qh, blocks[b].qh, 4);
        for (int i = 0; i < 16; i++) {
            uint8_t byte = blocks[b].qs[i];
            int v0 = (int)(byte & 0x0F) | (((qh >> i) & 1) << 4);
            int v1 = (int)(byte >> 4)    | (((qh >> (i + 16)) & 1) << 4);
            dst[b * 32 + i]      = (float)v0 * d + m;
            dst[b * 32 + i + 16] = (float)v1 * d + m;
        }
    }
}

/* --- Q8_0: 8-bit symmetric, block_size=32 --- */
static void dequantQ8_0(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ8_0* blocks = (const GgufBlockQ8_0*)src;
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        for (int i = 0; i < 32; i++) {
            dst[b * 32 + i] = (float)blocks[b].qs[i] * d;
        }
    }
}

/* --- Q8_1: 8-bit asymmetric, block_size=32 --- */
static void dequantQ8_1(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ8_1* blocks = (const GgufBlockQ8_1*)src;
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        float d = blocks[b].d;
        for (int i = 0; i < 32; i++) {
            dst[b * 32 + i] = (float)blocks[b].qs[i] * d;
        }
    }
}

/* --- Q2_K: 2-bit k-quant, block_size=256 --- */
static void dequantQ2_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ2_K* blocks = (const GgufBlockQ2_K*)src;
    uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        float dmin = ggufFp16ToF32(blocks[b].dmin);
        const uint8_t* qs = blocks[b].qs;
        const uint8_t* sc = blocks[b].scales;
        int idx = 0;
        for (int j = 0; j < 16; j++) {
            int scaleVal = (sc[j] & 0xF);
            int minVal   = (sc[j] >> 4);
            float dl = d * (float)scaleVal;
            float ml = dmin * (float)minVal;
            for (int l = 0; l < 16; l++) {
                int qIdx = idx / 4;
                int shift = (idx % 4) * 2;
                int q = (qs[qIdx] >> shift) & 3;
                dst[b * 256 + idx] = dl * (float)q - ml;
                idx++;
            }
        }
    }
}

/* --- Q3_K: 3-bit k-quant, block_size=256 --- */
static void dequantQ3_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ3_K* blocks = (const GgufBlockQ3_K*)src;
    uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        const uint8_t* qs = blocks[b].qs;
        const uint8_t* hmask = blocks[b].hmask;
        const uint8_t* sc = blocks[b].scales;

        /* Unpack 16 6-bit scales from 12 bytes */
        int32_t scales[16];
        for (int i = 0; i < 8; i++) {
            scales[i]     = (int32_t)(sc[i] & 0xF);
            scales[i + 8] = (int32_t)(sc[i] >> 4);
        }
        /* Remaining high bits from sc[8..11] */
        for (int i = 0; i < 4; i++) {
            scales[i * 2]     |= (int32_t)((sc[8 + i] & 0x03) << 4);
            scales[i * 2 + 1] |= (int32_t)(((sc[8 + i] >> 2) & 0x03) << 4);
            scales[i * 2 + 8] |= (int32_t)(((sc[8 + i] >> 4) & 0x03) << 4);
            scales[i * 2 + 9] |= (int32_t)(((sc[8 + i] >> 6) & 0x03) << 4);
        }
        for (int i = 0; i < 16; i++) {
            scales[i] -= 32; /* Center around 0 */
        }

        int idx = 0;
        for (int j = 0; j < 16; j++) {
            float dl = d * (float)scales[j];
            for (int l = 0; l < 16; l++) {
                int qIdx = idx / 4;
                int shift = (idx % 4) * 2;
                int q = (qs[qIdx] >> shift) & 3;
                int hBit = (hmask[idx / 8] >> (idx % 8)) & 1;
                q |= (hBit << 2);
                dst[b * 256 + idx] = dl * ((float)q - 4.0f);
                idx++;
            }
        }
    }
}

/* --- Q4_K: 4-bit k-quant, block_size=256 --- */
static void dequantQ4_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ4_K* blocks = (const GgufBlockQ4_K*)src;
    uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        float dmin = ggufFp16ToF32(blocks[b].dmin);
        const uint8_t* qs = blocks[b].qs;
        const uint8_t* sc = blocks[b].scales;

        /* Unpack 8 scales and 8 mins from 12 packed bytes */
        uint8_t scalesArr[8], minsArr[8];
        for (int i = 0; i < 4; i++) {
            scalesArr[i]     = sc[i] & 0x3F;
            scalesArr[i + 4] = (sc[i + 4] & 0x3F);
            minsArr[i]       = sc[i] >> 6 | ((sc[i + 4] >> 6) << 2)
                             | ((sc[8 + i] >> 4) << 4);
        }
        /* Fix: unpack properly following llama.cpp convention */
        /* Low 6 bits of sc[0..3] are scales[0..3] */
        /* Low 6 bits of sc[4..7] are scales[4..7] */
        /* High bits from sc[8..11] */
        for (int i = 0; i < 4; i++) {
            scalesArr[i]     = (sc[i] & 0x3F);
            minsArr[i]       = (sc[i] >> 6);
        }
        for (int i = 0; i < 4; i++) {
            scalesArr[i + 4] = (sc[4 + i] & 0x3F);
            minsArr[i + 4]   = (sc[4 + i] >> 6);
        }
        /* High bits from bytes 8-11 */
        for (int i = 0; i < 4; i++) {
            uint8_t sh = sc[8 + i];
            scalesArr[2 * i]     = (scalesArr[2 * i] & 0x3F)     | ((sh & 0x03) << 6);
            scalesArr[2 * i + 1] = (scalesArr[2 * i + 1] & 0x3F) | (((sh >> 2) & 0x03) << 6);
            minsArr[2 * i]       = (minsArr[2 * i] & 0x0F)       | (((sh >> 4) & 0x03) << 4);
            minsArr[2 * i + 1]   = (minsArr[2 * i + 1] & 0x0F)   | (((sh >> 6) & 0x03) << 4);
        }

        /* Dequantize 8 sub-blocks of 32 elements each */
        for (int j = 0; j < 8; j++) {
            float dl = d * (float)scalesArr[j];
            float ml = dmin * (float)minsArr[j];
            const uint8_t* qp = qs + j * 16;
            float* dp = dst + b * 256 + j * 32;
            for (int l = 0; l < 16; l++) {
                dp[l]      = dl * (float)(qp[l] & 0xF) - ml;
                dp[l + 16] = dl * (float)(qp[l] >> 4)  - ml;
            }
        }
    }
}

/* --- Q5_K: 5-bit k-quant, block_size=256 --- */
static void dequantQ5_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ5_K* blocks = (const GgufBlockQ5_K*)src;
    uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        float dmin = ggufFp16ToF32(blocks[b].dmin);
        const uint8_t* qs = blocks[b].qs;
        const uint8_t* qh = blocks[b].qh;
        const uint8_t* sc = blocks[b].scales;

        /* Unpack scales and mins (same packing as Q4_K) */
        uint8_t scalesArr[8], minsArr[8];
        for (int i = 0; i < 4; i++) {
            scalesArr[i]     = (sc[i] & 0x3F);
            minsArr[i]       = (sc[i] >> 6);
        }
        for (int i = 0; i < 4; i++) {
            scalesArr[i + 4] = (sc[4 + i] & 0x3F);
            minsArr[i + 4]   = (sc[4 + i] >> 6);
        }
        for (int i = 0; i < 4; i++) {
            uint8_t sh = sc[8 + i];
            scalesArr[2 * i]     = (scalesArr[2 * i] & 0x3F)     | ((sh & 0x03) << 6);
            scalesArr[2 * i + 1] = (scalesArr[2 * i + 1] & 0x3F) | (((sh >> 2) & 0x03) << 6);
            minsArr[2 * i]       = (minsArr[2 * i] & 0x0F)       | (((sh >> 4) & 0x03) << 4);
            minsArr[2 * i + 1]   = (minsArr[2 * i + 1] & 0x0F)   | (((sh >> 6) & 0x03) << 4);
        }

        /* Dequantize 8 sub-blocks of 32 elements each */
        for (int j = 0; j < 8; j++) {
            float dl = d * (float)scalesArr[j];
            float ml = dmin * (float)minsArr[j];
            const uint8_t* qp = qs + j * 16;
            const uint8_t* hp = qh + j * 4;
            float* dp = dst + b * 256 + j * 32;
            for (int l = 0; l < 16; l++) {
                uint8_t hBit0 = (hp[l / 2] >> ((l % 2) * 4)) & 1;
                uint8_t hBit1 = (hp[l / 2] >> ((l % 2) * 4 + 1)) & 1;
                int q0 = (int)(qp[l] & 0xF) | ((int)hBit0 << 4);
                int q1 = (int)(qp[l] >> 4)  | ((int)hBit1 << 4);
                dp[l]      = dl * (float)q0 - ml;
                dp[l + 16] = dl * (float)q1 - ml;
            }
        }
    }
}

/* --- Q6_K: 6-bit k-quant, block_size=256 --- */
static void dequantQ6_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ6_K* blocks = (const GgufBlockQ6_K*)src;
    uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; b++) {
        float d = ggufFp16ToF32(blocks[b].d);
        const uint8_t* ql = blocks[b].ql;
        const uint8_t* qh = blocks[b].qh;
        const int8_t* sc  = blocks[b].scales;

        for (int j = 0; j < 16; j++) {
            float dl = d * (float)sc[j];
            for (int l = 0; l < 16; l++) {
                int idx = j * 16 + l;
                int qlIdx = idx / 2;
                int qlShift = (idx % 2) * 4;
                int qhIdx = idx / 4;
                int qhShift = (idx % 4) * 2;
                int q = ((ql[qlIdx] >> qlShift) & 0xF)
                      | (((qh[qhIdx] >> qhShift) & 3) << 4);
                dst[b * 256 + idx] = dl * ((float)q - 32.0f);
            }
        }
    }
}

/* --- Q8_K: 8-bit k-quant, block_size=256 --- */
static void dequantQ8_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ8_K* blocks = (const GgufBlockQ8_K*)src;
    uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; b++) {
        float d = blocks[b].d;
        for (int i = 0; i < 256; i++) {
            dst[b * 256 + i] = d * (float)blocks[b].qs[i];
        }
    }
}

/* --- F16 → F32 --- */
static void dequantF16(const void* src, float* dst, uint64_t n) {
    const uint16_t* hp = (const uint16_t*)src;
    for (uint64_t i = 0; i < n; i++) {
        dst[i] = ggufFp16ToF32(hp[i]);
    }
}

/* --- BF16 → F32 --- */
static void dequantBF16(const void* src, float* dst, uint64_t n) {
    const uint16_t* bp = (const uint16_t*)src;
    for (uint64_t i = 0; i < n; i++) {
        dst[i] = ggufBf16ToF32(bp[i]);
    }
}

/* --- F32 passthrough --- */
static void dequantF32(const void* src, float* dst, uint64_t n) {
    memcpy(dst, src, (size_t)(n * sizeof(float)));
}

/* --- I8 → F32 (simple signed int8 / 127) --- */
static void dequantI8(const void* src, float* dst, uint64_t n) {
    const int8_t* ip = (const int8_t*)src;
    for (uint64_t i = 0; i < n; i++) {
        dst[i] = (float)ip[i] / 127.0f;
    }
}

/* ========================================================================
 * Master Dispatcher
 * ======================================================================== */

bool ggufDequantToFp32(const void* src, float* dst, uint64_t numElements, uint32_t ggufType) {
    if (!src || !dst || numElements == 0) return false;

    switch (ggufType) {
        case GGUF_QT_F32:    dequantF32(src, dst, numElements);  return true;
        case GGUF_QT_F16:    dequantF16(src, dst, numElements);  return true;
        case GGUF_QT_BF16:   dequantBF16(src, dst, numElements); return true;
        case GGUF_QT_Q4_0:   dequantQ4_0(src, dst, numElements); return true;
        case GGUF_QT_Q4_1:   dequantQ4_1(src, dst, numElements); return true;
        case GGUF_QT_Q5_0:   dequantQ5_0(src, dst, numElements); return true;
        case GGUF_QT_Q5_1:   dequantQ5_1(src, dst, numElements); return true;
        case GGUF_QT_Q8_0:   dequantQ8_0(src, dst, numElements); return true;
        case GGUF_QT_Q8_1:   dequantQ8_1(src, dst, numElements); return true;
        case GGUF_QT_Q2_K:   dequantQ2_K(src, dst, numElements); return true;
        case GGUF_QT_Q3_K:   dequantQ3_K(src, dst, numElements); return true;
        case GGUF_QT_Q4_K:   dequantQ4_K(src, dst, numElements); return true;
        case GGUF_QT_Q5_K:   dequantQ5_K(src, dst, numElements); return true;
        case GGUF_QT_Q6_K:   dequantQ6_K(src, dst, numElements); return true;
        case GGUF_QT_Q8_K:   dequantQ8_K(src, dst, numElements); return true;
        case GGUF_QT_I8:     dequantI8(src, dst, numElements);   return true;
        default:
            /* Fallback: treat as raw int8 */
            dequantI8(src, dst, numElements);
            return true;
    }
}

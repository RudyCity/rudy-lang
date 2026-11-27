/*
 * gguf_dequant.c — GGUF Block Dequantization Engine
 *
 * Implements proper dequantization from GGUF quantized block formats
 * to full FP32 precision for high-quality GGUF-to-RMDL conversion.
 *
 * Supported: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
 *            Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K
 */

#include "rudy/ai/gguf_dequant.h"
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

/* Overflow-checked variant of ggufTypeBytes(). The plain version truncates a
 * 64-bit byte count into size_t, so a forged element count (e.g. dims[0]=2^62
 * with an F32 tensor) wraps to a tiny size, sizes a buffer far below the real
 * payload, and lets the dequantizer walk past it. Callers that size or read a
 * buffer from container metadata must use this form and fail closed. */
bool ggufTypeBytesChecked(uint32_t ggufType, uint64_t numElements, size_t* outBytes) {
    if (!outBytes) return false;
    int bs = ggufTypeBlockSize(ggufType);
    uint64_t perBlock = (uint64_t)ggufBlockBytes(ggufType);
    uint64_t blocks = numElements;
    if (bs > 1) {
        if (numElements > UINT64_MAX - (uint64_t)bs + 1u) return false;
        blocks = (numElements + (uint64_t)bs - 1) / (uint64_t)bs;
    }
    if (perBlock != 0 && blocks > UINT64_MAX / perBlock) return false;
    if (blocks * perBlock > (uint64_t)SIZE_MAX) return false;
    *outBytes = (size_t)(blocks * perBlock);
    return true;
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
        const float d   = ggufFp16ToF32(blocks[b].d);
        const float min = ggufFp16ToF32(blocks[b].dmin);
        const uint8_t* q = blocks[b].qs;
        int is = 0;
        for (int step = 0; step < 256; step += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0 = blocks[b].scales[is++];
                float dl0 = d * (float)(sc0 & 0xF);
                float ml0 = min * (float)(sc0 >> 4);
                for (int l = 0; l < 16; ++l) *dst++ = dl0 * (float)((int8_t)((q[l] >> shift) & 3)) - ml0;

                uint8_t sc1 = blocks[b].scales[is++];
                float dl1 = d * (float)(sc1 & 0xF);
                float ml1 = min * (float)(sc1 >> 4);
                for (int l = 0; l < 16; ++l) *dst++ = dl1 * (float)((int8_t)((q[l + 16] >> shift) & 3)) - ml1;

                shift += 2;
            }
            q += 32;
        }
    }
}

/* --- Q3_K: 3-bit k-quant, block_size=256 --- */
static void dequantQ3_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ3_K* blocks = (const GgufBlockQ3_K*)src;
    uint64_t nb = n / 256;
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    uint32_t aux[4];
    const int8_t* scales = (const int8_t*)aux;

    for (uint64_t b = 0; b < nb; b++) {
        const float d_all = ggufFp16ToF32(blocks[b].d);
        const uint8_t* q  = blocks[b].qs;
        const uint8_t* hm = blocks[b].hmask;
        uint8_t m = 1;

        memcpy(aux, blocks[b].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        int is = 0;
        for (int step = 0; step < 256; step += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl0 = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *dst++ = dl0 * (float)((int8_t)((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
                }

                float dl1 = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *dst++ = dl1 * (float)((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }

                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

/* --- Q4_K: 4-bit k-quant, block_size=256 --- */
static void dequantQ4_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ4_K* blocks = (const GgufBlockQ4_K*)src;
    uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; b++) {
        const uint8_t* q = blocks[b].qs;
        const float d   = ggufFp16ToF32(blocks[b].d);
        const float min = ggufFp16ToF32(blocks[b].dmin);

        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, blocks[b].scales, &sc, &m);
            const float d1 = d * (float)sc; const float m1 = min * (float)m;
            get_scale_min_k4(is + 1, blocks[b].scales, &sc, &m);
            const float d2 = d * (float)sc; const float m2 = min * (float)m;
            for (int l = 0; l < 32; ++l) *dst++ = d1 * (float)(q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *dst++ = d2 * (float)(q[l] >> 4)  - m2;
            q += 32; is += 2;
        }
    }
}

/* --- Q5_K: 5-bit k-quant, block_size=256 --- */
static void dequantQ5_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ5_K* blocks = (const GgufBlockQ5_K*)src;
    uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; b++) {
        const uint8_t* ql = blocks[b].qs;
        const uint8_t* qh = blocks[b].qh;
        const float d   = ggufFp16ToF32(blocks[b].d);
        const float min = ggufFp16ToF32(blocks[b].dmin);

        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, blocks[b].scales, &sc, &m);
            const float d1 = d * (float)sc; const float m1 = min * (float)m;
            get_scale_min_k4(is + 1, blocks[b].scales, &sc, &m);
            const float d2 = d * (float)sc; const float m2 = min * (float)m;
            for (int l = 0; l < 32; ++l) *dst++ = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *dst++ = d2 * (float)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
}

/* --- Q6_K: 6-bit k-quant, block_size=256 --- */
static void dequantQ6_K(const void* src, float* dst, uint64_t n) {
    const GgufBlockQ6_K* blocks = (const GgufBlockQ6_K*)src;
    uint64_t nb = n / 256;
    for (uint64_t b = 0; b < nb; b++) {
        const float d = ggufFp16ToF32(blocks[b].d);
        const uint8_t* ql = blocks[b].ql;
        const uint8_t* qh = blocks[b].qh;
        const int8_t* sc  = blocks[b].scales;

        for (int step = 0; step < 256; step += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                dst[l +  0] = d * (float)sc[is + 0] * (float)q1;
                dst[l + 32] = d * (float)sc[is + 2] * (float)q2;
                dst[l + 64] = d * (float)sc[is + 4] * (float)q3;
                dst[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            dst += 128;
            ql  += 64;
            qh  += 32;
            sc  += 8;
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
            *dst++ = d * (float)blocks[b].qs[i];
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

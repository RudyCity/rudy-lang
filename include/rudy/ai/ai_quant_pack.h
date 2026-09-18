#ifndef RUDY_AI_QUANT_PACK_H
#define RUDY_AI_QUANT_PACK_H

#include "rudy/ai/ai_model_format.h"
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. BitStream BitWriter & BitReader for Arbitrary Bit Widths (1 to 8 bits)
// ============================================================================

typedef struct {
    uint8_t* buffer;
    size_t bitPos;
} RudyBitWriter;

static inline void rmdlBitWriterInit(RudyBitWriter* bw, uint8_t* buf) {
    bw->buffer = buf;
    bw->bitPos = 0;
}

static inline void rmdlBitWriterWrite(RudyBitWriter* bw, uint32_t val, int bits) {
    val &= ((1u << bits) - 1);
    size_t byteIdx = bw->bitPos >> 3;
    int bitOffset = (int)(bw->bitPos & 7);
    bw->buffer[byteIdx] |= (uint8_t)(val << bitOffset);
    if (bitOffset + bits > 8) {
        bw->buffer[byteIdx + 1] |= (uint8_t)(val >> (8 - bitOffset));
    }
    bw->bitPos += (size_t)bits;
}

typedef struct {
    const uint8_t* buffer;
    size_t bitPos;
} RudyBitReader;

static inline void rmdlBitReaderInit(RudyBitReader* br, const uint8_t* buf) {
    br->buffer = buf;
    br->bitPos = 0;
}

static inline uint32_t rmdlBitReaderRead(RudyBitReader* br, int bits) {
    size_t byteIdx = br->bitPos >> 3;
    int bitOffset = (int)(br->bitPos & 7);
    uint32_t combined = (uint32_t)br->buffer[byteIdx];
    combined |= ((uint32_t)br->buffer[byteIdx + 1]) << 8;
    uint32_t val = (combined >> bitOffset) & ((1u << bits) - 1);
    br->bitPos += (size_t)bits;
    return val;
}

// ============================================================================
// 2. Signed Integer Quantize / Dequantize (1..8 bits)
// ============================================================================

static inline uint32_t rmdlQuantizeInt(int val, int nBits) {
    if (nBits == 1) {
        return (val >= 0) ? 1u : 0u;
    }
    int maxV = (1 << (nBits - 1)) - 1;
    int minV = -(1 << (nBits - 1));
    if (val > maxV) val = maxV;
    if (val < minV) val = minV;
    return ((uint32_t)val) & ((1u << nBits) - 1);
}

static inline int rmdlDequantizeInt(uint32_t code, int nBits) {
    if (nBits == 1) {
        return (code & 1) ? 1 : -1;
    }
    int signBit = 1 << (nBits - 1);
    if (code & (uint32_t)signBit) {
        return (int)code - (1 << nBits);
    }
    return (int)code;
}

// ============================================================================
// 3. Universal N-bit Integer Packing (matched to dequant & GEMV consumers)
// ============================================================================
//
// CRITICAL format contract: every downstream reader of packed integer weights
// (tensorGetDataOrDequant, tensorDequantSlice, dequantize1DToFloat, rmdlGemvInt4,
// rmdlGemvSubBit, ai_rmdl_to_gguf.c, torch_ops.c) expects:
//   * INT2  -> 4 values packed per byte, 2-bit fields (LSB field first)
//   * INT4  -> 2 values packed per byte, low nibble first
//   * other N-bit widths -> LSB-first bit-stream (RudyBitWriter)
// This helper MUST mirror that layout; an encoder/decoder mismatch here silently
// corrupts quantized model output into garbage text.
static inline void rmdlPackIntData(uint8_t* rawBytes, const double* data, int64_t count,
                                   double invScale, int nBits) {
    if (nBits == 4) {
        for (int64_t i = 0; i < count; i++) {
            uint32_t code = rmdlQuantizeInt((int)round(data[i] * invScale), 4) & 0x0Fu;
            uint8_t* b = &rawBytes[i >> 1];
            if (i & 1) *b |= (uint8_t)(code << 4);
            else       *b = (uint8_t)code; /* byte is pre-zeroed */
        }
    } else if (nBits == 2) {
        for (int64_t i = 0; i < count; i++) {
            uint32_t code = rmdlQuantizeInt((int)round(data[i] * invScale), 2) & 0x03u;
            rawBytes[i >> 2] |= (uint8_t)(code << (int)((i & 3) * 2));
        }
    } else {
        RudyBitWriter bw;
        rmdlBitWriterInit(&bw, rawBytes);
        for (int64_t i = 0; i < count; i++) {
            int q = (int)round(data[i] * invScale);
            rmdlBitWriterWrite(&bw, rmdlQuantizeInt(q, nBits), nBits);
        }
    }
}

// ============================================================================
// 3. Half Precision FP16 & BF16 Conversion
// ============================================================================

static inline uint16_t rmdlFloatToFp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 31) & 0x1;
    uint32_t exp = (x >> 23) & 0xFF;
    uint32_t frac = x & 0x7FFFFF;
    if (exp == 0xFF) return (uint16_t)((sign << 15) | 0x7C00 | (frac ? 1 : 0));
    if (exp == 0) return (uint16_t)(sign << 15);
    int newExp = (int)exp - 127 + 15;
    if (newExp >= 31) return (uint16_t)((sign << 15) | 0x7C00);
    if (newExp <= 0) return (uint16_t)(sign << 15);
    return (uint16_t)((sign << 15) | (newExp << 10) | (frac >> 13));
}

static inline float rmdlFp16ToFloat(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;
    uint32_t out;
    if (exp == 31) {
        out = (sign << 31) | 0x7F800000 | (frac ? (frac << 13) : 0);
    } else if (exp == 0) {
        if (frac == 0) {
            out = (sign << 31);
        } else {
            return (sign ? -1.0f : 1.0f) * (float)frac / 16777216.0f;
        }
    } else {
        out = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t rmdlFloatToBf16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    return (uint16_t)(x >> 16);
}

static inline float rmdlBf16ToFloat(uint16_t b) {
    uint32_t x = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

// ============================================================================
// 4. Precision Flag & Metadata Helpers
// ============================================================================

static inline int rmdlFlagToBits(uint32_t flags) {
    if (flags & RMDL_FLAG_BIT0125) return 0; // 0.125-bit (sub-bit)
    if (flags & RMDL_FLAG_BIT025) return 0;  // 0.25-bit (sub-bit)
    if (flags & RMDL_FLAG_BIT05) return 0;   // 0.5-bit (sub-bit)
    if (flags & RMDL_FLAG_BIT1) return 1;
    if (flags & RMDL_FLAG_INT2) return 2;
    if (flags & RMDL_FLAG_INT3) return 3;
    if (flags & RMDL_FLAG_INT4) return 4;
    if (flags & RMDL_FLAG_INT5) return 5;
    if (flags & RMDL_FLAG_INT6) return 6;
    if (flags & RMDL_FLAG_INT7) return 7;
    if (flags & RMDL_FLAG_INT8) return 8;
    if (flags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) return 16;
    if (flags & RMDL_FLAG_FP32) return 32;
    if (flags & RMDL_FLAG_FP64) return 64;
    return 8;
}

static inline int rmdlSubBitBlockSize(uint32_t flags) {
    if (flags & RMDL_FLAG_BIT0125) return 64; // 64 weights/byte = 0.125 bit/weight
    if (flags & RMDL_FLAG_BIT025) return 32;  // 32 weights/byte = 0.25 bit/weight
    if (flags & RMDL_FLAG_BIT05) return 16;   // 16 weights/byte = 0.5 bit/weight
    return 8;
}

static inline int rmdlSubBitWeightsPerBit(uint32_t flags) {
    if (flags & RMDL_FLAG_BIT0125) return 8; // 8 weights per bit
    if (flags & RMDL_FLAG_BIT025) return 4;  // 4 weights per bit
    if (flags & RMDL_FLAG_BIT05) return 2;   // 2 weights per bit
    return 1;
}

static inline const char* rmdlFlagToString(uint32_t flags) {
    if ((flags & RMDL_FLAG_Q4_0) && (flags & RMDL_FLAG_MIXED_PRECISION)) return "q4_k_m";
    if (flags & RMDL_FLAG_Q8_0) return "q8_0";
    if (flags & RMDL_FLAG_Q4_0) return "q4_0";
    if (flags & RMDL_FLAG_Q3_0) return "q3_0";
    if (flags & RMDL_FLAG_Q2_0) return "q2_0";
    if (flags & RMDL_FLAG_Q1_58_0) return "q1_58_0";
    if (flags & RMDL_FLAG_Q1_0) return "q1_0";
    if (flags & RMDL_FLAG_Q05_0) return "q05_0";
    if (flags & RMDL_FLAG_Q025_0) return "q025_0";
    if (flags & RMDL_FLAG_BIT0125) return "bit0.125";
    if (flags & RMDL_FLAG_BIT025) return "bit0.25";
    if (flags & RMDL_FLAG_BIT05) return "bit0.5";
    if (flags & RMDL_FLAG_BIT1) return "bit1";
    if (flags & RMDL_FLAG_TERNARY) return "ternary";
    if (flags & RMDL_FLAG_INT2) return "int2";
    if (flags & RMDL_FLAG_INT3) return "int3";
    if (flags & RMDL_FLAG_INT4) return "int4";
    if (flags & RMDL_FLAG_INT5) return "int5";
    if (flags & RMDL_FLAG_INT6) return "int6";
    if (flags & RMDL_FLAG_INT7) return "int7";
    if (flags & RMDL_FLAG_INT8) return "int8";
    if (flags & RMDL_FLAG_FP16) return "fp16";
    if (flags & RMDL_FLAG_BF16) return "bf16";
    if (flags & RMDL_FLAG_FP32) return "fp32";
    return "fp64";
}

static inline uint32_t rmdlStringToFlag(const char* s) {
    if (!s || !*s) return RMDL_FLAG_Q4_0 | RMDL_FLAG_MIXED_PRECISION | RMDL_FLAG_NOISE_OPTIMIZED;
    char base[32];
    size_t len = strcspn(s, ";, +");
    if (len >= sizeof(base)) len = sizeof(base) - 1;
    memcpy(base, s, len);
    base[len] = '\0';
    const char* p = base;

    if (strstr(p, "k_m") || strstr(p, "q4_k_m") || strstr(p, "q4_k") || strstr(p, "k-m"))
        return RMDL_FLAG_Q4_0 | RMDL_FLAG_MIXED_PRECISION | RMDL_FLAG_NOISE_OPTIMIZED;
    if (strcmp(p, "default") == 0 || strcmp(p, "def") == 0)
        return RMDL_FLAG_Q4_0 | RMDL_FLAG_MIXED_PRECISION | RMDL_FLAG_NOISE_OPTIMIZED;
    if (strstr(p, "q025_0") || strstr(p, "block_0.25") || strstr(p, "q025")) return RMDL_FLAG_Q025_0;
    if (strstr(p, "q05_0") || strstr(p, "block_0.5") || strstr(p, "q05")) return RMDL_FLAG_Q05_0;
    if (strstr(p, "q1_58_0") || strstr(p, "q1_58") || strstr(p, "q1.58") || strstr(p, "b1.58_block") || strstr(p, "b1.58") || strstr(p, "bit1.58_block")) return RMDL_FLAG_Q1_58_0;
    if (strstr(p, "q1_0") || strstr(p, "block_1bit") || strstr(p, "q1")) return RMDL_FLAG_Q1_0;
    if (strstr(p, "q3_0") || strstr(p, "block_3bit") || strstr(p, "q3_k") || strstr(p, "q3")) return RMDL_FLAG_Q3_0;
    if (strstr(p, "q2_0") || strstr(p, "block_2bit") || strstr(p, "q2")) return RMDL_FLAG_Q2_0;
    if (strstr(p, "bit0.125") || strstr(p, "0.125bit") || strstr(p, "vq64")) return RMDL_FLAG_BIT0125;
    if (strstr(p, "bit0.25") || strstr(p, "0.25bit") || strstr(p, "vq32")) return RMDL_FLAG_BIT025;
    if (strstr(p, "bit0.5") || strstr(p, "0.5bit") || strstr(p, "vq16")) return RMDL_FLAG_BIT05;
    if (strstr(p, "bit1.58") || strstr(p, "1.58bit") || strstr(p, "ternary")) return RMDL_FLAG_TERNARY;
    if (strstr(p, "bit1") || strstr(p, "1bit") || strstr(p, "binary")) return RMDL_FLAG_BIT1;
    if (strstr(p, "q4_0") || strstr(p, "int4_block") || strstr(p, "block_q4") || strncmp(p, "q4", 2) == 0) return RMDL_FLAG_Q4_0;
    if (strstr(p, "q8_0") || strstr(p, "int8_block") || strstr(p, "block_q8") || strncmp(p, "q8", 2) == 0) return RMDL_FLAG_Q8_0;
    if (strstr(p, "int2") || strstr(p, "bit2") || strstr(p, "2bit")) return RMDL_FLAG_INT2;
    if (strstr(p, "int3") || strstr(p, "bit3") || strstr(p, "3bit")) return RMDL_FLAG_INT3;
    if (strstr(p, "int4") || strstr(p, "bit4") || strstr(p, "4bit") || strstr(p, "qint4")) return RMDL_FLAG_INT4;
    if (strstr(p, "int5") || strstr(p, "bit5") || strstr(p, "5bit")) return RMDL_FLAG_INT5;
    if (strstr(p, "int6") || strstr(p, "bit6") || strstr(p, "6bit")) return RMDL_FLAG_INT6;
    if (strstr(p, "int7") || strstr(p, "bit7") || strstr(p, "7bit")) return RMDL_FLAG_INT7;
    if (strstr(p, "int8") || strstr(p, "bit8") || strstr(p, "8bit") || strstr(p, "qint8")) return RMDL_FLAG_INT8;
    if (strstr(p, "bf16") || strstr(p, "bfloat16")) return RMDL_FLAG_BF16;
    if (strstr(p, "fp16") || strstr(p, "16bit") || strstr(p, "half") || strstr(p, "float16")) return RMDL_FLAG_FP16;
    if (strstr(p, "fp32") || strstr(p, "32bit") || strstr(p, "float") || strstr(p, "float32")) return RMDL_FLAG_FP32;
    if (strstr(p, "fp64") || strstr(p, "64bit") || strstr(p, "double")) return RMDL_FLAG_FP64;
    return RMDL_FLAG_Q4_0 | RMDL_FLAG_MIXED_PRECISION | RMDL_FLAG_NOISE_OPTIMIZED;
}

static inline bool rmdlIsBlockQuantized(uint32_t flags) {
    return (flags & (RMDL_FLAG_Q8_0 | RMDL_FLAG_Q4_0 | RMDL_FLAG_Q3_0 | RMDL_FLAG_Q2_0 | RMDL_FLAG_Q1_58_0 | RMDL_FLAG_Q1_0 | RMDL_FLAG_Q05_0 | RMDL_FLAG_Q025_0)) != 0;
}

static inline int rmdlBlockSize(uint32_t flags) {
    if (flags & RMDL_FLAG_Q025_0) return 128;
    if (flags & RMDL_FLAG_Q05_0) return 64;
    return 32;
}

static inline size_t rmdlBlockBytes(uint32_t flags) {
    if (flags & RMDL_FLAG_Q8_0) return sizeof(RmdlBlockQ8_0);
    if (flags & RMDL_FLAG_Q4_0) return sizeof(RmdlBlockQ4_0);
    if (flags & RMDL_FLAG_Q3_0) return sizeof(RmdlBlockQ3_0);
    if (flags & RMDL_FLAG_Q2_0) return sizeof(RmdlBlockQ2_0);
    if (flags & RMDL_FLAG_Q1_58_0) return sizeof(RmdlBlockQ1_58_0);
    if (flags & RMDL_FLAG_Q1_0) return sizeof(RmdlBlockQ1_0);
    if (flags & RMDL_FLAG_Q05_0) return sizeof(RmdlBlockQ05_0);
    if (flags & RMDL_FLAG_Q025_0) return sizeof(RmdlBlockQ025_0);
    return 0;
}

static inline uint64_t rmdlCalculateTensorWeightBytes(uint64_t totalElements, uint32_t flags) {
    if (flags & RMDL_FLAG_Q8_0) {
        return ((totalElements + 31) / 32) * sizeof(RmdlBlockQ8_0);
    }
    if (flags & RMDL_FLAG_Q4_0) {
        return ((totalElements + 31) / 32) * sizeof(RmdlBlockQ4_0);
    }
    if (flags & RMDL_FLAG_Q3_0) {
        return ((totalElements + 31) / 32) * sizeof(RmdlBlockQ3_0);
    }
    if (flags & RMDL_FLAG_Q2_0) {
        return ((totalElements + 31) / 32) * sizeof(RmdlBlockQ2_0);
    }
    if (flags & RMDL_FLAG_Q1_58_0) {
        return ((totalElements + 31) / 32) * sizeof(RmdlBlockQ1_58_0);
    }
    if (flags & RMDL_FLAG_Q1_0) {
        return ((totalElements + 31) / 32) * sizeof(RmdlBlockQ1_0);
    }
    if (flags & RMDL_FLAG_Q05_0) {
        return ((totalElements + 63) / 64) * sizeof(RmdlBlockQ05_0);
    }
    if (flags & RMDL_FLAG_Q025_0) {
        return ((totalElements + 127) / 128) * sizeof(RmdlBlockQ025_0);
    }
    if (flags & RMDL_FLAG_FP64) {
        return totalElements * sizeof(double);
    }
    if (flags & RMDL_FLAG_FP32) {
        return totalElements * sizeof(float);
    }
    if (flags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
        return totalElements * sizeof(uint16_t);
    }
    if (flags & RMDL_FLAG_TERNARY) {
        return ((totalElements + 3) / 4) + sizeof(float);
    }
    if (flags & RMDL_FLAG_BIT0125) {
        return ((totalElements + 63) / 64) + sizeof(float);
    }
    if (flags & RMDL_FLAG_BIT025) {
        return ((totalElements + 31) / 32) + sizeof(float);
    }
    if (flags & RMDL_FLAG_BIT05) {
        return ((totalElements + 15) / 16) + sizeof(float);
    }
    int bits = rmdlFlagToBits(flags);
    return ((totalElements * (uint64_t)bits + 7) / 8) + sizeof(float);
}

static inline bool rmdlIsSensitiveTensor(const char* name, uint32_t ndim, uint64_t totalElements) {
    if (!name) return false;
    if (ndim <= 1 || totalElements <= 8192) return true;
    if (strstr(name, "norm") || strstr(name, "ln_") || strstr(name, "bias")) return true;
    if (strstr(name, "token_embd") || strstr(name, "embed_tokens") || strstr(name, "wte") || strstr(name, "word_embeddings")) return true;
    if (strstr(name, "output.weight") || strstr(name, "lm_head")) return true;
    return false;
}

// llama.cpp layer bit-allocation scheduling heuristic
static inline bool rmdlUseMoreBits(int layerIdx, int totalLayers) {
    if (totalLayers <= 0 || layerIdx < 0) return false;
    return (layerIdx < totalLayers / 8) ||
           (layerIdx >= 7 * totalLayers / 8) ||
           ((layerIdx - totalLayers / 8) % 3 == 2);
}

static inline uint32_t rmdlPromotePrecision(uint32_t baseFlags) {
    uint32_t clean = baseFlags & ~RMDL_FLAG_OPTIMIZED_MASK;
    if (clean & (RMDL_FLAG_Q025_0 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) return RMDL_FLAG_Q05_0;
    if (clean & (RMDL_FLAG_Q05_0 | RMDL_FLAG_BIT05)) return RMDL_FLAG_Q1_0;
    if (clean & (RMDL_FLAG_Q1_0 | RMDL_FLAG_BIT1)) return RMDL_FLAG_Q1_58_0;
    if (clean & (RMDL_FLAG_Q1_58_0 | RMDL_FLAG_Q2_0 | RMDL_FLAG_INT2 | RMDL_FLAG_TERNARY)) return RMDL_FLAG_Q3_0;
    if (clean & (RMDL_FLAG_Q3_0 | RMDL_FLAG_INT3)) return RMDL_FLAG_Q4_0;
    if (clean & (RMDL_FLAG_Q4_0 | RMDL_FLAG_INT4)) return RMDL_FLAG_Q8_0;
    return clean;
}

static inline bool rmdlIsAttentionTensor(const char* name) {
    if (!name) return false;
    if (strstr(name, "attn_") || strstr(name, "qkv") || strstr(name, "q_proj") ||
        strstr(name, "k_proj") || strstr(name, "v_proj") || strstr(name, "out_proj") ||
        strstr(name, "ssm_") || strstr(name, "self_attn")) {
        return true;
    }
    return false;
}

static inline uint32_t rmdlGetTensorPrecisionEx(const char* name, uint32_t baseFlags, uint32_t ndim, uint64_t totalElements, int layerIdx, int totalLayers) {
    uint32_t cleanBase = baseFlags & ~RMDL_FLAG_OPTIMIZED_MASK;
    if (cleanBase & (RMDL_FLAG_FP64 | RMDL_FLAG_FP32 | RMDL_FLAG_FP16 | RMDL_FLAG_BF16 | RMDL_FLAG_INT8 | RMDL_FLAG_Q8_0)) {
        return cleanBase;
    }
    // Sensitive tensor rules (llama.cpp standard):
    // 1. Layer norms and biases are preserved at FP16 for zero variance degradation
    // 2. Embeddings and LM Head are preserved at block Q8_0 for unskewed vocabulary distribution
    if (rmdlIsSensitiveTensor(name, ndim, totalElements)) {
        if (ndim <= 1 || (name && (strstr(name, "norm") || strstr(name, "bias")))) {
            return RMDL_FLAG_FP16;
        }
        return (cleanBase == RMDL_FLAG_Q4_0 || cleanBase == RMDL_FLAG_Q3_0) ? RMDL_FLAG_Q4_0 : RMDL_FLAG_Q8_0;
    }

    // Attention & K-Quant Layer Preservation (Smart Hybrid Low-Bit):
    // In low-bit models (Q3_0, Q2_0, Q1_0, sub-bit), preserving attention projections at Q4_0
    // prevents attention entropy collapse and restores context routing, while the heavy
    // FFN layers remain at 3-bit or 2-bit for extreme compression.
    if ((baseFlags & RMDL_FLAG_MIXED_PRECISION) &&
        (cleanBase & (RMDL_FLAG_Q3_0 | RMDL_FLAG_Q1_58_0 | RMDL_FLAG_Q1_0 | RMDL_FLAG_Q2_0 | RMDL_FLAG_BIT1 | RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_TERNARY))) {
        if (rmdlIsAttentionTensor(name)) {
            return (cleanBase & (RMDL_FLAG_Q1_0 | RMDL_FLAG_BIT1)) ? RMDL_FLAG_Q3_0 : RMDL_FLAG_Q4_0;
        }
        if (rmdlUseMoreBits(layerIdx, totalLayers)) {
            return rmdlPromotePrecision(cleanBase);
        }
    }
    return cleanBase;
}

static inline uint32_t rmdlGetTensorPrecision(const char* name, uint32_t baseFlags, uint32_t ndim, uint64_t totalElements) {
    int layerIdx = -1;
    if (name && strstr(name, "blk.")) sscanf(name, "blk.%d.", &layerIdx);
    return rmdlGetTensorPrecisionEx(name, baseFlags, ndim, totalElements, layerIdx, 33);
}

// ============================================================================
// 5. Accuracy-Preserving Quantization: Optimal Scale via MSE Grid Search
// ============================================================================

static inline float rmdlFindOptimalScaleMse(const float* sample, size_t count, int nBits, float absmax) {
    if (absmax < 1e-12f || count == 0) return 1.0f;
    int maxQ = (1 << (nBits - 1)) - 1;
    if (maxQ <= 0) maxQ = 1;
    int minQ = -(1 << (nBits - 1));

    if (nBits >= 8) {
        return absmax / (float)maxQ;
    }

    static const float kAlphas[] = { 0.50f, 0.60f, 0.68f, 0.75f, 0.82f, 0.88f, 0.94f, 1.00f };
    const int nAlphas = (int)(sizeof(kAlphas) / sizeof(kAlphas[0]));

    float bestScale = absmax / (float)maxQ;
    double bestMse = 1e30;

    for (int a = 0; a < nAlphas; a++) {
        float candScale = (kAlphas[a] * absmax) / (float)maxQ;
        if (candScale < 1e-12f) candScale = 1e-12f;
        float invScale = 1.0f / candScale;

        double totalErr = 0.0;
        for (size_t i = 0; i < count; i++) {
            float w = sample[i];
            float scaled = w * invScale;
            int q = (int)roundf(scaled);
            if (q > maxQ) q = maxQ;
            if (q < minQ) q = minQ;
            float dequant = (float)q * candScale;
            float diff = w - dequant;
            totalErr += (double)(diff * diff);
        }

        double mse = totalErr / (double)count;
        if (mse < bestMse) {
            bestMse = mse;
            bestScale = candScale;
        }
    }

    return bestScale;
}

static inline float rmdlFindOptimalScaleMseDouble(const double* data, size_t count, int nBits, double absmax) {
    if (absmax < 1e-12 || count == 0) return 1.0f;
    int maxQ = (1 << (nBits - 1)) - 1;
    if (maxQ <= 0) maxQ = 1;
    int minQ = -(1 << (nBits - 1));

    if (nBits >= 8) {
        return (float)(absmax / (double)maxQ);
    }

    static const double kAlphas[] = { 0.50, 0.60, 0.68, 0.75, 0.82, 0.88, 0.94, 1.00 };
    const int nAlphas = (int)(sizeof(kAlphas) / sizeof(kAlphas[0]));

    size_t sampleStep = 1;
    if (count > 16384) {
        sampleStep = count / 16384;
    }

    float bestScale = (float)(absmax / (double)maxQ);
    double bestMse = 1e30;

    for (int a = 0; a < nAlphas; a++) {
        double candScale = (kAlphas[a] * absmax) / (double)maxQ;
        if (candScale < 1e-12) candScale = 1e-12;
        double invScale = 1.0 / candScale;

        double totalErr = 0.0;
        size_t samples = 0;
        for (size_t i = 0; i < count; i += sampleStep) {
            double w = data[i];
            double scaled = w * invScale;
            int q = (int)round(scaled);
            if (q > maxQ) q = maxQ;
            if (q < minQ) q = minQ;
            double dequant = (double)q * candScale;
            double diff = w - dequant;
            totalErr += diff * diff;
            samples++;
        }

        if (samples > 0) {
            double mse = totalErr / (double)samples;
            if (mse < bestMse) {
                bestMse = mse;
                bestScale = (float)candScale;
            }
        }
    }

    return bestScale;
}

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_QUANT_PACK_H

#ifndef RUDY_GGUF_DEQUANT_H
#define RUDY_GGUF_DEQUANT_H

/*
 * gguf_dequant.h — GGUF Block Dequantization to FP32
 *
 * Provides proper dequantization of all GGUF quantization block types
 * (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K)
 * back to full FP32 precision.
 *
 * This is critical for high-quality GGUF-to-RMDL conversion: we must
 * first reconstruct the original FP32 weights from GGUF's per-block
 * quantization scheme before re-quantizing into RMDL's target format.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
 * 1. GGUF Quantization Type Enumerations
 * ======================================================================== */

#define GGUF_QT_F32    0
#define GGUF_QT_F16    1
#define GGUF_QT_Q4_0   2
#define GGUF_QT_Q4_1   3
#define GGUF_QT_Q5_0   6
#define GGUF_QT_Q5_1   7
#define GGUF_QT_Q8_0   8
#define GGUF_QT_Q8_1   9
#define GGUF_QT_Q2_K  10
#define GGUF_QT_Q3_K  11
#define GGUF_QT_Q4_K  12
#define GGUF_QT_Q5_K  13
#define GGUF_QT_Q6_K  14
#define GGUF_QT_Q8_K  15
#define GGUF_QT_IQ2_XXS 16
#define GGUF_QT_IQ2_XS  17
#define GGUF_QT_IQ3_XXS 18
#define GGUF_QT_IQ1_S   19
#define GGUF_QT_IQ4_NL  20
#define GGUF_QT_IQ3_S   21
#define GGUF_QT_IQ2_S   22
#define GGUF_QT_IQ4_XS  23
#define GGUF_QT_I8      24
#define GGUF_QT_I16     25
#define GGUF_QT_I32     26
#define GGUF_QT_I64     27
#define GGUF_QT_F64     28
#define GGUF_QT_BF16    30

/* ========================================================================
 * 2. GGUF Block Struct Definitions (matching llama.cpp layout)
 * ======================================================================== */

/* Q4_0: block_size=32, sizeof=18 bytes (fp16 d + 16 nibble bytes) */
#pragma pack(push, 1)
typedef struct { uint16_t d; uint8_t qs[16]; } GgufBlockQ4_0;
/* Q4_1: block_size=32, sizeof=20 bytes (fp16 d + fp16 m + 16 nibble bytes) */
typedef struct { uint16_t d; uint16_t m; uint8_t qs[16]; } GgufBlockQ4_1;
/* Q5_0: block_size=32, sizeof=22 bytes (fp16 d + 4 byte high-bit mask + 16 nibble bytes) */
typedef struct { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; } GgufBlockQ5_0;
/* Q5_1: block_size=32, sizeof=24 bytes (fp16 d + fp16 m + 4 byte high-bit mask + 16 nibble bytes) */
typedef struct { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; } GgufBlockQ5_1;
/* Q8_0: block_size=32, sizeof=34 bytes (fp16 d + 32 int8 quants) */
typedef struct { uint16_t d; int8_t qs[32]; } GgufBlockQ8_0;
/* Q8_1: block_size=32, sizeof=36 bytes (fp16 d + fp16 s + 32 int8 quants) */
typedef struct { float d; float s; int8_t qs[32]; } GgufBlockQ8_1;

/* K-Quant types: superblock = 256 elements */
/* Q2_K: block_size=256, sizeof=84 bytes */
typedef struct {
    uint8_t scales[16];   /* scales and mins, quantized with 4 bits */
    uint8_t qs[64];       /* quants, 2 bits per weight */
    uint16_t d;            /* super-block scale */
    uint16_t dmin;         /* super-block minimum */
} GgufBlockQ2_K;

/* Q3_K: block_size=256, sizeof=110 bytes */
typedef struct {
    uint8_t hmask[32];    /* high-bit masks */
    uint8_t qs[64];       /* quants, 2 low bits per weight */
    uint8_t scales[12];   /* scales, quantized with 6 bits */
    uint16_t d;            /* super-block scale */
} GgufBlockQ3_K;

/* Q4_K: block_size=256, sizeof=144 bytes */
typedef struct {
    uint16_t d;            /* super-block scale for quantized scales */
    uint16_t dmin;         /* super-block scale for quantized mins */
    uint8_t scales[12];   /* scales and mins (4+4 bits each, packed in 12 bytes) */
    uint8_t qs[128];      /* 4-bit quants for 256 elements */
} GgufBlockQ4_K;

/* Q5_K: block_size=256, sizeof=176 bytes */
typedef struct {
    uint16_t d;            /* super-block scale */
    uint16_t dmin;         /* super-block min */
    uint8_t scales[12];   /* scales and mins */
    uint8_t qh[32];       /* 5th bit of quants */
    uint8_t qs[128];      /* low 4 bits of quants */
} GgufBlockQ5_K;

/* Q6_K: block_size=256, sizeof=210 bytes */
typedef struct {
    uint8_t ql[128];      /* quants, lower 4 bits */
    uint8_t qh[64];       /* quants, upper 2 bits */
    int8_t scales[16];    /* scales, quantized with 8 bits */
    uint16_t d;            /* super-block scale */
} GgufBlockQ6_K;

/* Q8_K: block_size=256, sizeof=292 bytes */
typedef struct {
    float d;               /* super-block scale */
    int8_t qs[256];       /* quants */
    int16_t bsums[16];    /* block sums for 16 sub-blocks of 16 */
} GgufBlockQ8_K;
#pragma pack(pop)

/* ========================================================================
 * 3. Core Dequantization API
 * ======================================================================== */

/**
 * Returns the number of raw bytes needed to store `numElements` weights
 * in the given GGUF quantization type.
 */
size_t ggufTypeBytes(uint32_t ggufType, uint64_t numElements);

/**
 * Overflow-checked form of ggufTypeBytes(): returns false when the byte count
 * does not fit in size_t, or when the block arithmetic would wrap. Use this
 * whenever `numElements` comes from a file header.
 */
bool ggufTypeBytesChecked(uint32_t ggufType, uint64_t numElements, size_t* outBytes);

/**
 * Returns the block size (number of scalar weights per block) for a GGUF type.
 */
int ggufTypeBlockSize(uint32_t ggufType);

/**
 * Dequantize `numElements` weights from GGUF block format to FP32.
 *
 * @param src         Pointer to raw GGUF block data
 * @param dst         Pointer to FP32 output buffer (must hold numElements floats)
 * @param numElements Number of scalar weights to dequantize
 * @param ggufType    GGUF quantization type (GGUF_QT_*)
 * @return            true on success, false if type is unsupported
 */
bool ggufDequantToFp32(const void* src, float* dst, uint64_t numElements, uint32_t ggufType);

/**
 * Returns true if the given GGUF type is a block-quantized format that
 * requires proper dequantization (as opposed to raw F32/F16/I8).
 */
bool ggufTypeIsBlockQuantized(uint32_t ggufType);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_GGUF_DEQUANT_H */

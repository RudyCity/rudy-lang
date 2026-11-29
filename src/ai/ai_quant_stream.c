#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/core/safe_arith.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if ((defined(__AVX2__) || defined(__AVX__)) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))))
#include <immintrin.h>
#endif

bool rmdlReadQuantizedTensorData(FILE* f, uint32_t flags, int64_t totalElements, float* outScale, void** outRawBytes, size_t* outRawLen) {
    if (!f || totalElements <= 0 || !outScale || !outRawBytes || !outRawLen) return false;

    float scale = 1.0f;
    /* totalElements comes from a file record. Size the payload with checked
     * arithmetic: an astronomically large count would otherwise wrap the byte
     * length and hand the dequantizer a short buffer for a huge tensor. */
    uint64_t count = (uint64_t)totalElements;   /* totalElements > 0 checked above */
    uint64_t rawLen64 = 0;

    if (rmdlIsBlockQuantized(flags)) {
        scale = 1.0f;
        uint64_t bSize = (uint64_t)rmdlBlockSize(flags);
        uint64_t blocks = count / bSize + ((count % bSize) != 0);
        if (!rudy_ck_mul_u64(blocks, (uint64_t)rmdlBlockBytes(flags), &rawLen64)) return false;
    } else if (flags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
        if (fread(&scale, sizeof(float), 1, f) != 1) return false;
        uint64_t wPerByte = (uint64_t)rmdlSubBitWeightsPerBit(flags) * 8u;
        rawLen64 = count / wPerByte + ((count % wPerByte) != 0);
    } else if (flags & RMDL_FLAG_BIT1) {
        if (fread(&scale, sizeof(float), 1, f) != 1) return false;
        rawLen64 = count / 8u + ((count % 8u) != 0);
    } else if (flags & RMDL_FLAG_TERNARY) {
        if (fread(&scale, sizeof(float), 1, f) != 1) return false;
        rawLen64 = count / 4u + ((count % 4u) != 0);
    } else if (flags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
        scale = 1.0f;
        if (!rudy_ck_mul_u64(count, sizeof(uint16_t), &rawLen64)) return false;
    } else if (flags & RMDL_FLAG_FP32) {
        scale = 1.0f;
        if (!rudy_ck_mul_u64(count, sizeof(float), &rawLen64)) return false;
    } else if (flags & RMDL_FLAG_FP64) {
        scale = 1.0f;
        if (!rudy_ck_mul_u64(count, sizeof(double), &rawLen64)) return false;
    } else {
        // Universal Integer quant (INT2..INT8)
        if (fread(&scale, sizeof(float), 1, f) != 1) return false;
        int nBits = rmdlFlagToBits(flags);
        if (nBits <= 0) nBits = 4;
        uint64_t bits = 0;
        if (!rudy_ck_mul_u64(count, (uint64_t)nBits, &bits)) return false;
        rawLen64 = bits / 8u + ((bits % 8u) != 0);
    }
    if (rawLen64 > (uint64_t)(SIZE_MAX - 16)) return false;
    size_t rawLen = (size_t)rawLen64;

    void* raw = malloc(rawLen + 16);
    if (!raw) return false;
    memset((uint8_t*)raw + rawLen, 0, 16);

    if (fread(raw, 1, rawLen, f) != rawLen) {
        free(raw);
        return false;
    }

    *outScale = scale;
    *outRawBytes = raw;
    *outRawLen = rawLen;
    return true;
}

static double* s_dequantScratch = NULL;
static size_t s_scratchCap = 0;

const double* tensorGetDataOrDequant(ObjTensor* t) {
    if (!t) return NULL;
    if (t->data != NULL) return t->data;

    size_t total = (size_t)t->totalElements;
    if (total == 0) return NULL;

    if (s_scratchCap < total) {
        size_t newCap = total + 65536;
        double* newBuf = (double*)realloc(s_dequantScratch, newCap * sizeof(double));
        if (!newBuf) return NULL;
        s_dequantScratch = newBuf;
        s_scratchCap = newCap;
    }

    if (t->onGpu && t->intParam3 == 1 && t->gpuPointer != NULL) {
        /* FP64 CUDA tensor — host buffer was freed after .cuda(), sync back */
        cudaTensorSyncToHost(t);  /* re-allocs t->data and copies D2H */
        if (t->data != NULL) return t->data;
    }

    if (!t->gpuPointer) {
        /* Truncated/missing tensor data: return zeros */
        memset(s_dequantScratch, 0, total * sizeof(double));
        return s_dequantScratch;
    }

    uint32_t flags = (uint32_t)t->intParam1;
    double scale = t->scalarParam;
    const uint8_t* raw = (const uint8_t*)t->gpuPointer;

    if (rmdlIsBlockQuantized(flags)) {
        float fBuf[1024];
        size_t bSize = (size_t)rmdlBlockSize(flags);
        size_t bBytes = rmdlBlockBytes(flags);
        size_t offset = 0;
        while (offset < total) {
            size_t chunk = total - offset;
            if (chunk > 1024) chunk = 1024;
            chunk = (chunk / bSize) * bSize;
            if (chunk == 0) chunk = (total - offset > bSize) ? bSize : (total - offset);
            size_t blockByteOffset = (offset / bSize) * bBytes;
            dequantizeRowBlock(flags, (const uint8_t*)raw + blockByteOffset, fBuf, (int64_t)chunk);
            for (size_t k = 0; k < chunk && offset + k < total; k++) {
                s_dequantScratch[offset + k] = (double)fBuf[k];
            }
            offset += chunk;
        }
    } else if (flags & RMDL_FLAG_INT4) {
        size_t half = total / 2;
        size_t i = 0;
        for (size_t b = 0; b < half; b++) {
            uint8_t byte = raw[b];
            int q0 = (int)(byte & 0x0F);
            if (q0 >= 8) q0 -= 16;
            int q1 = (int)((byte >> 4) & 0x0F);
            if (q1 >= 8) q1 -= 16;
            s_dequantScratch[i++] = (double)q0 * scale;
            s_dequantScratch[i++] = (double)q1 * scale;
        }
        if (i < total) {
            uint8_t byte = raw[half];
            int q0 = (int)(byte & 0x0F);
            if (q0 >= 8) q0 -= 16;
            s_dequantScratch[i++] = (double)q0 * scale;
        }
    } else if (flags & RMDL_FLAG_TERNARY) {
        size_t i = 0;
        size_t byteIdx = 0;
        while (i < total) {
            uint8_t b = raw[byteIdx++];
            for (int p = 0; p < 4 && i < total; p++) {
                uint8_t code = (uint8_t)((b >> (p * 2)) & 0x03);
                double val = (code == 1) ? 1.0 : ((code == 2) ? -1.0 : 0.0);
                s_dequantScratch[i++] = val * scale;
            }
        }
    } else if (flags & RMDL_FLAG_BIT1) {
        size_t i = 0;
        size_t byteIdx = 0;
        while (i < total) {
            uint8_t b = raw[byteIdx++];
            for (int bit = 0; bit < 8 && i < total; bit++) {
                double val = (b & (1 << bit)) ? 1.0 : -1.0;
                s_dequantScratch[i++] = val * scale;
            }
        }
    } else if (flags & RMDL_FLAG_INT2) {
        size_t i = 0;
        size_t byteIdx = 0;
        while (i < total) {
            uint8_t b = raw[byteIdx++];
            for (int p = 0; p < 4 && i < total; p++) {
                uint32_t code = (b >> (p * 2)) & 0x03;
                int q = (code >= 2) ? ((int)code - 4) : (int)code;
                s_dequantScratch[i++] = (double)q * scale;
            }
        }
    } else if (flags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
        int wPerBit = rmdlSubBitWeightsPerBit(flags);
        size_t i = 0;
        size_t byteIdx = 0;
        while (i < total) {
            uint8_t b = raw[byteIdx++];
            for (int bit = 0; bit < 8 && i < total; bit++) {
                double sign = (b & (1 << bit)) ? 1.0 : -1.0;
                double val = sign * scale;
                for (int g = 0; g < wPerBit && i < total; g++) {
                    s_dequantScratch[i++] = val;
                }
            }
        }
    } else if (flags & RMDL_FLAG_INT8) {
        const int8_t* sraw = (const int8_t*)raw;
        for (size_t i = 0; i < total; i++) {
            s_dequantScratch[i] = (double)sraw[i] * scale;
        }
    } else if (flags & RMDL_FLAG_FP16) {
        for (size_t i = 0; i < total; i++) {
            uint16_t h16; memcpy(&h16, raw + i * sizeof(h16), sizeof(h16)); s_dequantScratch[i] = (double)rmdlFp16ToFloat(h16);
        }
    } else if (flags & RMDL_FLAG_BF16) {
        for (size_t i = 0; i < total; i++) {
            uint16_t h16; memcpy(&h16, raw + i * sizeof(h16), sizeof(h16)); s_dequantScratch[i] = (double)rmdlBf16ToFloat(h16);
        }
    } else if (flags & RMDL_FLAG_FP32) {
        for (size_t i = 0; i < total; i++) {
            float f32v; memcpy(&f32v, raw + i * sizeof(f32v), sizeof(f32v)); s_dequantScratch[i] = (double)f32v;
        }
    } else if (flags & RMDL_FLAG_FP64) {
        for (size_t i = 0; i < total; i++) {
            double f64v; memcpy(&f64v, raw + i * sizeof(f64v), sizeof(f64v)); s_dequantScratch[i] = f64v;
        }
    } else {
        // Generic N-bit
        int nBits = rmdlFlagToBits(flags);
        RudyBitReader br;
        rmdlBitReaderInit(&br, raw);
        for (size_t i = 0; i < total; i++) {
            uint32_t code = rmdlBitReaderRead(&br, nBits);
            int q = rmdlDequantizeInt(code, nBits);
            s_dequantScratch[i] = (double)q * scale;
        }
    }

    return s_dequantScratch;
}

void tensorDequantSlice(ObjTensor* t, int64_t offset, int64_t count, double* outDst) {
    if (!t || !outDst || count <= 0) return;
    if (t->totalElements <= 0) {
        memset(outDst, 0, (size_t)count * sizeof(double));
        return;
    }
    int64_t totalEl = t->totalElements;
    if (t->data != NULL) {
        for (int64_t k = 0; k < count; k++) {
            outDst[k] = t->data[(offset + k) % totalEl];
        }
        return;
    }
    if (!t->gpuPointer) {
        memset(outDst, 0, (size_t)count * sizeof(double));
        return;
    }

    uint32_t flags = (uint32_t)t->intParam1;
    double scale = t->scalarParam;
    const uint8_t* raw = (const uint8_t*)t->gpuPointer;

    if (rmdlIsBlockQuantized(flags)) {
        size_t bSize = (size_t)rmdlBlockSize(flags);
        size_t bBytes = rmdlBlockBytes(flags);
        int64_t done = 0;
        float tmpBlock[128];
        while (done < count) {
            int64_t chunk = count - done;
            int64_t curOffset = (offset + done) % totalEl;
            int64_t startBlock = curOffset / (int64_t)bSize;
            int64_t inBlock = curOffset % (int64_t)bSize;
            int64_t blockElems = (int64_t)bSize - inBlock;
            if (chunk > blockElems) chunk = blockElems;

            const uint8_t* bPtr = raw + (size_t)startBlock * bBytes;
            dequantizeRowBlock(flags, bPtr, tmpBlock, (int64_t)bSize);
            for (int64_t j = 0; j < chunk; j++) {
                outDst[done + j] = (double)tmpBlock[inBlock + j];
            }
            done += chunk;
        }
    } else if (flags & RMDL_FLAG_INT4) {
        for (int64_t k = 0; k < count; k++) {
            int64_t idx = (offset + k) % totalEl;
            uint8_t byte = raw[idx >> 1];
            int q = (idx & 1) ? (int)((byte >> 4) & 0x0F) : (int)(byte & 0x0F);
            if (q >= 8) q -= 16;
            outDst[k] = (double)q * scale;
        }
    } else if (flags & RMDL_FLAG_BIT1) {
        for (int64_t k = 0; k < count; k++) {
            int64_t idx = (offset + k) % totalEl;
            uint8_t byte = raw[idx >> 3];
            int bit = (int)(idx & 7);
            double val = (byte & (1 << bit)) ? 1.0 : -1.0;
            outDst[k] = val * scale;
        }
    } else if (flags & RMDL_FLAG_TERNARY) {
        for (int64_t k = 0; k < count; k++) {
            int64_t idx = (offset + k) % totalEl;
            uint8_t byte = raw[idx >> 2];
            int p = (int)(idx & 3);
            uint8_t code = (uint8_t)((byte >> (p * 2)) & 0x03);
            double val = (code == 1) ? 1.0 : ((code == 2) ? -1.0 : 0.0);
            outDst[k] = val * scale;
        }
    } else if (flags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
        int wPerBit = rmdlSubBitWeightsPerBit(flags);
        for (int64_t k = 0; k < count; k++) {
            int64_t bitIdx = ((offset + k) % totalEl) / wPerBit;
            uint8_t byte = raw[bitIdx >> 3];
            int bit = (int)(bitIdx & 7);
            double sign = (byte & (1 << bit)) ? 1.0 : -1.0;
            outDst[k] = sign * scale;
        }
    } else if (flags & RMDL_FLAG_INT8) {
        const int8_t* sraw = (const int8_t*)raw;
        for (int64_t k = 0; k < count; k++) {
            outDst[k] = (double)sraw[(offset + k) % totalEl] * scale;
        }
    } else if (flags & RMDL_FLAG_FP32) {
        for (int64_t k = 0; k < count; k++) {
            float f32v; memcpy(&f32v, raw + (size_t)((offset + k) % totalEl) * sizeof(f32v), sizeof(f32v)); outDst[k] = (double)f32v;
        }
    } else if (flags & RMDL_FLAG_FP16) {
        for (int64_t k = 0; k < count; k++) {
            uint16_t h16; memcpy(&h16, raw + (size_t)((offset + k) % totalEl) * sizeof(h16), sizeof(h16)); outDst[k] = (double)rmdlFp16ToFloat(h16);
        }
    } else if (flags & RMDL_FLAG_BF16) {
        for (int64_t k = 0; k < count; k++) {
            uint16_t h16; memcpy(&h16, raw + (size_t)((offset + k) % totalEl) * sizeof(h16), sizeof(h16)); outDst[k] = (double)rmdlBf16ToFloat(h16);
        }
    } else {
        int nBits = rmdlFlagToBits(flags);
        for (int64_t k = 0; k < count; k++) {
            int64_t bitPos = ((offset + k) % totalEl) * nBits;
            size_t byteIdx = (size_t)(bitPos >> 3);
            int bitOffset = (int)(bitPos & 7);
            uint32_t combined = (uint32_t)raw[byteIdx];
            combined |= ((uint32_t)raw[byteIdx + 1]) << 8;
            uint32_t code = (combined >> bitOffset) & ((1u << nBits) - 1);
            int q = rmdlDequantizeInt(code, nBits);
            outDst[k] = (double)q * scale;
        }
    }
}

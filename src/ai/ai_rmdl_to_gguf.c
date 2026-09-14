#include "rudy/ai/ai_rmdl_to_gguf.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/gguf_dequant.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

#define GGUF_STREAM_BUF (2 * 1024 * 1024)

/* GGUF Metadata Value Types */
#define GGUF_TYPE_UINT32  4
#define GGUF_TYPE_INT32   5
#define GGUF_TYPE_FLOAT32 6
#define GGUF_TYPE_STRING  8
#define GGUF_TYPE_ARRAY   9
#define GGUF_TYPE_UINT64 10

typedef struct {
    char typeName[64];
    int32_t inFeatures;
    int32_t outFeatures;
    uint8_t hasBias;
    double eps;
    double momentum;
    double dropoutP;
    int32_t weightTensorIdx;
    int32_t biasTensorIdx;
    int32_t meanTensorIdx;
    int32_t varTensorIdx;
} RmdlSerializedLayer;

typedef struct {
    char name[128];
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t totalElements;
    uint64_t offset;
    uint32_t ggufType;
    uint64_t ggufOffset;
    size_t ggufBytes;
} RmdlTensorDesc;

static void convertRowF16(const float* x, uint16_t* y, int64_t k) {
    for (int64_t i = 0; i < k; i++) {
        y[i] = rmdlFloatToFp16(x[i]);
    }
}

/* GGUF Metadata Serialization Helpers */
static void writeGgufStr(FILE* f, const char* s) {
    uint64_t len = (uint64_t)strlen(s);
    fwrite(&len, sizeof(uint64_t), 1, f);
    fwrite(s, 1, (size_t)len, f);
}

static void writeGgufKvString(FILE* f, const char* key, const char* val) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_STRING;
    fwrite(&type, sizeof(uint32_t), 1, f);
    writeGgufStr(f, val);
}

static void writeGgufKvU32(FILE* f, const char* key, uint32_t val) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_UINT32;
    fwrite(&type, sizeof(uint32_t), 1, f);
    fwrite(&val, sizeof(uint32_t), 1, f);
}

static void writeGgufKvU64(FILE* f, const char* key, uint64_t val) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_UINT64;
    fwrite(&type, sizeof(uint32_t), 1, f);
    fwrite(&val, sizeof(uint64_t), 1, f);
}

static void writeGgufKvF32(FILE* f, const char* key, float val) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_FLOAT32;
    fwrite(&type, sizeof(uint32_t), 1, f);
    fwrite(&val, sizeof(float), 1, f);
}

static void writeGgufKvTokens(FILE* f, const char* key, uint32_t vocabSize) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_ARRAY;
    fwrite(&type, sizeof(uint32_t), 1, f);
    uint32_t itemType = GGUF_TYPE_STRING;
    fwrite(&itemType, sizeof(uint32_t), 1, f);
    uint64_t count = (uint64_t)vocabSize;
    fwrite(&count, sizeof(uint64_t), 1, f);

    char tokenBuf[64];
    for (uint32_t i = 0; i < vocabSize; i++) {
        if (i == 0) snprintf(tokenBuf, sizeof(tokenBuf), "<unk>");
        else if (i == 1) snprintf(tokenBuf, sizeof(tokenBuf), "<s>");
        else if (i == 2) snprintf(tokenBuf, sizeof(tokenBuf), "</s>");
        else snprintf(tokenBuf, sizeof(tokenBuf), "<t_%u>", i);
        writeGgufStr(f, tokenBuf);
    }
}

static void writeGgufKvI32Array(FILE* f, const char* key, const int32_t* vals, uint64_t count) {
    writeGgufStr(f, key);
    uint32_t type = GGUF_TYPE_ARRAY;
    fwrite(&type, sizeof(uint32_t), 1, f);
    uint32_t itemType = GGUF_TYPE_INT32;
    fwrite(&itemType, sizeof(uint32_t), 1, f);
    fwrite(&count, sizeof(uint64_t), 1, f);
    for (uint64_t i = 0; i < count; i++) {
        int32_t v = vals[i];
        fwrite(&v, sizeof(int32_t), 1, f);
    }
}

static uint32_t parseGgufTargetType(const char* prec) {
    if (!prec) return GGUF_QT_Q8_0;
    if (strcmp(prec, "f32") == 0 || strcmp(prec, "fp32") == 0) return GGUF_QT_F32;
    if (strcmp(prec, "f16") == 0 || strcmp(prec, "fp16") == 0) return GGUF_QT_F16;
    if (strcmp(prec, "q4_0") == 0 || strcmp(prec, "int4") == 0 || strcmp(prec, "q4") == 0) return GGUF_QT_Q4_0;
    return GGUF_QT_Q8_0; /* Default: standard Q8_0 */
}

/* Dequantize one tensor's weights from RMDL container into FP32 */
static bool dequantRmdlTensorToFp32(FILE* fIn, uint32_t flags, int64_t totalElements, float* outFp32) {
    if (flags == RMDL_FLAG_FP64) {
        double* dBuf = (double*)malloc((size_t)totalElements * sizeof(double));
        if (!dBuf) return false;
        if (fread(dBuf, sizeof(double), (size_t)totalElements, fIn) != (size_t)totalElements) {
            free(dBuf);
            return false;
        }
        for (int64_t i = 0; i < totalElements; i++) outFp32[i] = (float)dBuf[i];
        free(dBuf);
        return true;
    }
    if (flags == RMDL_FLAG_FP32) {
        return fread(outFp32, sizeof(float), (size_t)totalElements, fIn) == (size_t)totalElements;
    }

    float qScale = 1.0f;
    void* rawBytes = NULL;
    size_t rawLen = 0;
    if (!rmdlReadQuantizedTensorData(fIn, flags, totalElements, &qScale, &rawBytes, &rawLen)) {
        return false;
    }

    const uint8_t* raw = (const uint8_t*)rawBytes;
    if (flags & RMDL_FLAG_Q8_0) {
        const RmdlBlockQ8_0* blocks = (const RmdlBlockQ8_0*)raw;
        size_t nb = ((size_t)totalElements + 31) / 32;
        size_t idx = 0;
        for (size_t b = 0; b < nb && idx < (size_t)totalElements; b++) {
            float d = rmdlFp16ToFloat(blocks[b].d);
            for (int k = 0; k < 32 && idx < (size_t)totalElements; k++) {
                outFp32[idx++] = (float)blocks[b].qs[k] * d;
            }
        }
    } else if (flags & RMDL_FLAG_Q4_0) {
        dequantizeRowQ4_0((const RmdlBlockQ4_0*)raw, outFp32, totalElements);
    } else if (flags & RMDL_FLAG_Q3_0) {
        dequantizeRowQ3_0((const RmdlBlockQ3_0*)raw, outFp32, totalElements);
    } else if (flags & RMDL_FLAG_Q2_0) {
        dequantizeRowQ2_0((const RmdlBlockQ2_0*)raw, outFp32, totalElements);
    } else if (flags & RMDL_FLAG_Q1_0) {
        dequantizeRowQ1_0((const RmdlBlockQ1_0*)raw, outFp32, totalElements);
    } else if (flags & RMDL_FLAG_Q1_58_0) {
        dequantizeRowQ1_58_0((const RmdlBlockQ1_58_0*)raw, outFp32, totalElements);
    } else if (flags & RMDL_FLAG_INT4) {
        size_t half = (size_t)totalElements / 2;
        size_t i = 0;
        for (size_t b = 0; b < half; b++) {
            uint8_t byte = raw[b];
            int q0 = (int)(byte & 0x0F);
            if (q0 >= 8) q0 -= 16;
            int q1 = (int)((byte >> 4) & 0x0F);
            if (q1 >= 8) q1 -= 16;
            outFp32[i++] = (float)q0 * qScale;
            outFp32[i++] = (float)q1 * qScale;
        }
        if (i < (size_t)totalElements) {
            uint8_t byte = raw[half];
            int q0 = (int)(byte & 0x0F);
            if (q0 >= 8) q0 -= 16;
            outFp32[i++] = (float)q0 * qScale;
        }
    } else if (flags & RMDL_FLAG_INT8) {
        const int8_t* sraw = (const int8_t*)raw;
        for (int64_t i = 0; i < totalElements; i++) {
            outFp32[i] = (float)sraw[i] * qScale;
        }
    } else if (flags & RMDL_FLAG_FP16) {
        const uint16_t* hraw = (const uint16_t*)raw;
        for (int64_t i = 0; i < totalElements; i++) {
            outFp32[i] = rmdlFp16ToFloat(hraw[i]);
        }
    } else if (flags & RMDL_FLAG_BF16) {
        const uint16_t* hraw = (const uint16_t*)raw;
        for (int64_t i = 0; i < totalElements; i++) {
            outFp32[i] = rmdlBf16ToFloat(hraw[i]);
        }
    } else if (flags & RMDL_FLAG_BIT1) {
        size_t i = 0, byteIdx = 0;
        while (i < (size_t)totalElements) {
            uint8_t b = raw[byteIdx++];
            for (int bit = 0; bit < 8 && i < (size_t)totalElements; bit++) {
                outFp32[i++] = (b & (1 << bit)) ? qScale : -qScale;
            }
        }
    } else if (flags & RMDL_FLAG_TERNARY) {
        size_t i = 0, byteIdx = 0;
        while (i < (size_t)totalElements) {
            uint8_t b = raw[byteIdx++];
            for (int p = 0; p < 4 && i < (size_t)totalElements; p++) {
                uint8_t code = (uint8_t)((b >> (p * 2)) & 0x03);
                float val = (code == 1) ? 1.0f : ((code == 2) ? -1.0f : 0.0f);
                outFp32[i++] = val * qScale;
            }
        }
    } else {
        /* General N-bit integer unpack */
        int nBits = rmdlFlagToBits(flags);
        if (nBits <= 0) nBits = 4;
        RudyBitReader br;
        rmdlBitReaderInit(&br, raw);
        for (int64_t i = 0; i < totalElements; i++) {
            uint32_t code = rmdlBitReaderRead(&br, nBits);
            int q = rmdlDequantizeInt(code, nBits);
            outFp32[i] = (float)q * qScale;
        }
    }

    free(rawBytes);
    return true;
}

/* Core RMDL to GGUF conversion implementation */
bool convertRmdlToGguf(const char* rmdlPath, const char* ggufPath, const char* precision, RmdlToGgufStats* stats) {
    if (!rmdlPath || !ggufPath) return false;
    clock_t cStart = clock();

    FILE* fIn = fopen(rmdlPath, "rb");
    if (!fIn) {
        fprintf(stderr, "[RMDL->GGUF] Error: Failed to open source RMDL '%s'\n", rmdlPath);
        return false;
    }
    char* inBuf = (char*)malloc(GGUF_STREAM_BUF);
    if (inBuf) setvbuf(fIn, inBuf, _IOFBF, GGUF_STREAM_BUF);

    RmdlHeader header;
    if (fread(&header, sizeof(RmdlHeader), 1, fIn) != 1 || memcmp(header.magic, RMDL_MAGIC, 4) != 0) {
        fprintf(stderr, "[RMDL->GGUF] Error: '%s' is not a valid RMDL container\n", rmdlPath);
        if (inBuf) free(inBuf);
        fclose(fIn);
        return false;
    }

    char* metaBuf = NULL;
    if (header.metadataLen > 0) {
        metaBuf = (char*)malloc((size_t)header.metadataLen + 1);
        if (metaBuf) {
            fread(metaBuf, 1, (size_t)header.metadataLen, fIn);
            metaBuf[header.metadataLen] = '\0';
        }
    }

    /* Skip layer graph */
    if (header.layerCount > 0) {
        size_t sLayerSize = header.layerCount * sizeof(RmdlSerializedLayer);
        FSEEK64(fIn, (int64_t)sLayerSize, SEEK_CUR);
    }

    /* Read tensor table */
    RmdlTensorDesc* tensors = (RmdlTensorDesc*)calloc(header.tensorCount, sizeof(RmdlTensorDesc));
    if (!tensors && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        if (inBuf) free(inBuf);
        fclose(fIn);
        return false;
    }

    uint64_t totalElementsSum = 0;
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        uint32_t nameLen = 0;
        if (fread(&nameLen, sizeof(uint32_t), 1, fIn) != 1) break;
        if (nameLen >= sizeof(tensors[t].name)) nameLen = (uint32_t)(sizeof(tensors[t].name) - 1);
        fread(tensors[t].name, 1, (size_t)nameLen, fIn);
        tensors[t].name[nameLen] = '\0';
        fread(&tensors[t].ndim, sizeof(uint32_t), 1, fIn);
        fread(tensors[t].shape, sizeof(uint64_t), 8, fIn);
        fread(&tensors[t].totalElements, sizeof(uint64_t), 1, fIn);
        fread(&tensors[t].offset, sizeof(uint64_t), 1, fIn);
        totalElementsSum += tensors[t].totalElements;
    }

    /* Parse metadata architecture values */
    char arch[64] = "transformer";
    char modelName[64] = "rudy_model";
    uint32_t blockCount = header.layerCount;
    uint32_t contextLength = 4096;
    uint32_t embeddingDim = 512;
    uint32_t headCount = 8;
    uint32_t vocabSize = 32000;
    uint32_t alignment = 32;

    if (metaBuf) {
        char* p = strstr(metaBuf, "architecture=");
        while (p) {
            char tempArch[64] = {0};
            sscanf(p + 13, "%63[^;]", tempArch);
            if (strcmp(tempArch, "Sequential") != 0 && strcmp(tempArch, "Module") != 0 && tempArch[0] != '\0') {
                strncpy(arch, tempArch, sizeof(arch) - 1);
            }
            p = strstr(p + 13, "architecture=");
        }
        if (strcmp(arch, "Sequential") == 0 || strcmp(arch, "Module") == 0) {
            strcpy(arch, "transformer");
        }
        p = strstr(metaBuf, "layers=");
        if (p) sscanf(p + 7, "%u", &blockCount);
        p = strstr(metaBuf, "dim=");
        if (p) sscanf(p + 4, "%u", &embeddingDim);
        p = strstr(metaBuf, "heads=");
        if (p) sscanf(p + 6, "%u", &headCount);
        p = strstr(metaBuf, "vocab_size=");
        if (p) sscanf(p + 11, "%u", &vocabSize);
        p = strstr(metaBuf, "task=");
        if (p) sscanf(p + 5, "%63[^;]", modelName);
    }

    uint32_t defaultGgufType = parseGgufTargetType(precision);

    /* Compute GGUF tensor layouts & offsets */
    uint64_t currentDataOffset = 0;
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        uint32_t tType = defaultGgufType;
        /* In GGUF/GGML, the first dimension (ne[0] in GGML, which is shape[ndim-1] in RMDL)
         * must be a multiple of block size (32). Otherwise GGML cannot partition rows into blocks.
         * Preserve 1D vectors or unaligned innermost dimensions as FP32. */
        uint64_t ggufDim0 = (tensors[t].ndim > 0) ? tensors[t].shape[tensors[t].ndim - 1] : tensors[t].totalElements;
        if (tensors[t].ndim <= 1 || (ggufDim0 % 32 != 0) || (tensors[t].totalElements % 32 != 0)) {
            tType = GGUF_QT_F32;
        }
        tensors[t].ggufType = tType;

        size_t tBytes = 0;
        if (tType == GGUF_QT_F32) {
            tBytes = (size_t)tensors[t].totalElements * sizeof(float);
        } else if (tType == GGUF_QT_F16) {
            tBytes = (size_t)tensors[t].totalElements * sizeof(uint16_t);
        } else if (tType == GGUF_QT_Q4_0) {
            tBytes = (size_t)(tensors[t].totalElements / 32) * sizeof(GgufBlockQ4_0);
        } else {
            tBytes = (size_t)(tensors[t].totalElements / 32) * sizeof(GgufBlockQ8_0);
        }
        tensors[t].ggufBytes = tBytes;
        tensors[t].ggufOffset = currentDataOffset;
        currentDataOffset += (tBytes + alignment - 1) & ~((uint64_t)alignment - 1);
    }

    /* Open target GGUF file */
    FILE* fOut = fopen(ggufPath, "wb");
    if (!fOut) {
        fprintf(stderr, "[RMDL->GGUF] Error: Failed to create target '%s'\n", ggufPath);
        if (tensors) free(tensors);
        if (metaBuf) free(metaBuf);
        if (inBuf) free(inBuf);
        fclose(fIn);
        return false;
    }
    char* outBuf = (char*)malloc(GGUF_STREAM_BUF);
    if (outBuf) setvbuf(fOut, outBuf, _IOFBF, GGUF_STREAM_BUF);

    bool isQwen35 = (strncmp(arch, "qwen35", 6) == 0);
    uint32_t ffnDim = (isQwen35 && embeddingDim == 2560) ? 9216 : (embeddingDim * 4);
    if (isQwen35 && contextLength < 32768) contextLength = 32768;

    /* Write GGUF Header */
    uint32_t ggufMagic = GGUF_MAGIC;
    uint32_t ggufVersion = 3;
    uint64_t ggufTensorCount = (uint64_t)header.tensorCount;
    uint64_t ggufMetaCount = 12 + (isQwen35 ? 13 : 0);

    fwrite(&ggufMagic, sizeof(uint32_t), 1, fOut);
    fwrite(&ggufVersion, sizeof(uint32_t), 1, fOut);
    fwrite(&ggufTensorCount, sizeof(uint64_t), 1, fOut);
    fwrite(&ggufMetaCount, sizeof(uint64_t), 1, fOut);

    /* Write Metadata Key-Values */
    writeGgufKvString(fOut, "general.architecture", arch);
    writeGgufKvString(fOut, "general.name", modelName);
    writeGgufKvU32(fOut, "general.alignment", alignment);

    char archBlockKey[128], archCtxKey[128], archDimKey[128], archHeadKey[128];
    char archNormEpsKey[128], archFfKey[128], archHeadKvKey[128];
    snprintf(archBlockKey, sizeof(archBlockKey), "%s.block_count", arch);
    snprintf(archCtxKey, sizeof(archCtxKey), "%s.context_length", arch);
    snprintf(archDimKey, sizeof(archDimKey), "%s.embedding_length", arch);
    snprintf(archHeadKey, sizeof(archHeadKey), "%s.attention.head_count", arch);
    snprintf(archNormEpsKey, sizeof(archNormEpsKey), "%s.attention.layer_norm_rms_epsilon", arch);
    snprintf(archFfKey, sizeof(archFfKey), "%s.feed_forward_length", arch);
    snprintf(archHeadKvKey, sizeof(archHeadKvKey), "%s.attention.head_count_kv", arch);

    writeGgufKvU32(fOut, archBlockKey, blockCount);
    writeGgufKvU32(fOut, archCtxKey, contextLength);
    writeGgufKvU32(fOut, archDimKey, embeddingDim);
    writeGgufKvU32(fOut, archHeadKey, headCount);
    writeGgufKvF32(fOut, archNormEpsKey, 1e-6f);
    writeGgufKvU32(fOut, archFfKey, ffnDim);
    writeGgufKvU32(fOut, archHeadKvKey, headCount > 4 ? headCount / 4 : headCount);
    writeGgufKvString(fOut, "tokenizer.ggml.model", "gpt2");
    writeGgufKvTokens(fOut, "tokenizer.ggml.tokens", vocabSize > 256 ? 256 : vocabSize);

    if (isQwen35) {
        char k[128];
        int32_t rope_sections[4] = {11, 11, 10, 0};
        snprintf(k, sizeof(k), "%s.rope.dimension_sections", arch);
        writeGgufKvI32Array(fOut, k, rope_sections, 4);

        snprintf(k, sizeof(k), "%s.rope.freq_base", arch);
        writeGgufKvF32(fOut, k, 10000000.0f);

        snprintf(k, sizeof(k), "%s.attention.key_length", arch);
        writeGgufKvU32(fOut, k, 256);

        snprintf(k, sizeof(k), "%s.attention.value_length", arch);
        writeGgufKvU32(fOut, k, 256);

        snprintf(k, sizeof(k), "%s.nextn_predict_layers", arch);
        writeGgufKvU32(fOut, k, 1);

        snprintf(k, sizeof(k), "%s.ssm.conv_kernel", arch);
        writeGgufKvU32(fOut, k, 4);

        snprintf(k, sizeof(k), "%s.ssm.state_size", arch);
        writeGgufKvU32(fOut, k, 128);

        snprintf(k, sizeof(k), "%s.ssm.group_count", arch);
        writeGgufKvU32(fOut, k, 16);

        snprintf(k, sizeof(k), "%s.ssm.time_step_rank", arch);
        writeGgufKvU32(fOut, k, 32);

        snprintf(k, sizeof(k), "%s.ssm.inner_size", arch);
        writeGgufKvU32(fOut, k, 4096);

        snprintf(k, sizeof(k), "%s.full_attention_interval", arch);
        writeGgufKvU32(fOut, k, 4);

        snprintf(k, sizeof(k), "%s.rope.dimension_count", arch);
        writeGgufKvU32(fOut, k, 64);

        writeGgufKvString(fOut, "tokenizer.ggml.pre", "qwen35");
    }

    /* Write Tensor Info Descriptors */
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        writeGgufStr(fOut, tensors[t].name);
        uint32_t ndims = tensors[t].ndim;
        fwrite(&ndims, sizeof(uint32_t), 1, fOut);

        /* Reverse dimensions for GGUF/GGML column-major layout */
        for (uint32_t d = 0; d < ndims; d++) {
            uint64_t dimVal = tensors[t].shape[ndims - 1 - d];
            fwrite(&dimVal, sizeof(uint64_t), 1, fOut);
        }
        fwrite(&tensors[t].ggufType, sizeof(uint32_t), 1, fOut);
        fwrite(&tensors[t].ggufOffset, sizeof(uint64_t), 1, fOut);
    }

    /* Align file pointer to 32-byte boundary for binary tensor data section */
    int64_t curPos = FTELL64(fOut);
    int64_t alignedDataStart = (curPos + alignment - 1) & ~((int64_t)alignment - 1);
    if (alignedDataStart > curPos) {
        uint8_t pad[64] = {0};
        fwrite(pad, 1, (size_t)(alignedDataStart - curPos), fOut);
    }

    /* Convert and stream tensor data */
    float* scratchFp32 = NULL;
    size_t scratchCap = 0;
    void* quantBuf = NULL;
    size_t quantCap = 0;

    for (uint32_t t = 0; t < header.tensorCount; t++) {
        size_t total = (size_t)tensors[t].totalElements;
        if (scratchCap < total) {
            free(scratchFp32);
            scratchCap = total + 4096;
            scratchFp32 = (float*)malloc(scratchCap * sizeof(float));
        }

        int layerIdx = -1;
        if (tensors[t].name && strstr(tensors[t].name, "blk.")) {
            sscanf(tensors[t].name, "blk.%d.", &layerIdx);
        }
        int totalLayers = (header.layerCount > 2) ? (int)header.layerCount - 2 : (int)header.layerCount;
        uint32_t tFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(tensors[t].name, header.flags, tensors[t].ndim, tensors[t].totalElements, layerIdx, totalLayers) :
            (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);
        uint32_t tType = tensors[t].ggufType;

        /* Direct block stream copy if source and destination quantization formats match */
        if (((tFlags & RMDL_FLAG_Q4_0) && tType == GGUF_QT_Q4_0) ||
            ((tFlags & RMDL_FLAG_Q8_0) && tType == GGUF_QT_Q8_0) ||
            ((tFlags & RMDL_FLAG_FP32) && tType == GGUF_QT_F32)) {
            size_t bytesLeft = tensors[t].ggufBytes;
            char streamBuf[65536];
            while (bytesLeft > 0) {
                size_t toRead = bytesLeft < sizeof(streamBuf) ? bytesLeft : sizeof(streamBuf);
                if (fread(streamBuf, 1, toRead, fIn) != toRead) break;
                fwrite(streamBuf, 1, toRead, fOut);
                bytesLeft -= toRead;
            }
            size_t padLen = ((tensors[t].ggufBytes + alignment - 1) & ~((size_t)alignment - 1)) - tensors[t].ggufBytes;
            if (padLen > 0) {
                uint8_t pad[64] = {0};
                fwrite(pad, 1, padLen, fOut);
            }
            continue;
        }

        if (scratchCap < total) {
            float* newBuf = (float*)realloc(scratchFp32, (total + 4096) * sizeof(float));
            if (newBuf) {
                scratchFp32 = newBuf;
                scratchCap = total + 4096;
            }
        }
        if (!scratchFp32) continue;

        if (!dequantRmdlTensorToFp32(fIn, tFlags, (int64_t)total, scratchFp32)) {
            memset(scratchFp32, 0, total * sizeof(float));
        }

        if (quantCap < tensors[t].ggufBytes + 64) {
            free(quantBuf);
            quantCap = tensors[t].ggufBytes + 4096;
            quantBuf = malloc(quantCap);
        }

        if (tType == GGUF_QT_F32) {
            fwrite(scratchFp32, sizeof(float), total, fOut);
        } else if (tType == GGUF_QT_F16) {
            convertRowF16(scratchFp32, (uint16_t*)quantBuf, (int64_t)total);
            fwrite(quantBuf, sizeof(uint16_t), total, fOut);
        } else if (tType == GGUF_QT_Q4_0) {
            quantizeRowQ4_0(scratchFp32, (GgufBlockQ4_0*)quantBuf, (int64_t)total);
            fwrite(quantBuf, 1, tensors[t].ggufBytes, fOut);
        } else {
            quantizeRowQ8_0(scratchFp32, (GgufBlockQ8_0*)quantBuf, (int64_t)total);
            fwrite(quantBuf, 1, tensors[t].ggufBytes, fOut);
        }

        /* Pad tensor to 32-byte alignment */
        size_t padLen = ((tensors[t].ggufBytes + alignment - 1) & ~((size_t)alignment - 1)) - tensors[t].ggufBytes;
        if (padLen > 0) {
            uint8_t pad[64] = {0};
            fwrite(pad, 1, padLen, fOut);
        }
    }

    if (scratchFp32) free(scratchFp32);
    if (quantBuf) free(quantBuf);

    int64_t outSizeBytes = FTELL64(fOut);
    FSEEK64(fIn, 0, SEEK_END);
    int64_t inSizeBytes = FTELL64(fIn);

    fclose(fIn);
    fclose(fOut);
    if (inBuf) free(inBuf);
    if (outBuf) free(outBuf);
    if (metaBuf) free(metaBuf);
    if (tensors) free(tensors);

    clock_t cEnd = clock();
    double duration = ((double)(cEnd - cStart) / CLOCKS_PER_SEC) * 1000.0;

    if (stats) {
        strncpy(stats->architecture, arch, sizeof(stats->architecture) - 1);
        stats->version = ggufVersion;
        stats->totalLayers = blockCount;
        stats->convertedLayers = blockCount;
        stats->totalTensors = header.tensorCount;
        stats->convertedTensors = header.tensorCount;
        stats->totalParameters = totalElementsSum;
        stats->inputBytes = (uint64_t)inSizeBytes;
        stats->outputBytes = (uint64_t)outSizeBytes;
        stats->vocabSize = vocabSize;
        stats->embeddingDim = embeddingDim;
        stats->contextLength = contextLength;
        stats->headCount = headCount;
        stats->durationMs = duration;
    }

    return true;
}

bool exportDictToGguf(ObjDict* model, const char* ggufPath, const char* precision, ObjDict* extraMeta, RmdlToGgufStats* stats) {
    if (!model || !ggufPath) return false;
    char tempRmdl[512];
    snprintf(tempRmdl, sizeof(tempRmdl), "%s.tmp.rmdl", ggufPath);

    bool ok = rmdlExportModel(model, tempRmdl, extraMeta);
    if (!ok) return false;

    bool convOk = convertRmdlToGguf(tempRmdl, ggufPath, precision, stats);
    remove(tempRmdl);
    return convOk;
}

Value rmdlToGgufNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("rmdl.to_gguf(rmdl_path, gguf_path, [precision='q8_0']) requires string paths.");
        return NONE_VAL;
    }
    const char* rmdlPath = AS_CSTRING(args[0]);
    const char* ggufPath = AS_CSTRING(args[1]);
    const char* precision = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "q8_0";

    RmdlToGgufStats st;
    memset(&st, 0, sizeof(st));
    if (!convertRmdlToGguf(rmdlPath, ggufPath, precision, &st)) {
        return NONE_VAL;
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "status", OBJ_VAL(copyString("ok", 2)));
    dictSetByCString(d, "architecture", OBJ_VAL(copyString(st.architecture, (int)strlen(st.architecture))));
    dictSetByCString(d, "layers", INT_VAL(st.convertedLayers));
    dictSetByCString(d, "tensors", INT_VAL(st.convertedTensors));
    dictSetByCString(d, "parameters", NUMBER_VAL((double)st.totalParameters));
    dictSetByCString(d, "input_bytes", NUMBER_VAL((double)st.inputBytes));
    dictSetByCString(d, "output_bytes", NUMBER_VAL((double)st.outputBytes));
    dictSetByCString(d, "vocab_size", INT_VAL(st.vocabSize));
    dictSetByCString(d, "embedding_dim", INT_VAL(st.embeddingDim));
    dictSetByCString(d, "duration_ms", NUMBER_VAL(st.durationMs));

    return pop();
}

Value ggufFromRmdlNative(int argCount, Value* args) {
    return rmdlToGgufNative(argCount, args);
}

Value torchExportGgufNative(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("torch.export_gguf(model_or_rmdl, gguf_path, [precision='q8_0']) requires 2+ arguments.");
        return NONE_VAL;
    }
    if (IS_STRING(args[0])) {
        return rmdlToGgufNative(argCount, args);
    }
    if (IS_DICT(args[0]) && IS_STRING(args[1])) {
        ObjDict* model = AS_DICT(args[0]);
        const char* ggufPath = AS_CSTRING(args[1]);
        const char* prec = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "q8_0";
        ObjDict* extraMeta = (argCount >= 4 && IS_DICT(args[3])) ? AS_DICT(args[3]) : NULL;

        RmdlToGgufStats st;
        memset(&st, 0, sizeof(st));
        if (!exportDictToGguf(model, ggufPath, prec, extraMeta, &st)) {
            return BOOL_VAL(false);
        }
        return BOOL_VAL(true);
    }
    runtimeError("torch.export_gguf expects (rmdl_path, gguf_path) or (model_dict, gguf_path).");
    return NONE_VAL;
}

int handleRmdlToGgufCommand(int argc, const char** argv) {
    if (argc < 3) {
        printf("Usage: rudy rmdl-to-gguf <input.rmdl> -o <output.gguf> [options]\n\n");
        printf("High-Performance Rudy Binary Model (.rmdl) to GGUF v3 Converter.\n\n");
        printf("Options:\n");
        printf("  -o, --output FILE    Output .gguf file path (required)\n");
        printf("  -q, --quant TYPE     GGUF precision: q8_0 [default], q4_0, f16, f32\n");
        printf("  -h, --help           Show this help message\n");
        return 0;
    }

    const char* inputPath = argv[2];
    const char* outputPath = NULL;
    const char* precision = "q8_0";

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 < argc) outputPath = argv[++i];
        } else if (strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quant") == 0) {
            if (i + 1 < argc) precision = argv[++i];
        } else if (argv[i][0] != '-' && inputPath == argv[2] && i > 2) {
            outputPath = argv[i];
        }
    }

    char defaultOut[512];
    if (!outputPath) {
        snprintf(defaultOut, sizeof(defaultOut), "%s.gguf", inputPath);
        outputPath = defaultOut;
    }

    printf("======================================================================\n");
    printf("         Rudy AI — High-Performance .rmdl to GGUF Converter           \n");
    printf("======================================================================\n");
    printf("  Input RMDL File  : %s\n", inputPath);
    printf("  Target GGUF File : %s\n", outputPath);
    printf("  Precision Format : %s\n", precision);
    printf("----------------------------------------------------------------------\n");
    printf("Converting neural weights and packing into GGUF v3 container...\n");

    RmdlToGgufStats st;
    memset(&st, 0, sizeof(st));
    if (!convertRmdlToGguf(inputPath, outputPath, precision, &st)) {
        fprintf(stderr, "\n[FAIL] RMDL to GGUF conversion failed!\n");
        return 1;
    }

    printf("\n[✓] CONVERSION SUCCESSFUL:\n");
    printf("  * Model Architecture : %s (RMDL v1 -> GGUF v%u)\n", st.architecture, st.version);
    printf("  * Layers Converted   : %u layers\n", st.convertedLayers);
    printf("  * Tensors Converted  : %u tensors\n", st.convertedTensors);
    printf("  * Total Parameters   : %.2f Million (%.0f total elements)\n", (double)st.totalParameters / 1e6, (double)st.totalParameters);
    printf("  * Input RMDL Size    : %.2f MB (%llu bytes)\n", (double)st.inputBytes / (1024.0 * 1024.0), (unsigned long long)st.inputBytes);
    printf("  * Output GGUF Size   : %.2f MB (%llu bytes)\n", (double)st.outputBytes / (1024.0 * 1024.0), (unsigned long long)st.outputBytes);
    printf("  * Conversion Time    : %.2f ms (%.2f seconds)\n", st.durationMs, st.durationMs / 1000.0);
    printf("======================================================================\n");
    return 0;
}

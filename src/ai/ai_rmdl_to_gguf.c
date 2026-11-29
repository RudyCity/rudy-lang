#include "rudy/ai/ai_rmdl_to_gguf.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/ai_gguf_metadata.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/gguf_dequant.h"
#include "rudy/core/memory.h"
#include "rudy/core/tempfile.h"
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
    return convertRmdlToGgufEx(rmdlPath, ggufPath, precision, NULL, 1.0f, stats);
}

bool convertRmdlToGgufEx(const char* rmdlPath, const char* ggufPath, const char* precision, const char* loraPath, float loraScale, RmdlToGgufStats* stats) {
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
    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */
    if (header.version > RMDL_VERSION) {
        fprintf(stderr, "[RMDL->GGUF] Error: '%s' is RMDL v%u; this build supports v%d (refusing future version)\n",
                rmdlPath, header.version, RMDL_VERSION);
        if (inBuf) free(inBuf);
        fclose(fIn);
        return false;
    }

    char* metaBuf = NULL;
    if (header.metadataLen > 0) {
        metaBuf = (char*)malloc((size_t)header.metadataLen + 1);
        if (metaBuf) {
            size_t metaGot = fread(metaBuf, 1, (size_t)header.metadataLen, fIn);
            metaBuf[metaGot] = '\0';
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
        if (fread(tensors[t].name, 1, (size_t)nameLen, fIn) != (size_t)nameLen) break;
        tensors[t].name[nameLen] = '\0';
        if (fread(&tensors[t].ndim, sizeof(uint32_t), 1, fIn) != 1) break;
        if (fread(tensors[t].shape, sizeof(uint64_t), 8, fIn) != 8) break;
        if (fread(&tensors[t].totalElements, sizeof(uint64_t), 1, fIn) != 1) break;
        if (fread(&tensors[t].offset, sizeof(uint64_t), 1, fIn) != 1) break;
        totalElementsSum += tensors[t].totalElements;
    }

    /* Parse metadata architecture values */
    char arch[64] = "transformer";
    char modelName[64] = "rudy_model";
    uint32_t blockCount = header.layerCount;
    uint32_t contextLength = 4096;
    uint32_t embeddingDim = 512;
    uint32_t headCount = 8;
    uint32_t kvHeads = 0;
    uint32_t headDim = 0;
    uint32_t ropeDim = 0;
    float ropeTheta = 10000.0f;
    uint32_t ffnDim = 0;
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
        p = strstr(metaBuf, "kv_heads=");
        if (p) sscanf(p + 9, "%u", &kvHeads);
        p = strstr(metaBuf, "head_dim=");
        if (p) sscanf(p + 9, "%u", &headDim);
        p = strstr(metaBuf, "rope_dim=");
        if (p) sscanf(p + 9, "%u", &ropeDim);
        p = strstr(metaBuf, "rope_theta=");
        if (p) sscanf(p + 11, "%f", &ropeTheta);
        p = strstr(metaBuf, "intermediate_dim=");
        if (p) sscanf(p + 17, "%u", &ffnDim);
        p = strstr(metaBuf, "context_length=");
        if (p) sscanf(p + 15, "%u", &contextLength);
        p = strstr(metaBuf, "vocab_size=");
        if (p) sscanf(p + 11, "%u", &vocabSize);
        p = strstr(metaBuf, "task=");
        if (p) sscanf(p + 5, "%63[^;]", modelName);
    }

    if (kvHeads == 0) kvHeads = headCount > 4 ? headCount / 4 : headCount;
    if (headDim == 0 && headCount > 0) headDim = embeddingDim / headCount;
    if (ropeDim == 0) ropeDim = headDim;

    uint32_t defaultGgufType = parseGgufTargetType(precision);

    /* Compute GGUF tensor layouts & offsets */
    uint64_t currentDataOffset = 0;
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        uint32_t tType = defaultGgufType;
        /* In GGUF/GGML, the first dimension (ne[0] in GGML, which is shape[0] in RMDL)
         * must be a multiple of block size (32). Otherwise GGML cannot partition rows into blocks.
         * Preserve 1D vectors or unaligned innermost dimensions as FP32. */
        uint64_t ggufDim0 = (tensors[t].ndim > 0) ? tensors[t].shape[0] : tensors[t].totalElements;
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
    FILE* fOut = rudyOpenReservedForWrite(ggufPath);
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
    if (ffnDim == 0) ffnDim = (isQwen35 && embeddingDim == 2560) ? 9216 : (embeddingDim * 4);
    if (isQwen35 && contextLength < 32768) contextLength = 32768;

    /* Check for companion GGUF file to preserve complete vocabulary, merges & architecture config */
    char compPath[1024] = {0};
    bool hasCompanion = findCompanionGgufPath(rmdlPath, metaBuf, ggufPath, compPath, sizeof(compPath));
    FILE* fComp = hasCompanion ? fopen(compPath, "rb") : NULL;
    uint32_t cMagic = 0, cVersion = 0;
    uint64_t cTensorCount = 0, cMetaCount = 0;
    if (fComp) {
        if (fread(&cMagic, sizeof(uint32_t), 1, fComp) != 1 || cMagic != GGUF_MAGIC ||
            fread(&cVersion, sizeof(uint32_t), 1, fComp) != 1 ||
            fread(&cTensorCount, sizeof(uint64_t), 1, fComp) != 1 ||
            fread(&cMetaCount, sizeof(uint64_t), 1, fComp) != 1) {
            fclose(fComp);
            fComp = NULL;
            hasCompanion = false;
        }
    }

    uint32_t ggufMagic = GGUF_MAGIC;
    uint32_t ggufVersion = 3;
    uint64_t ggufTensorCount = (uint64_t)header.tensorCount;

    if (fComp && hasCompanion) {
        printf("[RMDL->GGUF] Preserving full metadata & tokenizer merges from companion: %s\n", compPath);
        uint64_t ggufMetaCount = cMetaCount;
        fwrite(&ggufMagic, sizeof(uint32_t), 1, fOut);
        fwrite(&ggufVersion, sizeof(uint32_t), 1, fOut);
        fwrite(&ggufTensorCount, sizeof(uint64_t), 1, fOut);
        fwrite(&ggufMetaCount, sizeof(uint64_t), 1, fOut);

        cloneCompanionMetadata(fComp, fOut, blockCount, alignment, cMetaCount);
        fclose(fComp);
    } else {
        printf("[RMDL->GGUF] Generating standalone metadata & vocabulary table...\n");
        RmdlVocab* vocab = rmdlVocabLoad(rmdlPath);
        uint64_t ggufMetaCount = 25 + (isQwen35 ? 8 : 0);
        fwrite(&ggufMagic, sizeof(uint32_t), 1, fOut);
        fwrite(&ggufVersion, sizeof(uint32_t), 1, fOut);
        fwrite(&ggufTensorCount, sizeof(uint64_t), 1, fOut);
        fwrite(&ggufMetaCount, sizeof(uint64_t), 1, fOut);

        writeStandaloneGgufMetadata(fOut, arch, modelName, blockCount, contextLength,
                                    embeddingDim, headCount, kvHeads, headDim, ropeDim,
                                    ropeTheta, ffnDim, vocabSize, alignment, vocab, isQwen35);
        if (vocab) rmdlVocabFree(vocab);
    }

    /* Write Tensor Info Descriptors */
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        writeGgufStr(fOut, tensors[t].name);
        uint32_t ndims = tensors[t].ndim;
        fwrite(&ndims, sizeof(uint32_t), 1, fOut);

        /* Write dimensions in native GGUF/GGML column-major layout */
        for (uint32_t d = 0; d < ndims; d++) {
            uint64_t dimVal = tensors[t].shape[d];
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

    /* Load optional LoRA adapter */
    RmdlLoraAdapter* lora = (loraPath && loraPath[0]) ? rmdlLoraLoad(loraPath) : NULL;
    if (loraPath && loraPath[0] && !lora) {
        fprintf(stderr, "[RMDL->GGUF] Warning: Failed to load LoRA adapter '%s', continuing without LoRA.\n", loraPath);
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
        if (strstr(tensors[t].name, "blk.")) {
            sscanf(tensors[t].name, "blk.%d.", &layerIdx);
        }
        int totalLayers = (header.layerCount > 2) ? (int)header.layerCount - 2 : (int)header.layerCount;
        uint32_t tFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(tensors[t].name, header.flags, tensors[t].ndim, tensors[t].totalElements, layerIdx, totalLayers) :
            (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);
        uint32_t tType = tensors[t].ggufType;

        /* Direct block stream copy if source and destination quantization formats match (and no LoRA is fusing) */
        if (!lora && (((tFlags & RMDL_FLAG_Q4_0) && tType == GGUF_QT_Q4_0) ||
            ((tFlags & RMDL_FLAG_Q8_0) && tType == GGUF_QT_Q8_0) ||
            ((tFlags & RMDL_FLAG_FP32) && tType == GGUF_QT_F32))) {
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

        /* On-the-fly LoRA fusion into base weights */
        if (lora && tensors[t].ndim == 2) {
            rmdlLoraFuseTensor(scratchFp32, (int)tensors[t].shape[0], (int)tensors[t].shape[1], tensors[t].name, lora, loraScale);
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
    if (lora) rmdlLoraFree(lora);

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
        runtimeError("rmdl.to_gguf(rmdl_path, gguf_path, [options_or_precision='q8_0']) requires string paths.");
        return NONE_VAL;
    }
    const char* rmdlPath = AS_CSTRING(args[0]);
    const char* ggufPath = AS_CSTRING(args[1]);
    const char* precision = "q8_0";
    const char* loraPath = NULL;
    float loraScale = 1.0f;

    if (argCount >= 3) {
        if (IS_STRING(args[2])) {
            precision = AS_CSTRING(args[2]);
            if (argCount >= 4 && IS_STRING(args[3])) loraPath = AS_CSTRING(args[3]);
            if (argCount >= 5 && (IS_NUMBER(args[4]) || IS_INT(args[4]))) loraScale = (float)AS_NUMBER(args[4]);
        } else if (IS_DICT(args[2])) {
            ObjDict* opt = AS_DICT(args[2]);
            Value val;
            if (dictGetByCString(opt, "precision", &val) && IS_STRING(val)) precision = AS_CSTRING(val);
            if (dictGetByCString(opt, "lora", &val) && IS_STRING(val)) loraPath = AS_CSTRING(val);
            if (dictGetByCString(opt, "lora_scale", &val) && (IS_NUMBER(val) || IS_INT(val))) loraScale = (float)AS_NUMBER(val);
        }
    }

    RmdlToGgufStats st;
    memset(&st, 0, sizeof(st));
    if (!convertRmdlToGgufEx(rmdlPath, ggufPath, precision, loraPath, loraScale, &st)) {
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
    dictSetByCString(d, "lora_fused", BOOL_VAL(loraPath != NULL));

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
    if (argc < 3 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) {
        printf("Usage: rudy rmdl-to-gguf <input.rmdl> -o <output.gguf> [options]\n\n");
        printf("High-Performance Rudy Binary Model (.rmdl) to GGUF v3 Converter.\n\n");
        printf("Options:\n");
        printf("  -o, --output FILE           Output .gguf file path (required)\n");
        printf("  -q, --quant TYPE            GGUF precision: q8_0 [default], q4_0, f16, f32\n");
        printf("  --lora <adapter.lora>       Fuse LoRA adapter weights directly on the fly\n");
        printf("  --lora-scale <float>        Scaling multiplier for LoRA delta (default: 1.0)\n");
        printf("  -h, --help                  Show this help message\n");
        return 0;
    }

    const char* inputPath = argv[2];
    const char* outputPath = NULL;
    const char* precision = "q8_0";
    const char* loraPath = NULL;
    float loraScale = 1.0f;

    /* NOTE: argv[2] is ALWAYS the input path, so scanning starts at i = 3.
     * Starting at i = 2 previously turned the input path into the default
     * output path and destroyed the source RMDL model. */
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 < argc) outputPath = argv[++i];
        } else if (strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quant") == 0) {
            if (i + 1 < argc) precision = argv[++i];
        } else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) {
            loraPath = argv[++i];
        } else if (strcmp(argv[i], "--lora-scale") == 0 && i + 1 < argc) {
            loraScale = (float)atof(argv[++i]);
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "[WARN] Unrecognized option '%s' ignored. Run 'rudy rmdl-to-gguf --help' for valid flags.\n", argv[i]);
        } else if (outputPath == NULL) {
            /* Guard: a bare number is almost certainly a swallowed flag value
             * (e.g. "--unknown 4"), never an intended output path. */
            bool numericOnly = true;
            for (const char* p = argv[i]; *p; p++) {
                if (*p < '0' || *p > '9') { numericOnly = false; break; }
            }
            if (numericOnly) {
                fprintf(stderr, "[WARN] Refusing numeric-only argument '%s' as output path; use -o <file.gguf>.\n", argv[i]);
            } else {
                outputPath = argv[i];
            }
        } else {
            fprintf(stderr, "[WARN] Unexpected argument '%s' ignored (output already set to '%s').\n", argv[i], outputPath);
        }
    }

    char defaultOut[512];
    if (!outputPath) {
        snprintf(defaultOut, sizeof(defaultOut), "%s.gguf", inputPath);
        outputPath = defaultOut;
    }

    /* Data-loss guard: never write the converted model over its own source. */
    if (strcmp(inputPath, outputPath) == 0) {
        fprintf(stderr, "[ERROR] Refusing to overwrite the input RMDL '%s'. Pass a distinct output path via -o <file.gguf>.\n", inputPath);
        return 1;
    }

    printf("======================================================================\n");
    printf("         Rudy AI — High-Performance .rmdl to GGUF Converter           \n");
    printf("======================================================================\n");
    printf("  Input RMDL File  : %s\n", inputPath);
    printf("  Target GGUF File : %s\n", outputPath);
    printf("  Precision Format : %s\n", precision);
    if (loraPath) {
        printf("  LoRA Adapter     : %s (scale: %.2f)\n", loraPath, loraScale);
    }
    printf("----------------------------------------------------------------------\n");
    printf("Converting neural weights and packing into GGUF v3 container...\n");

    RmdlToGgufStats st;
    memset(&st, 0, sizeof(st));
    if (!convertRmdlToGgufEx(inputPath, outputPath, precision, loraPath, loraScale, &st)) {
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
    if (loraPath) {
        printf("  * LoRA Fusion        : In-place fused %s\n", loraPath);
    }
    printf("======================================================================\n");
    return 0;
}

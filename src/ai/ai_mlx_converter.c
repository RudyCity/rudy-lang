#include "rudy/ai/ai_mlx_converter.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <ctype.h>

#ifdef _WIN32
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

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
} MlxSerializedLayer;

typedef struct {
    char name[128];
    char dtype[16];
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t totalElements;
    uint64_t dataOffsetStart;
    uint64_t dataOffsetEnd;
    int companionScalesIdx;
    int companionBiasesIdx;
    bool isCompanion;
    bool isMlxQuantized;
    uint32_t rmdlCols;
    uint32_t rmdlRows;
} MlxTensorEntry;

static uint32_t adler32Checksum(const void* data, size_t len) {
    const uint8_t* bytes = (const uint8_t*)data;
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < len; i++) {
        a = (a + bytes[i]) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

static inline float decodeHalfOrFloat(const void* ptr, const char* dtype, size_t idx) {
    if (strcmp(dtype, "F16") == 0) {
        return rmdlFp16ToFloat(((const uint16_t*)ptr)[idx]);
    } else if (strcmp(dtype, "BF16") == 0) {
        return rmdlBf16ToFloat(((const uint16_t*)ptr)[idx]);
    } else if (strcmp(dtype, "F32") == 0) {
        return ((const float*)ptr)[idx];
    }
    return 0.0f;
}

// Simple fast JSON scanner for SafeTensors header and config.json
static const char* skipWs(const char* s, const char* end) {
    while (s < end && ((unsigned char)*s <= ' ' || *s == ',')) s++;
    return s;
}

static bool parseJsonStringVal(const char** p, const char* end, char* out, size_t maxLen) {
    const char* s = skipWs(*p, end);
    if (s >= end || *s != '"') return false;
    s++;
    size_t i = 0;
    while (s < end && *s != '"') {
        if (*s == '\\' && s + 1 < end) s++;
        if (i + 1 < maxLen) out[i++] = *s;
        s++;
    }
    out[i] = '\0';
    if (s < end && *s == '"') s++;
    *p = s;
    return true;
}

static bool parseJsonIntVal(const char** p, const char* end, int64_t* out) {
    const char* s = skipWs(*p, end);
    if (s >= end) return false;
    bool neg = false;
    if (*s == '-') { neg = true; s++; }
    if (!isdigit((unsigned char)*s)) return false;
    int64_t v = 0;
    while (s < end && isdigit((unsigned char)*s)) {
        v = v * 10 + (*s - '0');
        s++;
    }
    *out = neg ? -v : v;
    *p = s;
    return true;
}

static void parseConfigJson(const char* json, size_t len, char* arch, uint32_t* layers,
                            uint32_t* dim, uint32_t* heads, uint32_t* vocab,
                            int* quantBits, int* groupSize) {
    if (!json || len == 0) return;
    const char* p = json;
    const char* end = json + len;

    while (p < end) {
        const char* keyStart = strstr(p, "\"");
        if (!keyStart || keyStart >= end) break;
        p = keyStart;
        char key[64];
        if (!parseJsonStringVal(&p, end, key, sizeof(key))) break;
        p = skipWs(p, end);
        if (p < end && *p == ':') p++;
        p = skipWs(p, end);

        if (strcmp(key, "architectures") == 0 && *p == '[') {
            p++;
            char a[64];
            if (parseJsonStringVal(&p, end, a, sizeof(a))) {
                if (strstr(a, "Llama") || strstr(a, "llama")) strcpy(arch, "llama");
                else if (strstr(a, "Qwen2") || strstr(a, "qwen2")) strcpy(arch, "qwen2");
                else if (strstr(a, "Mistral") || strstr(a, "mistral")) strcpy(arch, "mistral");
                else if (strstr(a, "Phi") || strstr(a, "phi")) strcpy(arch, "phi");
                else if (strstr(a, "Gemma") || strstr(a, "gemma")) strcpy(arch, "gemma");
                else strncpy(arch, a, 63);
            }
        } else if (strcmp(key, "num_hidden_layers") == 0 || strcmp(key, "n_layer") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0) *layers = (uint32_t)val;
        } else if (strcmp(key, "hidden_size") == 0 || strcmp(key, "d_model") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0) *dim = (uint32_t)val;
        } else if (strcmp(key, "num_attention_heads") == 0 || strcmp(key, "n_head") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0) *heads = (uint32_t)val;
        } else if (strcmp(key, "vocab_size") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0) *vocab = (uint32_t)val;
        } else if (strcmp(key, "bits") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0) *quantBits = (int)val;
        } else if (strcmp(key, "group_size") == 0) {
            int64_t val = 0;
            if (parseJsonIntVal(&p, end, &val) && val > 0) *groupSize = (int)val;
        } else {
            p++;
        }
    }
}

static int parseSafeTensorsHeader(const char* json, size_t len, MlxTensorEntry* tensors, int maxTensors) {
    if (!json || len == 0 || !tensors) return 0;
    const char* p = json;
    const char* end = json + len;
    int count = 0;

    p = skipWs(p, end);
    if (p < end && *p == '{') p++;

    while (p < end && count < maxTensors) {
        p = skipWs(p, end);
        if (p >= end || *p == '}') break;

        char tensorName[128];
        if (!parseJsonStringVal(&p, end, tensorName, sizeof(tensorName))) {
            p++;
            continue;
        }

        p = skipWs(p, end);
        if (p < end && *p == ':') p++;
        p = skipWs(p, end);

        if (strcmp(tensorName, "__metadata__") == 0) {
            int depth = 0;
            while (p < end) {
                if (*p == '{') depth++;
                else if (*p == '}') {
                    depth--;
                    if (depth <= 0) { p++; break; }
                }
                p++;
            }
            continue;
        }

        if (p >= end || *p != '{') break;
        p++; // enter tensor object

        MlxTensorEntry* t = &tensors[count];
        memset(t, 0, sizeof(MlxTensorEntry));
        strncpy(t->name, tensorName, sizeof(t->name) - 1);
        t->companionScalesIdx = -1;
        t->companionBiasesIdx = -1;

        while (p < end && *p != '}') {
            p = skipWs(p, end);
            char prop[32];
            if (!parseJsonStringVal(&p, end, prop, sizeof(prop))) { p++; continue; }
            p = skipWs(p, end);
            if (p < end && *p == ':') p++;
            p = skipWs(p, end);

            if (strcmp(prop, "dtype") == 0) {
                parseJsonStringVal(&p, end, t->dtype, sizeof(t->dtype));
            } else if (strcmp(prop, "shape") == 0 && *p == '[') {
                p++;
                t->ndim = 0;
                uint64_t total = 1;
                while (p < end && *p != ']') {
                    int64_t dimVal = 0;
                    if (parseJsonIntVal(&p, end, &dimVal)) {
                        if (t->ndim < 8) t->shape[t->ndim++] = (uint64_t)dimVal;
                        total *= (uint64_t)dimVal;
                    }
                    p = skipWs(p, end);
                }
                if (p < end && *p == ']') p++;
                t->totalElements = total;
            } else if (strcmp(prop, "data_offsets") == 0 && *p == '[') {
                p++;
                int64_t oStart = 0, oEnd = 0;
                parseJsonIntVal(&p, end, &oStart);
                p = skipWs(p, end);
                parseJsonIntVal(&p, end, &oEnd);
                p = skipWs(p, end);
                if (p < end && *p == ']') p++;
                t->dataOffsetStart = (uint64_t)oStart;
                t->dataOffsetEnd = (uint64_t)oEnd;
            } else {
                while (p < end && *p != ',' && *p != '}') p++;
            }
        }
        if (p < end && *p == '}') p++;
        count++;
    }
    return count;
}

static bool resolveInputPaths(const char* inPath, char* outSafePath, size_t outSafeLen,
                             char* outConfigPath, size_t outConfigLen) {
    outSafePath[0] = '\0';
    outConfigPath[0] = '\0';

    FILE* fDirect = fopen(inPath, "rb");
    if (fDirect) {
        fclose(fDirect);
        strncpy(outSafePath, inPath, outSafeLen - 1);
        char dirBuf[512];
        strncpy(dirBuf, inPath, sizeof(dirBuf) - 1);
        char* lastSlash = strrchr(dirBuf, '/');
        if (!lastSlash) lastSlash = strrchr(dirBuf, '\\');
        if (lastSlash) {
            *lastSlash = '\0';
            snprintf(outConfigPath, outConfigLen, "%s/config.json", dirBuf);
        } else {
            snprintf(outConfigPath, outConfigLen, "config.json");
        }
        return true;
    }

    snprintf(outSafePath, outSafeLen, "%s/model.safetensors", inPath);
    FILE* fCheck = fopen(outSafePath, "rb");
    if (fCheck) {
        fclose(fCheck);
        snprintf(outConfigPath, outConfigLen, "%s/config.json", inPath);
        return true;
    }
    return false;
}

bool convertMlxToRmdl(const char* inputPath, const char* rmdlPath, const char* precision, int maxLayers, MlxConvertStats* stats) {
    if (!inputPath || !rmdlPath) return false;
    clock_t cStart = clock();

    char safePath[512];
    char configPath[512];
    if (!resolveInputPaths(inputPath, safePath, sizeof(safePath), configPath, sizeof(configPath))) {
        fprintf(stderr, "[MLX Converter] Error: Could not locate SafeTensors file for '%s'\n", inputPath);
        return false;
    }

    FILE* fIn = fopen(safePath, "rb");
    if (!fIn) {
        fprintf(stderr, "[MLX Converter] Error: Failed to open SafeTensors source '%s'\n", safePath);
        return false;
    }
    setvbuf(fIn, NULL, _IOFBF, 2 * 1024 * 1024);

    uint64_t headerLen = 0;
    if (fread(&headerLen, sizeof(uint64_t), 1, fIn) != 1 || headerLen == 0 || headerLen > 64 * 1024 * 1024) {
        fprintf(stderr, "[MLX Converter] Error: Invalid SafeTensors header size in '%s'\n", safePath);
        fclose(fIn);
        return false;
    }

    char* headerBuf = (char*)malloc((size_t)headerLen + 1);
    if (!headerBuf || fread(headerBuf, 1, (size_t)headerLen, fIn) != headerLen) {
        fprintf(stderr, "[MLX Converter] Error: Failed to read SafeTensors JSON header\n");
        if (headerBuf) free(headerBuf);
        fclose(fIn);
        return false;
    }
    headerBuf[headerLen] = '\0';
    int64_t dataBaseOffset = 8 + (int64_t)headerLen;

    MlxTensorEntry* rawTensors = (MlxTensorEntry*)malloc(2048 * sizeof(MlxTensorEntry));
    int rawCount = parseSafeTensorsHeader(headerBuf, (size_t)headerLen, rawTensors, 2048);
    free(headerBuf);

    if (rawCount <= 0) {
        fprintf(stderr, "[MLX Converter] Error: No tensors parsed from SafeTensors header\n");
        free(rawTensors);
        fclose(fIn);
        return false;
    }

    char arch[64] = "transformer";
    uint32_t blockCount = 16;
    uint32_t embeddingLength = 2048;
    uint32_t headCount = 16;
    uint32_t vocabSize = 32000;
    int quantBits = 4;
    int groupSize = 32;

    FILE* fCfg = fopen(configPath, "rb");
    if (fCfg) {
        FSEEK64(fCfg, 0, SEEK_END);
        long cfgLen = (long)FTELL64(fCfg);
        FSEEK64(fCfg, 0, SEEK_SET);
        if (cfgLen > 0 && cfgLen < 1024 * 1024) {
            char* cfgBuf = (char*)malloc((size_t)cfgLen + 1);
            if (cfgBuf && fread(cfgBuf, 1, (size_t)cfgLen, fCfg) == (size_t)cfgLen) {
                cfgBuf[cfgLen] = '\0';
                parseConfigJson(cfgBuf, (size_t)cfgLen, arch, &blockCount, &embeddingLength,
                                &headCount, &vocabSize, &quantBits, &groupSize);
            }
            if (cfgBuf) free(cfgBuf);
        }
        fclose(fCfg);
    }

    // Auto-infer metadata from tensors if config was missing or incomplete
    int maxLayerIdx = -1;
    for (int i = 0; i < rawCount; i++) {
        if (strstr(rawTensors[i].name, "embed_tokens") || strstr(rawTensors[i].name, "token_embd")) {
            if (rawTensors[i].ndim >= 2) {
                vocabSize = (uint32_t)rawTensors[i].shape[0];
                embeddingLength = (uint32_t)rawTensors[i].shape[1];
            }
        }
        const char* lptr = strstr(rawTensors[i].name, "layers.");
        if (!lptr) lptr = strstr(rawTensors[i].name, "blk.");
        if (lptr) {
            int lidx = -1;
            if (sscanf(lptr, "layers.%d.", &lidx) == 1 || sscanf(lptr, "blk.%d.", &lidx) == 1) {
                if (lidx > maxLayerIdx) maxLayerIdx = lidx;
            }
        }
    }
    if (maxLayerIdx >= 0) blockCount = (uint32_t)(maxLayerIdx + 1);
    if (headCount == 0 && embeddingLength > 0) headCount = embeddingLength / 128;
    if (headCount == 0) headCount = 16;
    if (maxLayers > 0 && (uint32_t)maxLayers < blockCount) blockCount = (uint32_t)maxLayers;

    // Pair MLX Quantized linear layers (.weight + .scales + .biases)
    bool hasMlxQuant = false;
    for (int i = 0; i < rawCount; i++) {
        char* wPos = strstr(rawTensors[i].name, ".weight");
        if (wPos && (wPos[7] == '\0')) {
            char baseName[128];
            size_t baseLen = (size_t)(wPos - rawTensors[i].name);
            strncpy(baseName, rawTensors[i].name, baseLen);
            baseName[baseLen] = '\0';

            char scalesName[128], biasesName[128];
            snprintf(scalesName, sizeof(scalesName), "%s.scales", baseName);
            snprintf(biasesName, sizeof(biasesName), "%s.biases", baseName);

            int sIdx = -1, bIdx = -1;
            for (int j = 0; j < rawCount; j++) {
                if (strcmp(rawTensors[j].name, scalesName) == 0) sIdx = j;
                else if (strcmp(rawTensors[j].name, biasesName) == 0) bIdx = j;
            }

            if (sIdx >= 0) {
                hasMlxQuant = true;
                rawTensors[i].companionScalesIdx = sIdx;
                rawTensors[i].companionBiasesIdx = bIdx;
                rawTensors[i].isMlxQuantized = true;
                rawTensors[sIdx].isCompanion = true;
                if (bIdx >= 0) rawTensors[bIdx].isCompanion = true;

                uint64_t outFeatures = rawTensors[i].shape[0];
                uint64_t scalesCols = rawTensors[sIdx].shape[rawTensors[sIdx].ndim - 1];
                uint64_t inFeatures = 0;

                if (strcmp(rawTensors[i].dtype, "U32") == 0) {
                    inFeatures = rawTensors[i].shape[1] * 8; // 8 4-bit elements per uint32
                } else if (strcmp(rawTensors[i].dtype, "U8") == 0) {
                    inFeatures = rawTensors[i].shape[1] * 2;
                } else {
                    inFeatures = scalesCols * (uint64_t)groupSize;
                }
                if (scalesCols > 0) groupSize = (int)(inFeatures / scalesCols);

                rawTensors[i].rmdlRows = (uint32_t)outFeatures;
                rawTensors[i].rmdlCols = (uint32_t)inFeatures;
                rawTensors[i].totalElements = outFeatures * inFeatures;
                rawTensors[i].ndim = 2;
                rawTensors[i].shape[0] = outFeatures;
                rawTensors[i].shape[1] = inFeatures;
            }
        }
    }

    // Filter converted tensors list (skip companions and filtered layers)
    MlxTensorEntry* convTensors = (MlxTensorEntry*)malloc(rawCount * sizeof(MlxTensorEntry));
    uint32_t convertedTensors = 0;
    uint64_t totalParams = 0;

    for (int i = 0; i < rawCount; i++) {
        if (rawTensors[i].isCompanion) continue;
        if (maxLayers > 0) {
            const char* lptr = strstr(rawTensors[i].name, "layers.");
            if (!lptr) lptr = strstr(rawTensors[i].name, "blk.");
            if (lptr) {
                int lidx = -1;
                if (sscanf(lptr, "layers.%d.", &lidx) == 1 || sscanf(lptr, "blk.%d.", &lidx) == 1) {
                    if (lidx >= maxLayers) continue;
                }
            }
        }
        convTensors[convertedTensors] = rawTensors[i];
        totalParams += rawTensors[i].totalElements;
        convertedTensors++;
    }

    uint32_t rmdlFlags = rmdlStringToFlag(precision);
    bool optNoise = false;
    uint32_t cleanBase = rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK;
    bool isLowBit = (cleanBase & (RMDL_FLAG_Q4_0 | RMDL_FLAG_Q3_0 | RMDL_FLAG_Q2_0 | RMDL_FLAG_Q1_58_0 |
                                 RMDL_FLAG_Q1_0 | RMDL_FLAG_INT4 | RMDL_FLAG_INT3 | RMDL_FLAG_INT2 |
                                 RMDL_FLAG_TERNARY | RMDL_FLAG_BIT1)) != 0;
    if (isLowBit || (precision && (strstr(precision, "opt") || strstr(precision, "noise") || strstr(precision, "preserve")))) {
        optNoise = true;
        rmdlFlags |= (RMDL_FLAG_NOISE_OPTIMIZED | RMDL_FLAG_MIXED_PRECISION);
    }

    FILE* fOut = fopen(rmdlPath, "wb");
    if (!fOut) {
        fprintf(stderr, "[MLX Converter] Error: Failed to open output '%s'\n", rmdlPath);
        free(convTensors);
        free(rawTensors);
        fclose(fIn);
        return false;
    }
    setvbuf(fOut, NULL, _IOFBF, 2 * 1024 * 1024);

    char metaBuf[1024];
    int metaLen = snprintf(metaBuf, sizeof(metaBuf),
        "framework=RudyLang;version=%s;architecture=%s;layers=%u;dim=%u;heads=%u;vocab_size=%u;source=MLX;format=RMDL_V1;noise_opt=%s",
        RUDY_VERSION, arch, blockCount, embeddingLength, headCount, vocabSize, optNoise ? "true" : "false");

    uint32_t totalRmdlLayers = blockCount + 2;
    MlxSerializedLayer* sLayers = (MlxSerializedLayer*)calloc(totalRmdlLayers, sizeof(MlxSerializedLayer));
    if (sLayers) {
        strcpy(sLayers[0].typeName, "Embedding");
        sLayers[0].inFeatures = (int32_t)vocabSize;
        sLayers[0].outFeatures = (int32_t)embeddingLength;
        sLayers[0].weightTensorIdx = 0;
        for (uint32_t b = 1; b <= blockCount; b++) {
            strcpy(sLayers[b].typeName, "TransformerBlock");
            sLayers[b].inFeatures = (int32_t)embeddingLength;
            sLayers[b].outFeatures = (int32_t)embeddingLength;
            sLayers[b].weightTensorIdx = (int32_t)b;
        }
        strcpy(sLayers[totalRmdlLayers - 1].typeName, "Linear");
        sLayers[totalRmdlLayers - 1].inFeatures = (int32_t)embeddingLength;
        sLayers[totalRmdlLayers - 1].outFeatures = (int32_t)vocabSize;
        sLayers[totalRmdlLayers - 1].weightTensorIdx = (int32_t)(convertedTensors > 0 ? convertedTensors - 1 : 0);
    }

    uint32_t graphLen = (uint32_t)(totalRmdlLayers * sizeof(MlxSerializedLayer) +
                                   convertedTensors * (sizeof(uint32_t) * 2 + 128 + 8 * 8 + 8 * 2));
    uint64_t weightsLen = 0;
    for (uint32_t t = 0; t < convertedTensors; t++) {
        int layerIdx = -1;
        const char* lptr = strstr(convTensors[t].name, "layers.");
        if (!lptr) lptr = strstr(convTensors[t].name, "blk.");
        if (lptr) sscanf(lptr + 7, "%d.", &layerIdx);

        uint32_t tFlags = (rmdlFlags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(convTensors[t].name, rmdlFlags, convTensors[t].ndim, convTensors[t].totalElements, layerIdx, (int)blockCount) :
            (rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK);
        weightsLen += rmdlCalculateTensorWeightBytes(convTensors[t].totalElements, tFlags);
    }

    RmdlHeader header;
    memset(&header, 0, sizeof(header));
    memcpy(header.magic, RMDL_MAGIC, 4);
    header.version = RMDL_VERSION;
    header.flags = rmdlFlags;
    header.timestamp = (uint64_t)time(NULL);
    header.layerCount = totalRmdlLayers;
    header.tensorCount = convertedTensors;
    header.totalElements = totalParams;
    header.metadataLen = (uint32_t)metaLen;
    header.graphLen = graphLen;
    header.weightsLen = weightsLen;
    header.checksum = adler32Checksum(metaBuf, (size_t)metaLen);

    fwrite(&header, sizeof(RmdlHeader), 1, fOut);
    fwrite(metaBuf, 1, (size_t)metaLen, fOut);
    if (sLayers) {
        fwrite(sLayers, sizeof(MlxSerializedLayer), (size_t)totalRmdlLayers, fOut);
        free(sLayers);
    }

    uint64_t curRmdlOffset = 0;
    for (uint32_t t = 0; t < convertedTensors; t++) {
        uint32_t nameLen = (uint32_t)strlen(convTensors[t].name);
        fwrite(&nameLen, sizeof(uint32_t), 1, fOut);
        fwrite(convTensors[t].name, 1, (size_t)nameLen, fOut);
        fwrite(&convTensors[t].ndim, sizeof(uint32_t), 1, fOut);
        fwrite(convTensors[t].shape, sizeof(uint64_t), 8, fOut);
        fwrite(&convTensors[t].totalElements, sizeof(uint64_t), 1, fOut);
        fwrite(&curRmdlOffset, sizeof(uint64_t), 1, fOut);
        curRmdlOffset += convTensors[t].totalElements;
    }

    const size_t kChunkElems = 262144;
    float* fp32Buf = (float*)malloc(kChunkElems * sizeof(float));
    int8_t* writeBuf = (int8_t*)malloc(kChunkElems * 2 + 8192);
    uint16_t* halfBuf = (uint16_t*)writeBuf;

    for (uint32_t t = 0; t < convertedTensors; t++) {
        uint64_t elems = convTensors[t].totalElements;
        int layerIdx = -1;
        const char* lptr = strstr(convTensors[t].name, "layers.");
        if (!lptr) lptr = strstr(convTensors[t].name, "blk.");
        if (lptr) sscanf(lptr + 7, "%d.", &layerIdx);

        uint32_t tFlags = (rmdlFlags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(convTensors[t].name, rmdlFlags, convTensors[t].ndim, convTensors[t].totalElements, layerIdx, (int)blockCount) :
            (rmdlFlags & ~RMDL_FLAG_OPTIMIZED_MASK);

        if (convTensors[t].isMlxQuantized) {
            int sIdx = convTensors[t].companionScalesIdx;
            int bIdx = convTensors[t].companionBiasesIdx;

            size_t wBytes = (size_t)(convTensors[t].dataOffsetEnd - convTensors[t].dataOffsetStart);
            size_t sBytes = (size_t)(rawTensors[sIdx].dataOffsetEnd - rawTensors[sIdx].dataOffsetStart);
            size_t bBytes = (bIdx >= 0) ? (size_t)(rawTensors[bIdx].dataOffsetEnd - rawTensors[bIdx].dataOffsetStart) : 0;

            uint8_t* wRaw = (uint8_t*)malloc(wBytes);
            uint8_t* sRaw = (uint8_t*)malloc(sBytes);
            uint8_t* bRaw = (bBytes > 0) ? (uint8_t*)malloc(bBytes) : NULL;

            FSEEK64(fIn, dataBaseOffset + (int64_t)convTensors[t].dataOffsetStart, SEEK_SET);
            fread(wRaw, 1, wBytes, fIn);
            FSEEK64(fIn, dataBaseOffset + (int64_t)rawTensors[sIdx].dataOffsetStart, SEEK_SET);
            fread(sRaw, 1, sBytes, fIn);
            if (bRaw) {
                FSEEK64(fIn, dataBaseOffset + (int64_t)rawTensors[bIdx].dataOffsetStart, SEEK_SET);
                fread(bRaw, 1, bBytes, fIn);
            }

            uint32_t cols = convTensors[t].rmdlCols;
            uint32_t scalesCols = (uint32_t)rawTensors[sIdx].shape[rawTensors[sIdx].ndim - 1];
            int gSize = (scalesCols > 0) ? (int)(cols / scalesCols) : 32;
            const uint32_t* u32Weights = (const uint32_t*)wRaw;

            uint64_t processed = 0;
            while (processed < elems) {
                uint64_t chunk = elems - processed;
                if (chunk > kChunkElems) chunk = kChunkElems;

                for (uint64_t k = 0; k < chunk; k++) {
                    uint64_t absIdx = processed + k;
                    uint32_t r = (uint32_t)(absIdx / cols);
                    uint32_t c = (uint32_t)(absIdx % cols);
                    uint32_t g = (uint32_t)(c / gSize);

                    uint32_t u32Val = u32Weights[r * (cols / 8) + (c / 8)];
                    uint8_t q = (uint8_t)((u32Val >> ((c % 8) * 4)) & 0x0F);

                    size_t sOffset = r * scalesCols + g;
                    float sc = decodeHalfOrFloat(sRaw, rawTensors[sIdx].dtype, sOffset);
                    float bi = bRaw ? decodeHalfOrFloat(bRaw, rawTensors[bIdx].dtype, sOffset) : 0.0f;
                    fp32Buf[k] = (float)q * sc + bi;
                }

                if (tFlags & RMDL_FLAG_FP32) {
                    fwrite(fp32Buf, sizeof(float), (size_t)chunk, fOut);
                } else if (tFlags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
                    for (uint64_t k = 0; k < chunk; k++) {
                        halfBuf[k] = (tFlags & RMDL_FLAG_FP16) ? rmdlFloatToFp16(fp32Buf[k]) : rmdlFloatToBf16(fp32Buf[k]);
                    }
                    fwrite(halfBuf, sizeof(uint16_t), (size_t)chunk, fOut);
                } else if (rmdlIsBlockQuantized(tFlags)) {
                    int bSize = rmdlBlockSize(tFlags);
                    size_t bBytesOut = rmdlBlockBytes(tFlags);
                    int64_t numBlocks = (chunk + (uint64_t)bSize - 1) / (uint64_t)bSize;
                    quantizeRowBlock(tFlags, fp32Buf, writeBuf, chunk);
                    fwrite(writeBuf, bBytesOut, (size_t)numBlocks, fOut);
                } else {
                    fwrite(fp32Buf, sizeof(float), (size_t)chunk, fOut);
                }
                processed += chunk;
            }

            free(wRaw);
            free(sRaw);
            if (bRaw) free(bRaw);
        } else {
            // Unquantized raw tensor (F16, BF16, F32)
            size_t rawBytes = (size_t)(convTensors[t].dataOffsetEnd - convTensors[t].dataOffsetStart);
            uint8_t* rawData = (uint8_t*)malloc(rawBytes);
            FSEEK64(fIn, dataBaseOffset + (int64_t)convTensors[t].dataOffsetStart, SEEK_SET);
            fread(rawData, 1, rawBytes, fIn);

            uint64_t processed = 0;
            while (processed < elems) {
                uint64_t chunk = elems - processed;
                if (chunk > kChunkElems) chunk = kChunkElems;

                for (uint64_t k = 0; k < chunk; k++) {
                    fp32Buf[k] = decodeHalfOrFloat(rawData, convTensors[t].dtype, (size_t)(processed + k));
                }

                if (tFlags & RMDL_FLAG_FP32) {
                    fwrite(fp32Buf, sizeof(float), (size_t)chunk, fOut);
                } else if (tFlags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
                    for (uint64_t k = 0; k < chunk; k++) {
                        halfBuf[k] = (tFlags & RMDL_FLAG_FP16) ? rmdlFloatToFp16(fp32Buf[k]) : rmdlFloatToBf16(fp32Buf[k]);
                    }
                    fwrite(halfBuf, sizeof(uint16_t), (size_t)chunk, fOut);
                } else if (rmdlIsBlockQuantized(tFlags)) {
                    int bSize = rmdlBlockSize(tFlags);
                    size_t bBytesOut = rmdlBlockBytes(tFlags);
                    int64_t numBlocks = (chunk + (uint64_t)bSize - 1) / (uint64_t)bSize;
                    quantizeRowBlock(tFlags, fp32Buf, writeBuf, chunk);
                    fwrite(writeBuf, bBytesOut, (size_t)numBlocks, fOut);
                } else {
                    fwrite(fp32Buf, sizeof(float), (size_t)chunk, fOut);
                }
                processed += chunk;
            }
            free(rawData);
        }
    }

    fwrite(RMDL_TRAILER, 1, 4, fOut);

    int64_t inBytes = 0, outBytes = 0;
    FSEEK64(fIn, 0, SEEK_END);
    inBytes = FTELL64(fIn);
    outBytes = FTELL64(fOut);

    fclose(fIn);
    fclose(fOut);
    free(fp32Buf);
    free(writeBuf);
    free(convTensors);
    free(rawTensors);

    if (stats) {
        strncpy(stats->architecture, arch, sizeof(stats->architecture) - 1);
        stats->version = 1;
        stats->totalLayers = blockCount;
        stats->convertedLayers = blockCount;
        stats->totalTensors = (uint32_t)rawCount;
        stats->convertedTensors = convertedTensors;
        stats->totalParameters = totalParams;
        stats->inputBytes = (uint64_t)inBytes;
        stats->outputBytes = (uint64_t)outBytes;
        stats->vocabSize = vocabSize;
        stats->embeddingDim = embeddingLength;
        stats->contextLength = 4096;
        stats->headCount = headCount;
        stats->durationMs = ((double)(clock() - cStart) / CLOCKS_PER_SEC) * 1000.0;
        stats->isQuantized = hasMlxQuant;
        stats->quantBits = hasMlxQuant ? quantBits : 0;
        stats->groupSize = groupSize;
    }
    return true;
}

Value mlxToRmdlNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("mlx.to_rmdl(input_path, output_path, [precision, max_layers]) requires input and output paths.");
        return NONE_VAL;
    }
    const char* inPath = AS_CSTRING(args[0]);
    const char* outPath = AS_CSTRING(args[1]);
    const char* prec = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "int8";
    int maxLayers = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : 0;

    MlxConvertStats st;
    memset(&st, 0, sizeof(st));
    bool ok = convertMlxToRmdl(inPath, outPath, prec, maxLayers, &st);
    if (!ok) return NONE_VAL;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyCString("architecture")), OBJ_VAL(copyCString(st.architecture)));
    dictSet(d, OBJ_VAL(copyCString("total_layers")), INT_VAL(st.totalLayers));
    dictSet(d, OBJ_VAL(copyCString("total_tensors")), INT_VAL(st.convertedTensors));
    dictSet(d, OBJ_VAL(copyCString("total_parameters")), FLOAT_VAL((double)st.totalParameters));
    dictSet(d, OBJ_VAL(copyCString("vocab_size")), INT_VAL(st.vocabSize));
    dictSet(d, OBJ_VAL(copyCString("embedding_dim")), INT_VAL(st.embeddingDim));
    dictSet(d, OBJ_VAL(copyCString("head_count")), INT_VAL(st.headCount));
    dictSet(d, OBJ_VAL(copyCString("input_bytes")), FLOAT_VAL((double)st.inputBytes));
    dictSet(d, OBJ_VAL(copyCString("output_bytes")), FLOAT_VAL((double)st.outputBytes));
    dictSet(d, OBJ_VAL(copyCString("duration_ms")), FLOAT_VAL(st.durationMs));
    dictSet(d, OBJ_VAL(copyCString("is_quantized")), BOOL_VAL(st.isQuantized));
    dictSet(d, OBJ_VAL(copyCString("quant_bits")), INT_VAL(st.quantBits));
    dictSet(d, OBJ_VAL(copyCString("group_size")), INT_VAL(st.groupSize));
    return pop();
}

Value safetensorsToRmdlNative(int argCount, Value* args) {
    return mlxToRmdlNative(argCount, args);
}

int handleMlxToRmdlCommand(int argc, const char** argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            argc = 2; // trigger usage output
            break;
        }
    }

    if (argc < 3) {
        printf("Usage: rudy mlx-to-rmdl <input.safetensors|model_dir> -o <output.rmdl> [options]\n");
        printf("       rudy safetensors-to-rmdl <input.safetensors|model_dir> -o <output.rmdl> [options]\n\n");
        printf("High-Performance Apple MLX SafeTensors to Native Rudy Binary Model (.rmdl) Converter.\n\n");
        printf("Options:\n");
        printf("  -o, --output FILE    Output .rmdl file path (required)\n");
        printf("  -q, --quant TYPE     Quantization precision: bit1, ternary, int2..int8, q8_0, q4_0, fp16, bf16, fp32\n");
        printf("  -l, --layers N       Convert first N layers (default: 0 = all layers)\n");
        printf("  --opt-noise          Enable noise reduction (preserves sensitive embeddings & norms at INT8/FP16)\n");
        printf("  --preserve-sensitive Keep embeddings, lm_head, and norm layers at INT8/FP16\n");
        printf("  -v, --verbose        Show detailed tensor conversion progress\n");
        printf("  -h, --help           Show this help message\n");
        return 0;
    }

    const char* inputPath = argv[2];
    const char* outputPath = NULL;
    const char* precision = "int8";
    int maxLayers = 0;
    bool optNoiseCli = false;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 < argc) outputPath = argv[++i];
        } else if (strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quant") == 0) {
            if (i + 1 < argc) precision = argv[++i];
        } else if (strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--layers") == 0) {
            if (i + 1 < argc) maxLayers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--opt-noise") == 0 || strcmp(argv[i], "--preserve-sensitive") == 0) {
            optNoiseCli = true;
        } else if (argv[i][0] != '-' && inputPath == argv[2] && i > 2) {
            outputPath = argv[i];
        }
    }

    char defaultOut[512];
    if (!outputPath) {
        snprintf(defaultOut, sizeof(defaultOut), "%s.rmdl", inputPath);
        outputPath = defaultOut;
    }

    char fullPrecision[128];
    if (optNoiseCli && !strstr(precision, "opt") && !strstr(precision, "noise")) {
        snprintf(fullPrecision, sizeof(fullPrecision), "%s;opt-noise", precision);
        precision = fullPrecision;
    }

    printf("======================================================================\n");
    printf("     Rudy AI — Apple MLX / SafeTensors to Native .rmdl Converter      \n");
    printf("======================================================================\n");
    printf("  Input Source     : %s\n", inputPath);
    printf("  Target RMDL File : %s\n", outputPath);
    printf("  Precision Format : %s\n", precision);
    if (optNoiseCli) printf("  Noise Reduction  : ENABLED (Sensitive Layer Protection Active)\n");
    if (maxLayers > 0) printf("  Layers Limit     : %d layers\n", maxLayers);
    else printf("  Layers Limit     : Full Architecture (all layers)\n");
    printf("----------------------------------------------------------------------\n");
    printf("Parsing SafeTensors headers, dequantizing MLX affine blocks, and streaming to .rmdl...\n");

    MlxConvertStats st;
    memset(&st, 0, sizeof(st));
    bool ok = convertMlxToRmdl(inputPath, outputPath, precision, maxLayers, &st);
    if (!ok) {
        fprintf(stderr, "\n[FAIL] MLX SafeTensors to RMDL conversion failed!\n");
        return 1;
    }

    double ratio = (st.inputBytes > 0) ? (1.0 - (double)st.outputBytes / (double)st.inputBytes) * 100.0 : 0.0;
    printf("\n[✓] CONVERSION SUCCESSFUL:\n");
    printf("  * Architecture       : %s (MLX SafeTensors -> RMDL v%u)\n", st.architecture, st.version);
    printf("  * MLX Model Mode     : %s\n", st.isQuantized ? "MLX Quantized (Affine Packed U32 + Scales/Biases)" : "Unquantized SafeTensors");
    if (st.isQuantized) {
        printf("  * Source Quant Bits  : %d-bit (group_size=%d)\n", st.quantBits, st.groupSize);
    }
    printf("  * Transformer Layers : %u layers\n", st.convertedLayers);
    printf("  * Converted Tensors  : %u / %u tensors\n", st.convertedTensors, st.totalTensors);
    printf("  * Total Parameters   : %.2f Million (%.0f total elements)\n", (double)st.totalParameters / 1e6, (double)st.totalParameters);
    printf("  * Vocabulary Size    : %u tokens\n", st.vocabSize);
    printf("  * Embedding Dim      : %u\n", st.embeddingDim);
    printf("  * Attention Heads    : %u heads\n", st.headCount);
    printf("  * Input File Size    : %.2f MB (%llu bytes)\n", (double)st.inputBytes / (1024.0 * 1024.0), (unsigned long long)st.inputBytes);
    printf("  * Output RMDL Size   : %.2f MB (%llu bytes)\n", (double)st.outputBytes / (1024.0 * 1024.0), (unsigned long long)st.outputBytes);
    printf("  * Size Compression   : %.2f%% reduction\n", ratio);
    printf("  * Conversion Time    : %.2f ms (%.2f seconds)\n", st.durationMs, st.durationMs / 1000.0);
    printf("======================================================================\n");
    return 0;
}

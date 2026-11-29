#include "rudy/ai/ai_rmdl_to_safetensors.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/core/memory.h"
#include "rudy/core/tempfile.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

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
} RmdlSerializedLayer;

typedef struct {
    char name[128];
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t totalElements;
    uint64_t offset;
} RmdlTensorMeta;

static bool readTensorDataFp32(FILE* fIn, uint32_t flags, int64_t totalElements, float* outFp32) {
    if (!fIn || !outFp32 || totalElements <= 0) return false;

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
    if ((flags & RMDL_FLAG_Q8_0) || (flags & RMDL_FLAG_Q4_0) ||
        (flags & RMDL_FLAG_Q3_0) || (flags & RMDL_FLAG_Q2_0) || (flags & RMDL_FLAG_Q1_58_0) ||
        (flags & RMDL_FLAG_Q1_0) || (flags & RMDL_FLAG_Q05_0) || (flags & RMDL_FLAG_Q025_0)) {
        dequantizeRowBlock(flags, raw, outFp32, totalElements);
    } else if (flags & RMDL_FLAG_INT8) {
        const int8_t* sraw = (const int8_t*)raw;
        for (int64_t i = 0; i < totalElements; i++) outFp32[i] = (float)sraw[i] * qScale;
    } else if (flags & RMDL_FLAG_FP16) {
        const uint16_t* hraw = (const uint16_t*)raw;
        for (int64_t i = 0; i < totalElements; i++) outFp32[i] = rmdlFp16ToFloat(hraw[i]);
    } else {
        // Fallback bit unpack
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

bool convertRmdlToSafetensors(const char* rmdlPath, const char* safetensorsPath, const char* precision, RmdlToSafetensorsStats* stats) {
    return convertRmdlToSafetensorsEx(rmdlPath, safetensorsPath, precision, NULL, 1.0f, 0, stats);
}

bool convertRmdlToSafetensorsEx(const char* rmdlPath, const char* safetensorsPath, const char* precision, const char* loraPath, float loraScale, uint64_t maxShardBytes, RmdlToSafetensorsStats* stats) {
    if (!rmdlPath || !safetensorsPath) return false;
    clock_t cStart = clock();

    FILE* fIn = fopen(rmdlPath, "rb");
    if (!fIn) {
        fprintf(stderr, "[RMDL->SafeTensors] Error: Failed to open '%s'\n", rmdlPath);
        return false;
    }

    RmdlHeader header;
    if (fread(&header, sizeof(RmdlHeader), 1, fIn) != 1 || memcmp(header.magic, RMDL_MAGIC, 4) != 0) {
        fprintf(stderr, "[RMDL->SafeTensors] Error: '%s' is not a valid RMDL container\n", rmdlPath);
        fclose(fIn);
        return false;
    }
    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */
    if (header.version > RMDL_VERSION) {
        fprintf(stderr, "[RMDL->SafeTensors] Error: '%s' is RMDL v%u; this build supports v%d (refusing future version)\n",
                rmdlPath, header.version, RMDL_VERSION);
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

    // Skip layer graph
    if (header.layerCount > 0) {
        size_t sLayerSize = header.layerCount * sizeof(RmdlSerializedLayer);
        FSEEK64(fIn, (int64_t)sLayerSize, SEEK_CUR);
    }

    // Read tensor table
    RmdlTensorMeta* tensors = (RmdlTensorMeta*)calloc(header.tensorCount, sizeof(RmdlTensorMeta));
    if (!tensors && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        fclose(fIn);
        return false;
    }

    uint64_t totalParamSum = 0;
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
        totalParamSum += tensors[t].totalElements;
    }

    bool isF16 = (precision && (strcmp(precision, "f16") == 0 || strcmp(precision, "fp16") == 0));
    bool isBF16 = (precision && (strcmp(precision, "bf16") == 0 || strcmp(precision, "bfloat16") == 0));
    const char* dtypeStr = isBF16 ? "BF16" : (isF16 ? "F16" : "F32");
    size_t elemBytes = (isF16 || isBF16) ? 2 : 4;

    // Load LoRA adapter if requested
    RmdlLoraAdapter* lora = (loraPath && loraPath[0]) ? rmdlLoraLoad(loraPath) : NULL;
    if (loraPath && loraPath[0] && !lora) {
        fprintf(stderr, "[RMDL->SafeTensors] Warning: Failed to load LoRA adapter '%s', continuing without LoRA.\n", loraPath);
    }

    uint64_t totalDataBytes = 0;
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        totalDataBytes += tensors[t].totalElements * elemBytes;
    }

    uint64_t shardByteLimit = maxShardBytes;
    bool doShard = (maxShardBytes > 0 && totalDataBytes > maxShardBytes);

    uint64_t totalOutBytes = 0;
    uint32_t finalShards = 1;
    int totalLayers = (header.layerCount > 2) ? (int)header.layerCount - 2 : (int)header.layerCount;

    if (!doShard) {
        // Construct JSON Header
        size_t jsonCap = 8192;
        size_t jsonLen = 0;
        char* jsonBuf = (char*)malloc(jsonCap);
        if (!jsonBuf) {
            if (lora) rmdlLoraFree(lora);
            if (tensors) free(tensors);
            if (metaBuf) free(metaBuf);
            fclose(fIn);
            return false;
        }

        strcpy(jsonBuf, "{\"__metadata__\":{\"format\":\"pt\",\"producer\":\"RudyLang\"}");
        jsonLen = strlen(jsonBuf);

        uint64_t currentOffset = 0;
        for (uint32_t t = 0; t < header.tensorCount; t++) {
            uint64_t tBytes = tensors[t].totalElements * elemBytes;
            uint64_t offStart = currentOffset;
            uint64_t offEnd = currentOffset + tBytes;
            currentOffset = offEnd;

            char shapeStr[128] = "[";
            uint32_t nd = tensors[t].ndim > 0 ? tensors[t].ndim : 1;
            for (uint32_t d = 0; d < nd; d++) {
                char dimBuf[32];
                snprintf(dimBuf, sizeof(dimBuf), "%llu%s", (unsigned long long)tensors[t].shape[d], (d + 1 < nd) ? "," : "");
                strncat(shapeStr, dimBuf, sizeof(shapeStr) - strlen(shapeStr) - 1);
            }
            strncat(shapeStr, "]", sizeof(shapeStr) - strlen(shapeStr) - 1);

            char entry[512];
            snprintf(entry, sizeof(entry), ",\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%llu,%llu]}",
                     tensors[t].name, dtypeStr, shapeStr, (unsigned long long)offStart, (unsigned long long)offEnd);

            size_t elen = strlen(entry);
            if (jsonLen + elen + 2 >= jsonCap) {
                jsonCap = (jsonCap + elen + 8192) * 2;
                char* nb = (char*)realloc(jsonBuf, jsonCap);
                if (!nb) {
                    free(jsonBuf);
                    if (lora) rmdlLoraFree(lora);
                    if (tensors) free(tensors);
                    if (metaBuf) free(metaBuf);
                    fclose(fIn);
                    return false;
                }
                jsonBuf = nb;
            }
            strcat(jsonBuf, entry);
            jsonLen += elen;
        }
        strcat(jsonBuf, "}");
        jsonLen = strlen(jsonBuf);

        FILE* fOut = rudyOpenReservedForWrite(safetensorsPath);
        if (!fOut) {
            fprintf(stderr, "[RMDL->SafeTensors] Error: Failed to open target '%s'\n", safetensorsPath);
            free(jsonBuf);
            if (lora) rmdlLoraFree(lora);
            if (tensors) free(tensors);
            if (metaBuf) free(metaBuf);
            fclose(fIn);
            return false;
        }

        uint64_t headerLen = (uint64_t)jsonLen;
        fwrite(&headerLen, sizeof(uint64_t), 1, fOut);
        fwrite(jsonBuf, 1, jsonLen, fOut);
        free(jsonBuf);

        // Dequantize, fuse LoRA, and stream tensors
        float* scratchFp32 = NULL;
        uint16_t* scratchFp16 = NULL;
        size_t scratchCap = 0;

        for (uint32_t t = 0; t < header.tensorCount; t++) {
            size_t total = (size_t)tensors[t].totalElements;
            if (total == 0) continue;

            FSEEK64(fIn, (int64_t)tensors[t].offset, SEEK_SET);

            int layerIdx = -1;
            if (strstr(tensors[t].name, "blk.")) {
                sscanf(tensors[t].name, "blk.%d.", &layerIdx);
            }
            uint32_t tFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
                rmdlGetTensorPrecisionEx(tensors[t].name, header.flags, tensors[t].ndim, tensors[t].totalElements, layerIdx, totalLayers) :
                (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);

            if (scratchCap < total) {
                float* nfp32 = (float*)realloc(scratchFp32, (total + 4096) * sizeof(float));
                if (nfp32) { scratchFp32 = nfp32; }
                if (isF16 || isBF16) {
                    uint16_t* nfp16 = (uint16_t*)realloc(scratchFp16, (total + 4096) * sizeof(uint16_t));
                    if (nfp16) { scratchFp16 = nfp16; }
                }
                scratchCap = total + 4096;
            }

            if (!readTensorDataFp32(fIn, tFlags, (int64_t)total, scratchFp32)) {
                memset(scratchFp32, 0, total * sizeof(float));
            }

            // On-the-fly LoRA fusion into base weights
            if (lora && tensors[t].ndim == 2) {
                rmdlLoraFuseTensor(scratchFp32, (int)tensors[t].shape[0], (int)tensors[t].shape[1], tensors[t].name, lora, loraScale);
            }

            if (isBF16) {
                for (size_t k = 0; k < total; k++) {
                    scratchFp16[k] = rmdlFloatToBf16(scratchFp32[k]);
                }
                fwrite(scratchFp16, sizeof(uint16_t), total, fOut);
            } else if (isF16) {
                for (size_t k = 0; k < total; k++) {
                    scratchFp16[k] = rmdlFloatToFp16(scratchFp32[k]);
                }
                fwrite(scratchFp16, sizeof(uint16_t), total, fOut);
            } else {
                fwrite(scratchFp32, sizeof(float), total, fOut);
            }
        }

        if (scratchFp32) free(scratchFp32);
        if (scratchFp16) free(scratchFp16);

        totalOutBytes = (uint64_t)FTELL64(fOut);
        fclose(fOut);
    } else {
        // Multi-Shard Splitting
        uint32_t* tensorShard = (uint32_t*)malloc(header.tensorCount * sizeof(uint32_t));
        uint64_t* tensorShardOffset = (uint64_t*)malloc(header.tensorCount * sizeof(uint64_t));
        uint32_t numShards = 1;
        uint64_t curShardAcc = 0;

        for (uint32_t t = 0; t < header.tensorCount; t++) {
            uint64_t tBytes = tensors[t].totalElements * elemBytes;
            if (curShardAcc > 0 && curShardAcc + tBytes > shardByteLimit) {
                numShards++;
                curShardAcc = 0;
            }
            tensorShard[t] = numShards - 1;
            tensorShardOffset[t] = curShardAcc;
            curShardAcc += tBytes;
        }

        char dirBuf[512] = ".";
        char prefixBuf[128] = "model";
        const char* lastSlash = strrchr(safetensorsPath, '/');
        if (!lastSlash) lastSlash = strrchr(safetensorsPath, '\\');
        if (lastSlash) {
            size_t dlen = (size_t)(lastSlash - safetensorsPath);
            strncpy(dirBuf, safetensorsPath, dlen);
            dirBuf[dlen] = '\0';
            strncpy(prefixBuf, lastSlash + 1, sizeof(prefixBuf) - 1);
        } else {
            strncpy(prefixBuf, safetensorsPath, sizeof(prefixBuf) - 1);
        }
        char* ext = strstr(prefixBuf, ".safetensors");
        if (ext) *ext = '\0';

        char idxPath[512];
        snprintf(idxPath, sizeof(idxPath), "%s/%s.safetensors.index.json", dirBuf, prefixBuf);
        FILE* fIdx = rudyOpenReservedForText(idxPath);
        if (fIdx) {
            fprintf(fIdx, "{\n  \"metadata\": {\n    \"total_size\": %llu\n  },\n  \"weight_map\": {\n",
                    (unsigned long long)totalDataBytes);
            for (uint32_t t = 0; t < header.tensorCount; t++) {
                uint32_t sIdx = tensorShard[t] + 1;
                fprintf(fIdx, "    \"%s\": \"%s-%05u-of-%05u.safetensors\"%s\n",
                        tensors[t].name, prefixBuf, sIdx, numShards, (t + 1 < header.tensorCount) ? "," : "");
            }
            fprintf(fIdx, "  }\n}\n");
            fclose(fIdx);
        }

        float* scratchFp32 = NULL;
        uint16_t* scratchFp16 = NULL;
        size_t scratchCap = 0;

        for (uint32_t s = 0; s < numShards; s++) {
            char shardPath[512];
            snprintf(shardPath, sizeof(shardPath), "%s/%s-%05u-of-%05u.safetensors", dirBuf, prefixBuf, s + 1, numShards);

            size_t jsonCap = 8192;
            size_t jsonLen = 0;
            char* jsonBuf = (char*)malloc(jsonCap);
            strcpy(jsonBuf, "{\"__metadata__\":{\"format\":\"pt\",\"producer\":\"RudyLang\"}");
            jsonLen = strlen(jsonBuf);

            for (uint32_t t = 0; t < header.tensorCount; t++) {
                if (tensorShard[t] != s) continue;
                uint64_t tBytes = tensors[t].totalElements * elemBytes;
                uint64_t offStart = tensorShardOffset[t];
                uint64_t offEnd = offStart + tBytes;

                char shapeStr[128] = "[";
                uint32_t nd = tensors[t].ndim > 0 ? tensors[t].ndim : 1;
                for (uint32_t d = 0; d < nd; d++) {
                    char dimBuf[32];
                    snprintf(dimBuf, sizeof(dimBuf), "%llu%s", (unsigned long long)tensors[t].shape[d], (d + 1 < nd) ? "," : "");
                    strncat(shapeStr, dimBuf, sizeof(shapeStr) - strlen(shapeStr) - 1);
                }
                strncat(shapeStr, "]", sizeof(shapeStr) - strlen(shapeStr) - 1);

                char entry[512];
                snprintf(entry, sizeof(entry), ",\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%llu,%llu]}",
                         tensors[t].name, dtypeStr, shapeStr, (unsigned long long)offStart, (unsigned long long)offEnd);

                size_t elen = strlen(entry);
                if (jsonLen + elen + 2 >= jsonCap) {
                    jsonCap = (jsonCap + elen + 8192) * 2;
                    jsonBuf = (char*)realloc(jsonBuf, jsonCap);
                }
                strcat(jsonBuf, entry);
                jsonLen += elen;
            }
            strcat(jsonBuf, "}");
            jsonLen = strlen(jsonBuf);

            FILE* fOut = rudyOpenReservedForWrite(shardPath);
            if (!fOut) {
                free(jsonBuf);
                continue;
            }
            uint64_t headerLen = (uint64_t)jsonLen;
            fwrite(&headerLen, sizeof(uint64_t), 1, fOut);
            fwrite(jsonBuf, 1, jsonLen, fOut);
            free(jsonBuf);

            for (uint32_t t = 0; t < header.tensorCount; t++) {
                if (tensorShard[t] != s) continue;
                size_t total = (size_t)tensors[t].totalElements;
                if (total == 0) continue;

                FSEEK64(fIn, (int64_t)tensors[t].offset, SEEK_SET);

                int layerIdx = -1;
                if (strstr(tensors[t].name, "blk.")) {
                    sscanf(tensors[t].name, "blk.%d.", &layerIdx);
                }
                uint32_t tFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
                    rmdlGetTensorPrecisionEx(tensors[t].name, header.flags, tensors[t].ndim, tensors[t].totalElements, layerIdx, totalLayers) :
                    (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);

                if (scratchCap < total) {
                    float* nfp32 = (float*)realloc(scratchFp32, (total + 4096) * sizeof(float));
                    if (nfp32) scratchFp32 = nfp32;
                    if (isF16 || isBF16) {
                        uint16_t* nfp16 = (uint16_t*)realloc(scratchFp16, (total + 4096) * sizeof(uint16_t));
                        if (nfp16) scratchFp16 = nfp16;
                    }
                    scratchCap = total + 4096;
                }

                if (!readTensorDataFp32(fIn, tFlags, (int64_t)total, scratchFp32)) {
                    memset(scratchFp32, 0, total * sizeof(float));
                }

                if (lora && tensors[t].ndim == 2) {
                    rmdlLoraFuseTensor(scratchFp32, (int)tensors[t].shape[0], (int)tensors[t].shape[1], tensors[t].name, lora, loraScale);
                }

                if (isBF16) {
                    for (size_t k = 0; k < total; k++) scratchFp16[k] = rmdlFloatToBf16(scratchFp32[k]);
                    fwrite(scratchFp16, sizeof(uint16_t), total, fOut);
                } else if (isF16) {
                    for (size_t k = 0; k < total; k++) scratchFp16[k] = rmdlFloatToFp16(scratchFp32[k]);
                    fwrite(scratchFp16, sizeof(uint16_t), total, fOut);
                } else {
                    fwrite(scratchFp32, sizeof(float), total, fOut);
                }
            }

            totalOutBytes += (uint64_t)FTELL64(fOut);
            fclose(fOut);
        }

        finalShards = numShards;
        if (scratchFp32) free(scratchFp32);
        if (scratchFp16) free(scratchFp16);
        free(tensorShard);
        free(tensorShardOffset);
    }

    if (lora) rmdlLoraFree(lora);

    FSEEK64(fIn, 0, SEEK_END);
    int64_t inBytes = FTELL64(fIn);
    fclose(fIn);

    clock_t cEnd = clock();
    double dur = ((double)(cEnd - cStart) / CLOCKS_PER_SEC) * 1000.0;

    if (stats) {
        strcpy(stats->architecture, "rmdl");
        if (metaBuf) {
            char* p = strstr(metaBuf, "architecture=");
            if (p) sscanf(p + 13, "%63[^;]", stats->architecture);
        }
        stats->version = header.version;
        stats->totalLayers = header.layerCount;
        stats->totalTensors = header.tensorCount;
        stats->totalParameters = totalParamSum;
        stats->inputBytes = (uint64_t)inBytes;
        stats->outputBytes = totalOutBytes;
        stats->durationMs = dur;
        stats->numShards = doShard ? finalShards : 1;
    }

    if (tensors) free(tensors);
    if (metaBuf) free(metaBuf);

    return true;
}

int handleRmdlToSafetensorsCommand(int argc, const char** argv) {
    if (argc < 3 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) {
        printf("Usage: rudy rmdl-to-safetensors <input.rmdl> -o <output.safetensors> [options]\n\n"
               "Options:\n"
               "  -o, --out <path>            Output SafeTensors file path (required)\n"
               "  -q, --quant <prec>          Precision: f16 (default), bf16, f32\n"
               "  --lora <adapter.lora>       Fuse LoRA adapter weights directly on the fly\n"
               "  --lora-scale <float>        Scaling multiplier for LoRA delta (default: 1.0)\n"
               "  --max-shard-size <mb>       Split model across shards if size exceeds <mb>\n"
               "  -h, --help                  Show this help message\n");
        return 0;
    }

    const char* inPath = argv[2];
    const char* outPath = NULL;
    const char* prec = "f16";
    const char* loraPath = NULL;
    float loraScale = 1.0f;
    uint64_t maxShardBytes = 0;

    for (int i = 3; i < argc; i++) {
        if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) && i + 1 < argc) {
            outPath = argv[++i];
        } else if ((strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quant") == 0) && i + 1 < argc) {
            prec = argv[++i];
        } else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) {
            loraPath = argv[++i];
        } else if (strcmp(argv[i], "--lora-scale") == 0 && i + 1 < argc) {
            loraScale = (float)atof(argv[++i]);
        } else if ((strcmp(argv[i], "--max-shard-size") == 0 || strcmp(argv[i], "--shard-size") == 0) && i + 1 < argc) {
            maxShardBytes = (uint64_t)(atof(argv[++i]) * 1024.0 * 1024.0);
        }
    }

    if (!outPath) {
        fprintf(stderr, "Error: Output path (-o <out.safetensors>) is required.\n");
        return 1;
    }

    RmdlToSafetensorsStats stats;
    memset(&stats, 0, sizeof(stats));
    if (!convertRmdlToSafetensorsEx(inPath, outPath, prec, loraPath, loraScale, maxShardBytes, &stats)) {
        fprintf(stderr, "Error: RMDL to SafeTensors conversion failed.\n");
        return 1;
    }

    printf("[SafeTensors Export] SUCCESS: '%s' -> '%s' (%.1f ms)\n"
           "                     Tensors: %u | Parameters: %llu | Size: %.2f MB%s%s\n",
           inPath, outPath, stats.durationMs, stats.totalTensors,
           (unsigned long long)stats.totalParameters,
           (double)stats.outputBytes / (1024.0 * 1024.0),
           loraPath ? " | LoRA: Fused" : "",
           maxShardBytes > 0 ? " | Sharded" : "");
    return 0;
}

Value rmdlToSafetensorsNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("rmdl.to_safetensors(rmdl_path, out_path, [options_or_precision='f16']) requires path strings.");
        return NONE_VAL;
    }
    const char* inPath = AS_CSTRING(args[0]);
    const char* outPath = AS_CSTRING(args[1]);
    const char* prec = "f16";
    const char* loraPath = NULL;
    float loraScale = 1.0f;
    uint64_t maxShardBytes = 0;

    if (argCount >= 3) {
        if (IS_STRING(args[2])) {
            prec = AS_CSTRING(args[2]);
            if (argCount >= 4 && IS_STRING(args[3])) loraPath = AS_CSTRING(args[3]);
            if (argCount >= 5 && (IS_NUMBER(args[4]) || IS_INT(args[4]))) loraScale = (float)AS_NUMBER(args[4]);
            if (argCount >= 6 && (IS_NUMBER(args[5]) || IS_INT(args[5]))) maxShardBytes = (uint64_t)AS_NUMBER(args[5]);
        } else if (IS_DICT(args[2])) {
            ObjDict* opt = AS_DICT(args[2]);
            Value val;
            if (dictGetByCString(opt, "precision", &val) && IS_STRING(val)) prec = AS_CSTRING(val);
            if (dictGetByCString(opt, "lora", &val) && IS_STRING(val)) loraPath = AS_CSTRING(val);
            if (dictGetByCString(opt, "lora_scale", &val) && (IS_NUMBER(val) || IS_INT(val))) loraScale = (float)AS_NUMBER(val);
            if (dictGetByCString(opt, "max_shard_bytes", &val) && (IS_NUMBER(val) || IS_INT(val))) maxShardBytes = (uint64_t)AS_NUMBER(val);
            if (dictGetByCString(opt, "max_shard_mb", &val) && (IS_NUMBER(val) || IS_INT(val))) maxShardBytes = (uint64_t)(AS_NUMBER(val) * 1024.0 * 1024.0);
        }
    }

    RmdlToSafetensorsStats stats;
    memset(&stats, 0, sizeof(stats));
    if (!convertRmdlToSafetensorsEx(inPath, outPath, prec, loraPath, loraScale, maxShardBytes, &stats)) {
        return NONE_VAL;
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "status", OBJ_VAL(copyString("ok", 2)));
    dictSet(d, OBJ_VAL(copyString("tensors", 7)), NUMBER_VAL(stats.totalTensors));
    dictSet(d, OBJ_VAL(copyString("parameters", 10)), NUMBER_VAL((double)stats.totalParameters));
    dictSet(d, OBJ_VAL(copyString("output_bytes", 12)), NUMBER_VAL((double)stats.outputBytes));
    dictSet(d, OBJ_VAL(copyString("duration_ms", 11)), NUMBER_VAL(stats.durationMs));
    dictSet(d, OBJ_VAL(copyString("lora_fused", 10)), BOOL_VAL(loraPath != NULL));
    dictSet(d, OBJ_VAL(copyString("num_shards", 10)), NUMBER_VAL(stats.numShards));
    pop();
    return OBJ_VAL(d);
}

Value safetensorsFromRmdlNative(int argCount, Value* args) {
    return rmdlToSafetensorsNative(argCount, args);
}

#include "rudy/ai_model_format.h"
#include "rudy/ai_generation.h"
#include "rudy/ai_training.h"
#include "rudy/autograd.h"
#include "rudy/memory.h"
#include "rudy/nn.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#endif

static inline ObjString* keyStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

static uint32_t calcChecksum(const void* data, size_t len) {
    const uint8_t* bytes = (const uint8_t*)data;
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < len; i++) {
        a = (a + bytes[i]) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

// ============================================================================
// 1. Model Serialization (.rmdl Binary Container)
// ============================================================================

typedef struct {
    char name[128];
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t totalElements;
    uint64_t offset;
    ObjTensor* tensor;
} SerializedTensor;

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
} SerializedLayer;

static uint32_t parsePrecisionFlag(const char* ps) {
    if (ps == NULL) return RMDL_FLAG_FP64;
    if (strcmp(ps, "bit1") == 0 || strcmp(ps, "1bit") == 0 || strcmp(ps, "binary") == 0) return RMDL_FLAG_BIT1;
    if (strcmp(ps, "ternary") == 0 || strcmp(ps, "bit1.58") == 0 || strcmp(ps, "1.58bit") == 0) return RMDL_FLAG_TERNARY;
    if (strcmp(ps, "int4") == 0 || strcmp(ps, "qint4") == 0) return RMDL_FLAG_INT4;
    if (strcmp(ps, "int8") == 0 || strcmp(ps, "qint8") == 0) return RMDL_FLAG_INT8;
    if (strcmp(ps, "fp32") == 0 || strcmp(ps, "float32") == 0 || strcmp(ps, "float") == 0) return RMDL_FLAG_FP32;
    return RMDL_FLAG_FP64;
}

bool rmdlExportModel(ObjDict* model, const char* filepath, ObjDict* extraMeta) {
    return rmdlExportModelEx(model, filepath, extraMeta, 0);
}

bool rmdlExportModelEx(ObjDict* model, const char* filepath, ObjDict* extraMeta, uint32_t flags) {
    if (model == NULL || filepath == NULL) return false;

    // Resolve quantization/precision flags from extraMeta if not explicitly specified
    if (flags == 0 && extraMeta != NULL) {
        Value qVal;
        if (dictGetByCString(extraMeta, "quantize", &qVal) ||
            dictGetByCString(extraMeta, "precision", &qVal) ||
            dictGetByCString(extraMeta, "format", &qVal)) {
            if (IS_STRING(qVal)) {
                flags = parsePrecisionFlag(AS_CSTRING(qVal));
            }
        }
    }
    if (flags == 0) {
        flags = RMDL_FLAG_FP64;
    }

    // Collect layers from Sequential or single layer
    ObjList* layersList = NULL;
    Value layersVal;
    if (dictGetByCString(model, "layers", &layersVal) && IS_LIST(layersVal)) {
        layersList = AS_LIST(layersVal);
    }

    int layerCount = layersList ? layersList->items.count : 1;
    SerializedLayer* sLayers = (SerializedLayer*)calloc((size_t)layerCount, sizeof(SerializedLayer));
    if (sLayers == NULL) return false;

    SerializedTensor sTensors[256];
    int tensorCount = 0;
    uint64_t currentOffset = 0;

    for (int i = 0; i < layerCount; i++) {
        ObjDict* lDict = NULL;
        if (layersList) {
            if (IS_DICT(layersList->items.values[i])) {
                lDict = AS_DICT(layersList->items.values[i]);
            }
        } else {
            lDict = model;
        }

        sLayers[i].weightTensorIdx = -1;
        sLayers[i].biasTensorIdx = -1;
        sLayers[i].meanTensorIdx = -1;
        sLayers[i].varTensorIdx = -1;
        sLayers[i].eps = 1e-5;
        sLayers[i].momentum = 0.1;

        if (lDict == NULL) continue;

        Value tVal;
        if (dictGetByCString(lDict, "type", &tVal) && IS_STRING(tVal)) {
            strncpy(sLayers[i].typeName, AS_CSTRING(tVal), sizeof(sLayers[i].typeName) - 1);
        } else {
            strcpy(sLayers[i].typeName, "Unknown");
        }

        Value inF, outF, epsV, momV, dropV, dimV, latV, ntV;
        if (dictGetByCString(lDict, "in_features", &inF) && IS_NUMBER(inF)) {
            sLayers[i].inFeatures = (int32_t)AS_NUMBER(inF);
        } else if (dictGetByCString(lDict, "dim", &dimV) && IS_NUMBER(dimV)) {
            sLayers[i].inFeatures = sLayers[i].outFeatures = (int32_t)AS_NUMBER(dimV);
        } else if (dictGetByCString(lDict, "latent_dim", &latV) && IS_NUMBER(latV)) {
            sLayers[i].inFeatures = (int32_t)AS_NUMBER(latV);
        }
        if (dictGetByCString(lDict, "out_features", &outF) && IS_NUMBER(outF)) {
            sLayers[i].outFeatures = (int32_t)AS_NUMBER(outF);
        } else if (dictGetByCString(lDict, "num_tools", &ntV) && IS_NUMBER(ntV)) {
            sLayers[i].outFeatures = (int32_t)AS_NUMBER(ntV);
        }
        if (dictGetByCString(lDict, "eps", &epsV) && IS_NUMBER(epsV)) {
            sLayers[i].eps = AS_NUMBER(epsV);
        }
        if (dictGetByCString(lDict, "momentum", &momV) && IS_NUMBER(momV)) {
            sLayers[i].momentum = AS_NUMBER(momV);
        }
        if (dictGetByCString(lDict, "p", &dropV) && IS_NUMBER(dropV)) {
            sLayers[i].dropoutP = AS_NUMBER(dropV);
        }

        // Check bound tensors across standard and frontier layer architectures
        static const char* kSlot0[] = {"weight", "w_gate", "w_real", "w_word", "w_q", "w_router", "enc_w", "q_proj", NULL};
        static const char* kSlot1[] = {"bias", "w_imag", "w_ngram", "w_k", "proj_w", "kv_a_proj", NULL};
        static const char* kSlot2[] = {"running_mean", "w_v", "pred_w", "kv_b_proj", NULL};
        static const char* kSlot3[] = {"running_var", "w_out", "w_beta", "out_proj", NULL};
        const char** allSlots[] = {kSlot0, kSlot1, kSlot2, kSlot3};

        int* tensorIndices[] = {
            &sLayers[i].weightTensorIdx,
            &sLayers[i].biasTensorIdx,
            &sLayers[i].meanTensorIdx,
            &sLayers[i].varTensorIdx
        };

        for (int k = 0; k < 4; k++) {
            for (int s = 0; allSlots[k][s] != NULL; s++) {
                Value tensorVal;
                if (dictGetByCString(lDict, allSlots[k][s], &tensorVal) && IS_TENSOR(tensorVal)) {
                    ObjTensor* t = AS_TENSOR(tensorVal);
                    if (tensorCount < 256) {
                        snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name),
                                 "layer_%d_%s", i, allSlots[k][s]);
                        sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                        for (int d = 0; d < t->ndim && d < 8; d++) {
                            sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                        }
                        sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                        sTensors[tensorCount].offset = currentOffset;
                        sTensors[tensorCount].tensor = t;

                        *tensorIndices[k] = tensorCount;
                        currentOffset += (uint64_t)t->totalElements;
                        tensorCount++;

                        if (k == 1) sLayers[i].hasBias = 1;
                        break;
                    }
                }
            }
        }

        // Generic fallback: inspect layer parameters list for any unassigned slots
        Value pListVal;
        if (dictGetByCString(lDict, "parameters", &pListVal) && IS_LIST(pListVal)) {
            ObjList* pl = AS_LIST(pListVal);
            int slotIdx = 0;
            for (int p = 0; p < pl->items.count && slotIdx < 4; p++) {
                if (IS_TENSOR(pl->items.values[p])) {
                    ObjTensor* t = AS_TENSOR(pl->items.values[p]);
                    bool alreadyBound = false;
                    for (int k = 0; k < 4; k++) {
                        if (*tensorIndices[k] >= 0 && sTensors[*tensorIndices[k]].tensor == t) {
                            alreadyBound = true;
                            break;
                        }
                    }
                    if (!alreadyBound) {
                        while (slotIdx < 4 && *tensorIndices[slotIdx] != -1) slotIdx++;
                        if (slotIdx < 4 && tensorCount < 256) {
                            snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name),
                                     "layer_%d_param_%d", i, p);
                            sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                            for (int d = 0; d < t->ndim && d < 8; d++) {
                                sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                            }
                            sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                            sTensors[tensorCount].offset = currentOffset;
                            sTensors[tensorCount].tensor = t;

                            *tensorIndices[slotIdx] = tensorCount;
                            currentOffset += (uint64_t)t->totalElements;
                            tensorCount++;
                            slotIdx++;
                        }
                    }
                }
            }
        }
    }

    FILE* f = fopen(filepath, "wb");
    if (!f) {
        free(sLayers);
        return false;
    }

    // Build metadata payload
    char metaBuf[1024];
    int metaLen = snprintf(metaBuf, sizeof(metaBuf),
        "framework=RudyLang;version=%s;architecture=%s;format=RMDL_V1",
        RUDY_VERSION, layersList ? "Sequential" : "Module");
    if (extraMeta != NULL) {
        // Append custom user metadata
        for (int i = 0; i < extraMeta->capacity; i++) {
            if (extraMeta->entries[i].isOccupied && IS_STRING(extraMeta->entries[i].key)) {
                const char* k = AS_CSTRING(extraMeta->entries[i].key);
                if (IS_STRING(extraMeta->entries[i].value)) {
                    metaLen += snprintf(metaBuf + metaLen, sizeof(metaBuf) - (size_t)metaLen,
                                        ";%s=%s", k, AS_CSTRING(extraMeta->entries[i].value));
                }
            }
        }
    }

    uint32_t graphLen = (uint32_t)(layerCount * sizeof(SerializedLayer) +
                                   tensorCount * (sizeof(uint32_t) * 2 + 128 + 8 * 8 + 8 * 2));
    uint64_t weightsLen = 0;
    if (flags & RMDL_FLAG_BIT1) {
        for (int t = 0; t < tensorCount; t++) weightsLen += ((sTensors[t].totalElements + 7) / 8) + sizeof(float);
    } else if (flags & RMDL_FLAG_TERNARY) {
        for (int t = 0; t < tensorCount; t++) weightsLen += ((sTensors[t].totalElements + 3) / 4) + sizeof(float);
    } else if (flags & RMDL_FLAG_INT4) {
        for (int t = 0; t < tensorCount; t++) weightsLen += ((sTensors[t].totalElements + 1) / 2) + sizeof(float);
    } else if (flags & RMDL_FLAG_INT8) {
        for (int t = 0; t < tensorCount; t++) weightsLen += sTensors[t].totalElements * sizeof(int8_t) + sizeof(float);
    } else if (flags & RMDL_FLAG_FP32) {
        weightsLen = currentOffset * sizeof(float);
    } else {
        weightsLen = currentOffset * sizeof(double);
    }

    RmdlHeader header;
    memset(&header, 0, sizeof(header));
    memcpy(header.magic, RMDL_MAGIC, 4);
    header.version = RMDL_VERSION;
    header.flags = flags;
    header.timestamp = (uint64_t)time(NULL);
    header.layerCount = (uint32_t)layerCount;
    header.tensorCount = (uint32_t)tensorCount;
    header.totalElements = currentOffset;
    header.metadataLen = (uint32_t)metaLen;
    header.graphLen = graphLen;
    header.weightsLen = weightsLen;
    header.checksum = calcChecksum(metaBuf, (size_t)metaLen);

    fwrite(&header, sizeof(RmdlHeader), 1, f);
    fwrite(metaBuf, 1, (size_t)metaLen, f);
    fwrite(sLayers, sizeof(SerializedLayer), (size_t)layerCount, f);

    // Write tensor descriptor table
    for (int t = 0; t < tensorCount; t++) {
        uint32_t nameLen = (uint32_t)strlen(sTensors[t].name);
        fwrite(&nameLen, sizeof(uint32_t), 1, f);
        fwrite(sTensors[t].name, 1, (size_t)nameLen, f);
        fwrite(&sTensors[t].ndim, sizeof(uint32_t), 1, f);
        fwrite(sTensors[t].shape, sizeof(uint64_t), 8, f);
        fwrite(&sTensors[t].totalElements, sizeof(uint64_t), 1, f);
        fwrite(&sTensors[t].offset, sizeof(uint64_t), 1, f);
    }

    // Write weights stream according to flags
    if (flags & RMDL_FLAG_BIT1) {
        for (int t = 0; t < tensorCount; t++) {
            ObjTensor* tens = sTensors[t].tensor;
            double sumAbs = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) sumAbs += fabs(tens->data[i]);
            float scale = (tens->totalElements > 0) ? (float)(sumAbs / (double)tens->totalElements) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            for (int64_t i = 0; i < tens->totalElements; i += 8) {
                uint8_t b = 0;
                for (int bit = 0; bit < 8 && i + bit < tens->totalElements; bit++) {
                    if (tens->data[i + bit] >= 0.0) b |= (uint8_t)(1 << bit);
                }
                fputc(b, f);
            }
        }
    } else if (flags & RMDL_FLAG_TERNARY) {
        for (int t = 0; t < tensorCount; t++) {
            ObjTensor* tens = sTensors[t].tensor;
            double sumAbs = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) sumAbs += fabs(tens->data[i]);
            float scale = (tens->totalElements > 0) ? (float)((sumAbs / (double)tens->totalElements) + 1e-7) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            double invScale = (scale > 1e-12f) ? (1.0 / (double)scale) : 1.0;
            for (int64_t i = 0; i < tens->totalElements; i += 4) {
                uint8_t b = 0;
                for (int p = 0; p < 4 && i + p < tens->totalElements; p++) {
                    double sc = tens->data[i + p] * invScale;
                    uint8_t code = (sc > 0.5) ? 1 : ((sc < -0.5) ? 2 : 0);
                    b |= (uint8_t)(code << (p * 2));
                }
                fputc(b, f);
            }
        }
    } else if (flags & RMDL_FLAG_INT4) {
        for (int t = 0; t < tensorCount; t++) {
            ObjTensor* tens = sTensors[t].tensor;
            double maxVal = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) {
                double v = fabs(tens->data[i]);
                if (v > maxVal) maxVal = v;
            }
            float scale = (maxVal > 1e-12) ? (float)(maxVal / 7.0) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            double invScale = (scale > 1e-12f) ? (1.0 / (double)scale) : 1.0;

            uint8_t chunk[512];
            int64_t total = tens->totalElements;
            int64_t i = 0;
            while (i < total) {
                int cCount = 0;
                while (i < total && cCount < 512) {
                    int q0 = (int)round(tens->data[i++] * invScale);
                    int q1 = (i < total) ? (int)round(tens->data[i++] * invScale) : 0;
                    if (q0 > 7) q0 = 7; else if (q0 < -8) q0 = -8;
                    if (q1 > 7) q1 = 7; else if (q1 < -8) q1 = -8;
                    chunk[cCount++] = (uint8_t)(((q0 & 0x0F) << 4) | (q1 & 0x0F));
                }
                fwrite(chunk, 1, (size_t)cCount, f);
            }
        }
    } else if (flags & RMDL_FLAG_INT8) {
        for (int t = 0; t < tensorCount; t++) {
            ObjTensor* tens = sTensors[t].tensor;
            double maxVal = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) {
                double v = fabs(tens->data[i]);
                if (v > maxVal) maxVal = v;
            }
            float scale = (maxVal > 1e-12) ? (float)(maxVal / 127.0) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            double invScale = (scale > 1e-12f) ? (1.0 / (double)scale) : 1.0;
            int8_t chunk[1024];
            int64_t remaining = tens->totalElements;
            int64_t offset = 0;
            while (remaining > 0) {
                int64_t toWrite = remaining < 1024 ? remaining : 1024;
                for (int64_t k = 0; k < toWrite; k++) {
                    int q = (int)round(tens->data[offset + k] * invScale);
                    chunk[k] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
                }
                fwrite(chunk, sizeof(int8_t), (size_t)toWrite, f);
                offset += toWrite;
                remaining -= toWrite;
            }
        }
    } else if (flags & RMDL_FLAG_FP32) {
        float chunk[1024];
        for (int t = 0; t < tensorCount; t++) {
            ObjTensor* tens = sTensors[t].tensor;
            int64_t remaining = tens->totalElements;
            int64_t offset = 0;
            while (remaining > 0) {
                int64_t toWrite = remaining < 1024 ? remaining : 1024;
                for (int64_t k = 0; k < toWrite; k++) {
                    chunk[k] = (float)tens->data[offset + k];
                }
                fwrite(chunk, sizeof(float), (size_t)toWrite, f);
                offset += toWrite;
                remaining -= toWrite;
            }
        }
    } else {
        // FP64 default
        for (int t = 0; t < tensorCount; t++) {
            ObjTensor* tens = sTensors[t].tensor;
            fwrite(tens->data, sizeof(double), (size_t)tens->totalElements, f);
        }
    }

    // Write trailer signature
    fwrite(RMDL_TRAILER, 1, 4, f);

    fclose(f);
    free(sLayers);
    return true;
}

// ============================================================================
// 2. Model Deserialization & Inference Graph Loading (.rmdl)
// ============================================================================

Value rmdlLoadModel(const char* filepath) {
    if (filepath == NULL) return NONE_VAL;

    FILE* f = fopen(filepath, "rb");
    if (!f) {
        runtimeError("Could not open Rudy model file: '%s'", filepath);
        return NONE_VAL;
    }
    char* streamBuf = (char*)malloc(2 * 1024 * 1024);
    if (streamBuf) setvbuf(f, streamBuf, _IOFBF, 2 * 1024 * 1024);

    RmdlHeader header;
    if (fread(&header, sizeof(RmdlHeader), 1, f) != 1) {
        fclose(f);
        runtimeError("Failed to read header from model file '%s'", filepath);
        return NONE_VAL;
    }

    if (memcmp(header.magic, RMDL_MAGIC, 4) != 0) {
        fclose(f);
        runtimeError("Invalid model format in '%s': expected magic 'RMDL'", filepath);
        return NONE_VAL;
    }

    // Read metadata
    char* metaBuf = (char*)malloc((size_t)header.metadataLen + 1);
    if (metaBuf && header.metadataLen > 0) {
        fread(metaBuf, 1, (size_t)header.metadataLen, f);
        metaBuf[header.metadataLen] = '\0';
    }

    // Read graph layers
    SerializedLayer* sLayers = (SerializedLayer*)malloc(header.layerCount * sizeof(SerializedLayer));
    if (sLayers == NULL || fread(sLayers, sizeof(SerializedLayer), header.layerCount, f) != header.layerCount) {
        if (metaBuf) free(metaBuf);
        if (sLayers) free(sLayers);
        fclose(f);
        runtimeError("Corrupted layer graph in model file '%s'", filepath);
        return NONE_VAL;
    }

    // Read tensor table
    SerializedTensor* sTensors = (SerializedTensor*)malloc(header.tensorCount * sizeof(SerializedTensor));
    if (sTensors == NULL) {
        if (metaBuf) free(metaBuf);
        free(sLayers);
        fclose(f);
        return NONE_VAL;
    }

    for (uint32_t t = 0; t < header.tensorCount; t++) {
        uint32_t nameLen = 0;
        if (fread(&nameLen, sizeof(uint32_t), 1, f) != 1 || nameLen >= sizeof(sTensors[t].name)) {
            break;
        }
        fread(sTensors[t].name, 1, (size_t)nameLen, f);
        sTensors[t].name[nameLen] = '\0';
        fread(&sTensors[t].ndim, sizeof(uint32_t), 1, f);
        fread(sTensors[t].shape, sizeof(uint64_t), 8, f);
        fread(&sTensors[t].totalElements, sizeof(uint64_t), 1, f);
        fread(&sTensors[t].offset, sizeof(uint64_t), 1, f);
    }

    // Instantiate and stream tensors directly into heap memory (Zero-Copy intermediate buffer)
    ObjTensor** loadedTensors = (ObjTensor**)malloc(header.tensorCount * sizeof(ObjTensor*));
    if (loadedTensors == NULL && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        free(sLayers);
        free(sTensors);
        fclose(f);
        return NONE_VAL;
    }

    bool streamError = false;
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        int64_t shape[8];
        for (uint32_t d = 0; d < sTensors[t].ndim && d < 8; d++) {
            shape[d] = (int64_t)sTensors[t].shape[d];
        }
        loadedTensors[t] = newTensor((int)sTensors[t].ndim, shape);
        push(OBJ_VAL(loadedTensors[t]));

        if (header.flags & RMDL_FLAG_BIT1) {
            float scale = 1.0f;
            if (fread(&scale, sizeof(float), 1, f) != 1) { streamError = true; break; }
            double dScale = (double)scale;
            int64_t total = (int64_t)sTensors[t].totalElements;
            for (int64_t i = 0; i < total; i += 8) {
                int c = fgetc(f);
                if (c == EOF) { streamError = true; break; }
                uint8_t b = (uint8_t)c;
                for (int bit = 0; bit < 8 && i + bit < total; bit++) {
                    double sign = (b & (1 << bit)) ? 1.0 : -1.0;
                    loadedTensors[t]->data[i + bit] = sign * dScale;
                }
            }
        } else if (header.flags & RMDL_FLAG_TERNARY) {
            float scale = 1.0f;
            if (fread(&scale, sizeof(float), 1, f) != 1) { streamError = true; break; }
            double dScale = (double)scale;
            int64_t total = (int64_t)sTensors[t].totalElements;
            for (int64_t i = 0; i < total; i += 4) {
                int c = fgetc(f);
                if (c == EOF) { streamError = true; break; }
                uint8_t b = (uint8_t)c;
                for (int p = 0; p < 4 && i + p < total; p++) {
                    uint8_t code = (uint8_t)((b >> (p * 2)) & 0x03);
                    double val = (code == 1) ? 1.0 : ((code == 2) ? -1.0 : 0.0);
                    loadedTensors[t]->data[i + p] = val * dScale;
                }
            }
        } else if (header.flags & RMDL_FLAG_INT4) {
            float scale = 1.0f;
            if (fread(&scale, sizeof(float), 1, f) != 1) {
                streamError = true;
                break;
            }
            double dScale = (double)scale;
            uint8_t chunk[512];
            int64_t total = (int64_t)sTensors[t].totalElements;
            int64_t i = 0;
            while (i < total) {
                int64_t pairsToRead = (total - i + 1) / 2;
                if (pairsToRead > 512) pairsToRead = 512;
                if (fread(chunk, 1, (size_t)pairsToRead, f) != (size_t)pairsToRead) {
                    streamError = true;
                    break;
                }
                for (int64_t k = 0; k < pairsToRead && i < total; k++) {
                    uint8_t b = chunk[k];
                    int8_t q0 = (int8_t)((b >> 4) & 0x0F);
                    if (q0 >= 8) q0 = (int8_t)(q0 - 16);
                    loadedTensors[t]->data[i++] = (double)q0 * dScale;
                    if (i < total) {
                        int8_t q1 = (int8_t)(b & 0x0F);
                        if (q1 >= 8) q1 = (int8_t)(q1 - 16);
                        loadedTensors[t]->data[i++] = (double)q1 * dScale;
                    }
                }
            }
        } else if (header.flags & RMDL_FLAG_INT8) {
            float scale = 1.0f;
            if (fread(&scale, sizeof(float), 1, f) != 1) {
                streamError = true;
                break;
            }
            double dScale = (double)scale;
            int8_t chunk[65536];
            int64_t remaining = (int64_t)sTensors[t].totalElements;
            int64_t offset = 0;
            while (remaining > 0) {
                int64_t toRead = remaining < 65536 ? remaining : 65536;
                if (fread(chunk, sizeof(int8_t), (size_t)toRead, f) != (size_t)toRead) {
                    streamError = true;
                    break;
                }
#if defined(__AVX2__) || defined(_M_X64) || defined(__x86_64__)
                int64_t k = 0;
                __m256d vdScale = _mm256_set1_pd(dScale);
                for (; k + 8 <= toRead; k += 8) {
                    __m128i i8 = _mm_loadl_epi64((const __m128i*)(chunk + k));
                    __m256i i32 = _mm256_cvtepi8_epi32(i8);
                    __m128i lo32 = _mm256_castsi256_si128(i32);
                    __m256d dLo = _mm256_cvtepi32_pd(lo32);
                    __m128i hi32 = _mm256_extracti128_si256(i32, 1);
                    __m256d dHi = _mm256_cvtepi32_pd(hi32);
                    _mm256_storeu_pd(&loadedTensors[t]->data[offset + k], _mm256_mul_pd(dLo, vdScale));
                    _mm256_storeu_pd(&loadedTensors[t]->data[offset + k + 4], _mm256_mul_pd(dHi, vdScale));
                }
                for (; k < toRead; k++) {
                    loadedTensors[t]->data[offset + k] = (double)chunk[k] * dScale;
                }
#else
                for (int64_t k = 0; k < toRead; k++) {
                    loadedTensors[t]->data[offset + k] = (double)chunk[k] * dScale;
                }
#endif
                offset += toRead;
                remaining -= toRead;
            }
        } else if (header.flags & RMDL_FLAG_FP32) {
            float chunk[16384];
            int64_t remaining = (int64_t)sTensors[t].totalElements;
            int64_t offset = 0;
            while (remaining > 0) {
                int64_t toRead = remaining < 16384 ? remaining : 16384;
                if (fread(chunk, sizeof(float), (size_t)toRead, f) != (size_t)toRead) {
                    streamError = true;
                    break;
                }
#if defined(__AVX2__) || defined(_M_X64) || defined(__x86_64__)
                int64_t k = 0;
                for (; k + 4 <= toRead; k += 4) {
                    __m128 f4 = _mm_loadu_ps(&chunk[k]);
                    __m256d d4 = _mm256_cvtps_pd(f4);
                    _mm256_storeu_pd(&loadedTensors[t]->data[offset + k], d4);
                }
                for (; k < toRead; k++) {
                    loadedTensors[t]->data[offset + k] = (double)chunk[k];
                }
#else
                for (int64_t k = 0; k < toRead; k++) {
                    loadedTensors[t]->data[offset + k] = (double)chunk[k];
                }
#endif
                offset += toRead;
                remaining -= toRead;
            }
        } else {
            // FP64: Direct streaming read into destination tensor buffer
            size_t nRead = fread(loadedTensors[t]->data, sizeof(double), (size_t)sTensors[t].totalElements, f);
            if (nRead != (size_t)sTensors[t].totalElements) {
                streamError = true;
                break;
            }
        }
    }

    if (streamError) {
        if (metaBuf) free(metaBuf);
        free(sLayers);
        free(sTensors);
        free(loadedTensors);
        if (streamBuf) free(streamBuf);
        fclose(f);
        runtimeError("Corrupted weights payload in model file '%s'", filepath);
        return NONE_VAL;
    }

    char trailer[4];
    if (fread(trailer, 1, 4, f) != 4 || memcmp(trailer, RMDL_TRAILER, 4) != 0) {
        // Warning on missing trailer, but still proceed if payload intact
    }
    if (streamBuf) free(streamBuf);
    fclose(f);

    // Reconstruct neural network model dictionary
    ObjList* layersList = newList();
    push(OBJ_VAL(layersList));

    ObjList* allParameters = newList();
    push(OBJ_VAL(allParameters));

    for (uint32_t i = 0; i < header.layerCount; i++) {
        ObjDict* layer = newDict();
        push(OBJ_VAL(layer));

        dictSet(layer, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr(sLayers[i].typeName)));
        if (sLayers[i].inFeatures > 0) {
            dictSet(layer, OBJ_VAL(keyStr("in_features")), INT_VAL(sLayers[i].inFeatures));
            dictSet(layer, OBJ_VAL(keyStr("dim")), INT_VAL(sLayers[i].inFeatures));
            dictSet(layer, OBJ_VAL(keyStr("latent_dim")), INT_VAL(sLayers[i].inFeatures));
        }
        if (sLayers[i].outFeatures > 0) {
            dictSet(layer, OBJ_VAL(keyStr("out_features")), INT_VAL(sLayers[i].outFeatures));
            dictSet(layer, OBJ_VAL(keyStr("num_tools")), INT_VAL(sLayers[i].outFeatures));
        }
        if (sLayers[i].eps > 0) {
            dictSet(layer, OBJ_VAL(keyStr("eps")), NUMBER_VAL(sLayers[i].eps));
        }
        if (sLayers[i].momentum > 0) {
            dictSet(layer, OBJ_VAL(keyStr("momentum")), NUMBER_VAL(sLayers[i].momentum));
        }
        if (sLayers[i].dropoutP > 0) {
            dictSet(layer, OBJ_VAL(keyStr("p")), NUMBER_VAL(sLayers[i].dropoutP));
        }

        ObjList* layerParams = newList();
        push(OBJ_VAL(layerParams));

        static const char* kSlots[][8] = {
            {"weight", "w_gate", "w_real", "w_word", "w_q", "w_router", "enc_w", "q_proj"},
            {"bias", "w_imag", "w_ngram", "w_k", "proj_w", "kv_a_proj", NULL, NULL},
            {"running_mean", "w_v", "pred_w", "kv_b_proj", NULL, NULL, NULL, NULL},
            {"running_var", "w_out", "w_beta", "out_proj", NULL, NULL, NULL, NULL}
        };
        int sIdxs[4] = { sLayers[i].weightTensorIdx, sLayers[i].biasTensorIdx, sLayers[i].meanTensorIdx, sLayers[i].varTensorIdx };
        for (int sk = 0; sk < 4; sk++) {
            int tIdx = sIdxs[sk];
            if (tIdx >= 0 && (uint32_t)tIdx < header.tensorCount) {
                ObjTensor* wt = loadedTensors[tIdx];
                for (int si = 0; si < 8 && kSlots[sk][si] != NULL; si++) {
                    dictSet(layer, OBJ_VAL(keyStr(kSlots[sk][si])), OBJ_VAL(wt));
                }
                listAppend(layerParams, OBJ_VAL(wt));
                listAppend(allParameters, OBJ_VAL(wt));
            }
        }

        dictSet(layer, OBJ_VAL(keyStr("parameters")), OBJ_VAL(layerParams));
        pop(); // layerParams

        listAppend(layersList, OBJ_VAL(layer));
        pop(); // layer
    }

    ObjDict* rootModel = newDict();
    push(OBJ_VAL(rootModel));
    dictSet(rootModel, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Sequential")));
    dictSet(rootModel, OBJ_VAL(keyStr("layers")), OBJ_VAL(layersList));
    dictSet(rootModel, OBJ_VAL(keyStr("parameters")), OBJ_VAL(allParameters));
    dictSet(rootModel, OBJ_VAL(keyStr("device")), OBJ_VAL(keyStr("cpu")));
    dictSet(rootModel, OBJ_VAL(keyStr("training")), BOOL_VAL(false));
    const char* precName = (header.flags & RMDL_FLAG_BIT1) ? "bit1" :
                           ((header.flags & RMDL_FLAG_TERNARY) ? "ternary" :
                           ((header.flags & RMDL_FLAG_INT4) ? "int4" :
                           ((header.flags & RMDL_FLAG_INT8) ? "int8" :
                           ((header.flags & RMDL_FLAG_FP32) ? "fp32" : "fp64"))));
    dictSet(rootModel, OBJ_VAL(keyStr("precision")), OBJ_VAL(keyStr(precName)));

    if (metaBuf != NULL) {
        dictSet(rootModel, OBJ_VAL(keyStr("metadata")), OBJ_VAL(keyStr(metaBuf)));
        free(metaBuf);
    }

    Value resultModel = OBJ_VAL(rootModel);

    // Pop rootModel, allParameters, layersList, and all loadedTensors
    pop(); // rootModel
    pop(); // allParameters
    pop(); // layersList
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        pop();
    }

    free(loadedTensors);
    free(sLayers);
    free(sTensors);

    return resultModel;
}

// ============================================================================
// 3. Model Inspection Info API
// ============================================================================

Value rmdlGetModelInfo(const char* filepath) {
    if (filepath == NULL) return NONE_VAL;

    FILE* f = fopen(filepath, "rb");
    if (!f) return NONE_VAL;

    RmdlHeader header;
    if (fread(&header, sizeof(RmdlHeader), 1, f) != 1 || memcmp(header.magic, RMDL_MAGIC, 4) != 0) {
        fclose(f);
        return NONE_VAL;
    }

    char* metaBuf = (char*)malloc((size_t)header.metadataLen + 1);
    if (metaBuf && header.metadataLen > 0) {
        fread(metaBuf, 1, (size_t)header.metadataLen, f);
        metaBuf[header.metadataLen] = '\0';
    }
    fclose(f);

    ObjDict* info = newDict();
    push(OBJ_VAL(info));
    dictSet(info, OBJ_VAL(keyStr("magic")), OBJ_VAL(keyStr("RMDL")));
    dictSet(info, OBJ_VAL(keyStr("version")), INT_VAL(header.version));
    dictSet(info, OBJ_VAL(keyStr("flags")), INT_VAL(header.flags));
    const char* precName = (header.flags & RMDL_FLAG_BIT1) ? "bit1" :
                           ((header.flags & RMDL_FLAG_TERNARY) ? "ternary" :
                           ((header.flags & RMDL_FLAG_INT4) ? "int4" :
                           ((header.flags & RMDL_FLAG_INT8) ? "int8" :
                           ((header.flags & RMDL_FLAG_FP32) ? "fp32" : "fp64"))));
    dictSet(info, OBJ_VAL(keyStr("precision")), OBJ_VAL(keyStr(precName)));
    dictSet(info, OBJ_VAL(keyStr("layer_count")), INT_VAL(header.layerCount));
    dictSet(info, OBJ_VAL(keyStr("tensor_count")), INT_VAL(header.tensorCount));
    dictSet(info, OBJ_VAL(keyStr("total_parameters")), NUMBER_VAL((double)header.totalElements));
    dictSet(info, OBJ_VAL(keyStr("weights_bytes")), NUMBER_VAL((double)header.weightsLen));
    dictSet(info, OBJ_VAL(keyStr("timestamp")), NUMBER_VAL((double)header.timestamp));

    if (metaBuf) {
        dictSet(info, OBJ_VAL(keyStr("metadata_raw")), OBJ_VAL(keyStr(metaBuf)));
        free(metaBuf);
    }

    return pop();
}

// ============================================================================
// 4. Native Rudy Bindings (torch.export_model, torch.load_model, etc.)
// ============================================================================

Value torchExportModelNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_STRING(args[1])) {
        runtimeError("torch.export_model(model, filepath, [meta_dict], [precision]) requires model dict and string path.");
        return BOOL_VAL(false);
    }
    ObjDict* model = AS_DICT(args[0]);
    const char* filepath = AS_CSTRING(args[1]);
    ObjDict* meta = NULL;
    uint32_t flags = 0;

    if (argCount >= 3) {
        if (IS_DICT(args[2])) {
            meta = AS_DICT(args[2]);
            if (argCount >= 4 && IS_STRING(args[3])) {
                flags = parsePrecisionFlag(AS_CSTRING(args[3]));
            }
        } else if (IS_STRING(args[2])) {
            flags = parsePrecisionFlag(AS_CSTRING(args[2]));
        }
    }

    bool ok = rmdlExportModelEx(model, filepath, meta, flags);
    return BOOL_VAL(ok);
}

Value torchLoadModelNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.load_model(filepath) requires a string path.");
        return NONE_VAL;
    }
    return rmdlLoadModel(AS_CSTRING(args[0]));
}

Value torchModelInfoNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.model_info(filepath) requires a string path.");
        return NONE_VAL;
    }
    return rmdlGetModelInfo(AS_CSTRING(args[0]));
}

// ============================================================================
// 5. CLI Execution & Inspection (`rudy run-model` and `rudy model`)
// ============================================================================

int handleModelCommand(int argc, const char** argv) {
    if (argc < 3) {
        printf("Usage: rudy model <info|run> <file.rmdl> [options]\n"
               "       rudy run-model <file.rmdl> [--prompt <text>] [--bench]\n\n"
               "Options:\n"
               "  info <file>        Inspect model architecture, parameters and layers\n"
               "  run <file>         Load model and execute forward inference\n"
               "  --prompt <text>    Generate text response from natural language prompt\n"
               "  --bench            Benchmark forward pass latency (1,000 iterations)\n");
        return 0;
    }

    const char* subCmd = argv[1];
    const char* modelPath = argv[2];
    bool isInfo = (strcmp(subCmd, "info") == 0);
    bool isRun = (strcmp(subCmd, "run") == 0 || strcmp(subCmd, "run-model") == 0);

    if (strcmp(subCmd, "model") == 0 && argc >= 4) {
        if (strcmp(argv[2], "info") == 0) { isInfo = true; modelPath = argv[3]; }
        else if (strcmp(argv[2], "run") == 0) { isRun = true; modelPath = argv[3]; }
    }

    if (isInfo) {
        FILE* f = fopen(modelPath, "rb");
        if (!f) {
            fprintf(stderr, "Error: Cannot open model file '%s'\n", modelPath);
            return 1;
        }
        RmdlHeader h;
        if (fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, RMDL_MAGIC, 4) != 0) {
            fprintf(stderr, "Error: '%s' is not a valid Rudy Binary Model (.rmdl)\n", modelPath);
            fclose(f);
            return 1;
        }

        const char* precStr = (h.flags & RMDL_FLAG_BIT1) ? "1-Bit Binary {-1, +1}" :
                              ((h.flags & RMDL_FLAG_TERNARY) ? "1.58-Bit Ternary {-1, 0, +1}" :
                              ((h.flags & RMDL_FLAG_INT4) ? "INT4 Nibble Quantized" :
                              ((h.flags & RMDL_FLAG_INT8) ? "INT8 Quantized" :
                              ((h.flags & RMDL_FLAG_FP32) ? "FP32 Single Precision" : "FP64 Double Precision"))));
        printf("======================================================================\n"
               "              Rudy Binary AI Model Inspector (.rmdl)                  \n"
               "======================================================================\n"
               "  Model File      : %s\n"
               "  Format Magic    : %c%c%c%c (version %u)\n"
               "  Layer Count     : %u layers\n"
               "  Tensor Weights  : %u tensors (%llu total scalar parameters)\n"
               "  Weights Size    : %.2f KB (%s binary stream)\n"
               "----------------------------------------------------------------------\n",
               modelPath, h.magic[0], h.magic[1], h.magic[2], h.magic[3], h.version,
               h.layerCount, h.tensorCount, (unsigned long long)h.totalElements,
               (double)h.weightsLen / 1024.0, precStr);

        if (h.layerCount > 0) {
            fseek(f, sizeof(RmdlHeader) + h.metadataLen, SEEK_SET);
            SerializedLayer* layers = (SerializedLayer*)malloc(h.layerCount * sizeof(SerializedLayer));
            if (layers && fread(layers, sizeof(SerializedLayer), h.layerCount, f) == h.layerCount) {
                printf("Computational Layers:\n");
                for (uint32_t i = 0; i < h.layerCount; i++) {
                    printf("  [%u] %-14s", i, layers[i].typeName);
                    if (layers[i].inFeatures > 0 || layers[i].outFeatures > 0) {
                        printf("(in: %d, out: %d, bias: %s)",
                               layers[i].inFeatures, layers[i].outFeatures,
                               layers[i].hasBias ? "true" : "false");
                    } else if (layers[i].dropoutP > 0) {
                        printf("(p: %.2f)", layers[i].dropoutP);
                    }
                    printf("\n");
                }
                free(layers);
            }
        }
        printf("======================================================================\n");
        fclose(f);
        return 0;
    }

    if (isRun) {
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
                int maxT = 32; double tmp = 0.7;
                for (int j = 2; j < argc; j++) {
                    if (strcmp(argv[j], "--max-tokens") == 0 && j + 1 < argc) maxT = atoi(argv[++j]);
                    else if (strcmp(argv[j], "--temp") == 0 && j + 1 < argc) tmp = atof(argv[++j]);
                }
                return rmdlRunTextGenerationCli(modelPath, argv[i + 1], maxT, tmp);
            }
        }
        initVM();
        Value loaded = rmdlLoadModel(modelPath);
        if (IS_NONE(loaded) || !IS_DICT(loaded)) {
            fprintf(stderr, "Failed to load model '%s' for inference execution.\n", modelPath);
            return 1;
        }
        ObjDict* mDict = AS_DICT(loaded);

        // Determine input dimensions from first Linear layer
        int64_t inDim = 16;
        Value layersVal;
        if (dictGetByCString(mDict, "layers", &layersVal) && IS_LIST(layersVal)) {
            ObjList* lList = AS_LIST(layersVal);
            if (lList->items.count > 0 && IS_DICT(lList->items.values[0])) {
                Value inF;
                if (dictGetByCString(AS_DICT(lList->items.values[0]), "in_features", &inF) && IS_NUMBER(inF)) {
                    inDim = (int64_t)AS_NUMBER(inF);
                }
            }
        }

        int64_t inShape[] = {1, inDim};
        ObjTensor* sampleInput = tensorRandn(2, inShape);
        push(OBJ_VAL(sampleInput));

        Value fwdArg = OBJ_VAL(sampleInput);
        clock_t t0 = clock();
        Value outVal = nnForwardDict(mDict, 1, &fwdArg);
        clock_t t1 = clock();
        double elapsedMs = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1000.0;

        printf("======================================================================\n"
               "           Rudy Binary Model Runtime Inference (.rmdl)               \n"
               "======================================================================\n"
               "  Model File      : %s\n"
               "  Input Shape     : [1, %lld]\n"
               "  Inference Time  : %.3f ms\n",
               modelPath, (long long)inDim, elapsedMs);
        if (IS_TENSOR(outVal)) {
            ObjTensor* outT = AS_TENSOR(outVal);
            printf("  Output Shape    : [");
            for (int d = 0; d < outT->ndim; d++) printf("%lld%s", (long long)outT->shape[d], (d + 1 < outT->ndim) ? ", " : "");
            printf("]\n  Sample Output   : ");
            for (int64_t i = 0; i < outT->totalElements && i < 4; i++) printf("%.4f ", outT->data[i]);
            printf("\n");
        }
        printf("  Status          : INFERENCE COMPLETED SUCCESSFULLY\n"
               "======================================================================\n");
        pop();
        return 0;
    }

    return 0;
}

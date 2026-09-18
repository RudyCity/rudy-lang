#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_rmdl_mmap.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/ai/ai_rmdl_gemv.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_training.h"
#include "rudy/ai/autograd.h"
#include "rudy/core/memory.h"
#include "rudy/ai/nn.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#endif

#define keyStr copyCString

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
    return rmdlStringToFlag(ps);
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

    SerializedTensor sTensors[2048];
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
        if (dictGetByCString(lDict, "in_features", &inF) && IS_NUMBER(inF)) sLayers[i].inFeatures = (int32_t)AS_NUMBER(inF);
        else if (dictGetByCString(lDict, "dim", &dimV) && IS_NUMBER(dimV)) sLayers[i].inFeatures = sLayers[i].outFeatures = (int32_t)AS_NUMBER(dimV);
        else if (dictGetByCString(lDict, "latent_dim", &latV) && IS_NUMBER(latV)) sLayers[i].inFeatures = (int32_t)AS_NUMBER(latV);
        if (dictGetByCString(lDict, "out_features", &outF) && IS_NUMBER(outF)) sLayers[i].outFeatures = (int32_t)AS_NUMBER(outF);
        else if (dictGetByCString(lDict, "num_tools", &ntV) && IS_NUMBER(ntV)) sLayers[i].outFeatures = (int32_t)AS_NUMBER(ntV);
        if (dictGetByCString(lDict, "eps", &epsV) && IS_NUMBER(epsV)) sLayers[i].eps = AS_NUMBER(epsV);
        if (dictGetByCString(lDict, "momentum", &momV) && IS_NUMBER(momV)) sLayers[i].momentum = AS_NUMBER(momV);
        if (dictGetByCString(lDict, "p", &dropV) && IS_NUMBER(dropV)) sLayers[i].dropoutP = AS_NUMBER(dropV);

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
                    if (tensorCount < 2048) {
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
                        if (slotIdx < 4 && tensorCount < 2048) {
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

        // Generic fallback #2: export any direct tensor-valued dict entry under its
        // original dotted key (e.g. "layers.0.attention.wq") so round-trips through
        // save/load preserve exact state_dict names for tools like rsi.merge_lora.
        if (tensorCount < 2048) {
            for (int e = 0; e < lDict->capacity && tensorCount < 2048; e++) {
                if (!lDict->entries[e].isOccupied || !IS_STRING(lDict->entries[e].key)) continue;
                if (!IS_TENSOR(lDict->entries[e].value)) continue;
                ObjTensor* t = AS_TENSOR(lDict->entries[e].value);
                bool alreadyBound = false;
                for (int k = 0; k < 4; k++) {
                    int bi = *tensorIndices[k];
                    if (bi >= 0 && sTensors[bi].tensor == t) { alreadyBound = true; break; }
                }
                for (int s = 0; s < tensorCount && !alreadyBound; s++) {
                    if (sTensors[s].tensor == t) alreadyBound = true;
                }
                if (alreadyBound) continue;
                const char* kstr = AS_CSTRING(lDict->entries[e].key);
                snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name), "%s", kstr);
                sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                for (int d = 0; d < t->ndim && d < 8; d++) {
                    sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                }
                sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                sTensors[tensorCount].offset = currentOffset;
                sTensors[tensorCount].tensor = t;
                if (*tensorIndices[0] < 0 && tensorCount >= 0) {
                    /* first exported tensor doubles as the layer weight slot */
                    if (sLayers[i].weightTensorIdx < 0) sLayers[i].weightTensorIdx = tensorCount;
                }
                currentOffset += (uint64_t)t->totalElements;
                tensorCount++;
            }
        }
        // Generic fallback #3: export any tensor stored in the top-level
        // "state_dict" that was not bound by the layers loop (e.g. router
        // centroids/projection, cerebellar gate weights from train-router,
        // or flat GGUF-style checkpoints without a layers list).
        Value sdExportVal;
        if (tensorCount < 2048 && dictGetByCString(model, "state_dict", &sdExportVal) && IS_DICT(sdExportVal)) {
            ObjDict* sdExport = AS_DICT(sdExportVal);
            for (int e = 0; e < sdExport->capacity && tensorCount < 2048; e++) {
                if (!sdExport->entries[e].isOccupied || !IS_STRING(sdExport->entries[e].key)) continue;
                if (!IS_TENSOR(sdExport->entries[e].value)) continue;
                ObjTensor* t = AS_TENSOR(sdExport->entries[e].value);
                bool alreadyBound = false;
                for (int s = 0; s < tensorCount; s++) {
                    if (sTensors[s].tensor == t) { alreadyBound = true; break; }
                }
                if (alreadyBound) continue;
                const char* kstr = AS_CSTRING(sdExport->entries[e].key);
                snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name), "%s", kstr);
                sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                for (int d = 0; d < t->ndim && d < 8; d++) {
                    sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                }
                sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                sTensors[tensorCount].offset = currentOffset;
                sTensors[tensorCount].tensor = t;
                currentOffset += (uint64_t)t->totalElements;
                tensorCount++;
            }
        }
    }

    // Top-level Fallback: if no tensors collected (e.g. layers=[] was set to
    // force de-duplication), drain the state_dict directly. This preserves
    // exact tensor names (blk.X.attn_q.weight etc) from GGUF-origin models.
    if (tensorCount == 0) {
        Value sdTopVal;
        if (dictGetByCString(model, "state_dict", &sdTopVal) && IS_DICT(sdTopVal)) {
            ObjDict* sdTop = AS_DICT(sdTopVal);
            for (int e = 0; e < sdTop->capacity && tensorCount < 2048; e++) {
                if (!sdTop->entries[e].isOccupied || !IS_STRING(sdTop->entries[e].key)) continue;
                if (!IS_TENSOR(sdTop->entries[e].value)) continue;
                ObjTensor* t = AS_TENSOR(sdTop->entries[e].value);
                const char* kstr = AS_CSTRING(sdTop->entries[e].key);
                snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name), "%s", kstr);
                sTensors[tensorCount].ndim = (uint32_t)t->ndim;
                for (int d = 0; d < t->ndim && d < 8; d++) {
                    sTensors[tensorCount].shape[d] = (uint64_t)t->shape[d];
                }
                sTensors[tensorCount].totalElements = (uint64_t)t->totalElements;
                sTensors[tensorCount].offset = currentOffset;
                sTensors[tensorCount].tensor = t;
                currentOffset += (uint64_t)t->totalElements;
                tensorCount++;
            }
        }
    }

    FILE* f = fopen(filepath, "wb");
    if (!f) {
        free(sLayers);
        return false;
    }

    // Build metadata payload
    char metaBuf[4096];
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

    // Auto-persist top-level scalar configuration (dim, num_topics, heads,
    // router_trained, intermediate_dim, ...) so any model round-trip keeps its
    // full config — the loader parses these key=value pairs back into the model
    // dict. Structural/derived keys are skipped; extraMeta wins on conflicts.
    {
        static const char* kSkip[] = {
            "type", "layers", "state_dict", "tensors", "parameters", "device",
            "training", "filepath", "__filepath__", "__rmdl_mmap__", "mmap",
            "metadata", "metadata_raw", "precision", "flags", NULL
        };
        for (int e = 0; e < model->capacity; e++) {
            if (!model->entries[e].isOccupied || !IS_STRING(model->entries[e].key)) continue;
            Value v = model->entries[e].value;
            if (IS_TENSOR(v) || IS_DICT(v) || IS_LIST(v)) continue;
            const char* k = AS_CSTRING(model->entries[e].key);
            bool skip = false;
            for (int s = 0; kSkip[s]; s++) {
                if (strcmp(k, kSkip[s]) == 0) { skip = true; break; }
            }
            if (!skip && extraMeta != NULL) {
                Value dup;
                if (dictGetByCString(extraMeta, k, &dup)) skip = true;
            }
            if (skip) continue;
            char scalarBuf[256];
            if (IS_STRING(v)) {
                snprintf(scalarBuf, sizeof(scalarBuf), "%s", AS_CSTRING(v));
            } else if (IS_INT(v)) {
                snprintf(scalarBuf, sizeof(scalarBuf), "%lld", (long long)AS_INT(v));
            } else if (IS_BOOL(v)) {
                snprintf(scalarBuf, sizeof(scalarBuf), "%s", AS_BOOL(v) ? "true" : "false");
            } else if (IS_NUMBER(v)) {
                snprintf(scalarBuf, sizeof(scalarBuf), "%.17g", AS_NUMBER(v));
            } else {
                continue;
            }
            if (metaLen < 0 || (size_t)metaLen > sizeof(metaBuf) - 300) break;
            metaLen += snprintf(metaBuf + metaLen, sizeof(metaBuf) - (size_t)metaLen,
                                ";%s=%s", k, scalarBuf);
        }
    }

    uint32_t graphLen = (uint32_t)(layerCount * sizeof(SerializedLayer) +
                                   tensorCount * (sizeof(uint32_t) * 2 + 128 + 8 * 8 + 8 * 2));
    uint64_t weightsLen = 0;
    for (int t = 0; t < tensorCount; t++) {
        uint32_t tFlags = (flags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecision(sTensors[t].name, flags, sTensors[t].ndim, sTensors[t].totalElements) :
            (flags & ~RMDL_FLAG_OPTIMIZED_MASK);
        weightsLen += rmdlCalculateTensorWeightBytes(sTensors[t].totalElements, tFlags);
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

    // Write weights stream according to per-tensor flags
    for (int t = 0; t < tensorCount; t++) {
        ObjTensor* tens = sTensors[t].tensor;
        const double* tData = tens->data ? tens->data : tensorGetDataOrDequant(tens);
        uint32_t tFlags = (flags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecision(sTensors[t].name, flags, sTensors[t].ndim, sTensors[t].totalElements) :
            (flags & ~RMDL_FLAG_OPTIMIZED_MASK);

        if (tFlags & RMDL_FLAG_FP64) {
            fwrite(tData, sizeof(double), (size_t)tens->totalElements, f);
        } else if (tFlags & RMDL_FLAG_FP32) {
            float chunk[1024];
            int64_t remaining = tens->totalElements;
            int64_t offset = 0;
            while (remaining > 0) {
                int64_t toWrite = remaining < 1024 ? remaining : 1024;
                for (int64_t k = 0; k < toWrite; k++) chunk[k] = (float)tData[offset + k];
                fwrite(chunk, sizeof(float), (size_t)toWrite, f);
                offset += toWrite;
                remaining -= toWrite;
            }
        } else if (tFlags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
            uint16_t hChunk[1024];
            int64_t remaining = tens->totalElements;
            int64_t offset = 0;
            while (remaining > 0) {
                int64_t toWrite = remaining < 1024 ? remaining : 1024;
                if (tFlags & RMDL_FLAG_FP16) {
                    for (int64_t k = 0; k < toWrite; k++) hChunk[k] = rmdlFloatToFp16((float)tData[offset + k]);
                } else {
                    for (int64_t k = 0; k < toWrite; k++) hChunk[k] = rmdlFloatToBf16((float)tData[offset + k]);
                }
                fwrite(hChunk, sizeof(uint16_t), (size_t)toWrite, f);
                offset += toWrite;
                remaining -= toWrite;
            }
        } else if (tFlags & RMDL_FLAG_Q8_0) {
            int64_t total = tens->totalElements;
            int64_t numBlocks = (total + 31) / 32;
            RmdlBlockQ8_0* blocks = (RmdlBlockQ8_0*)malloc((size_t)numBlocks * sizeof(RmdlBlockQ8_0));
            if (blocks) {
                float fbuf[32];
                for (int64_t b = 0; b < numBlocks; b++) {
                    int64_t base = b * 32;
                    int kMax = (total - base < 32) ? (int)(total - base) : 32;
                    for (int k = 0; k < kMax; k++) fbuf[k] = (float)tData[base + k];
                    for (int k = kMax; k < 32; k++) fbuf[k] = 0.0f;
                    quantizeRowQ8_0(fbuf, &blocks[b], 32);
                }
                fwrite(blocks, sizeof(RmdlBlockQ8_0), (size_t)numBlocks, f);
                free(blocks);
            }
        } else if (tFlags & RMDL_FLAG_Q4_0) {
            int64_t total = tens->totalElements;
            int64_t numBlocks = (total + 31) / 32;
            RmdlBlockQ4_0* blocks = (RmdlBlockQ4_0*)malloc((size_t)numBlocks * sizeof(RmdlBlockQ4_0));
            if (blocks) {
                float fbuf[32];
                for (int64_t b = 0; b < numBlocks; b++) {
                    int64_t base = b * 32;
                    int kMax = (total - base < 32) ? (int)(total - base) : 32;
                    for (int k = 0; k < kMax; k++) fbuf[k] = (float)tData[base + k];
                    for (int k = kMax; k < 32; k++) fbuf[k] = 0.0f;
                    quantizeRowQ4_0(fbuf, &blocks[b], 32);
                }
                fwrite(blocks, sizeof(RmdlBlockQ4_0), (size_t)numBlocks, f);
                free(blocks);
            }
        } else if (tFlags & RMDL_FLAG_BIT1) {
            double sumAbs = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) sumAbs += fabs(tData[i]);
            float scale = (tens->totalElements > 0) ? (float)(sumAbs / (double)tens->totalElements) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            for (int64_t i = 0; i < tens->totalElements; i += 8) {
                uint8_t b = 0;
                for (int bit = 0; bit < 8 && i + bit < tens->totalElements; bit++) {
                    if (tData[i + bit] >= 0.0) b |= (uint8_t)(1 << bit);
                }
                fputc(b, f);
            }
        } else if (tFlags & RMDL_FLAG_TERNARY) {
            double sumAbs = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) sumAbs += fabs(tData[i]);
            float scale = (tens->totalElements > 0) ? (float)((sumAbs / (double)tens->totalElements) + 1e-7) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            double invScale = (scale > 1e-12f) ? (1.0 / (double)scale) : 1.0;
            for (int64_t i = 0; i < tens->totalElements; i += 4) {
                uint8_t b = 0;
                for (int p = 0; p < 4 && i + p < tens->totalElements; p++) {
                    double sc = tData[i + p] * invScale;
                    uint8_t code = (sc > 0.5) ? 1 : ((sc < -0.5) ? 2 : 0);
                    b |= (uint8_t)(code << (p * 2));
                }
                fputc(b, f);
            }
        } else if (tFlags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
            int wPerBit = rmdlSubBitWeightsPerBit(tFlags);
            int wPerByte = wPerBit * 8;
            double sumAbs = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) sumAbs += fabs(tData[i]);
            float scale = (tens->totalElements > 0) ? (float)(sumAbs / (double)tens->totalElements) : 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            for (int64_t i = 0; i < tens->totalElements; i += wPerByte) {
                uint8_t b = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int64_t groupStart = i + (int64_t)bit * wPerBit;
                    if (groupStart >= tens->totalElements) break;
                    double groupSum = 0.0;
                    for (int g = 0; g < wPerBit && (groupStart + g) < tens->totalElements; g++) {
                        groupSum += tData[groupStart + g];
                    }
                    if (groupSum >= 0.0) {
                        b |= (uint8_t)(1 << bit);
                    }
                }
                fputc(b, f);
            }
        } else {
            // Universal N-bit integer quantization (INT2-INT8)
            int nBits = rmdlFlagToBits(tFlags);
            double maxVal = 0.0;
            for (int64_t i = 0; i < tens->totalElements; i++) {
                double v = fabs(tData[i]);
                if (v > maxVal) maxVal = v;
            }
            float scale = rmdlFindOptimalScaleMseDouble(tData, (size_t)tens->totalElements, nBits, maxVal);
            if (scale < 1e-12f) scale = 1.0f;
            fwrite(&scale, sizeof(float), 1, f);
            double invScale = (scale > 1e-12f) ? (1.0 / (double)scale) : 1.0;

            uint8_t chunk[16384 + 8];
            int64_t total = tens->totalElements;
            int64_t i = 0;
            while (i < total) {
                int64_t batchCount = (total - i < 8192) ? (total - i) : 8192;
                size_t packedBytes = ((size_t)batchCount * (size_t)nBits + 7) / 8;
                memset(chunk, 0, packedBytes + 4);
                rmdlPackIntData(chunk, tData + i, batchCount, invScale, nBits);
                fwrite(chunk, 1, packedBytes, f);
                i += batchCount;
            }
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

static void buildModelDicts(ObjList* layersList, ObjList* allParameters,
                            const SerializedLayer* sLayers, uint32_t layerCount,
                            ObjTensor** loadedTensors, uint32_t tensorCount) {
    static const char* kSlots[][8] = {
        {"weight", "w_gate", "w_real", "w_word", "w_q", "w_router", "enc_w", "q_proj"},
        {"bias", "w_imag", "w_ngram", "w_k", "proj_w", "kv_a_proj", NULL, NULL},
        {"running_mean", "w_v", "pred_w", "kv_b_proj", NULL, NULL, NULL, NULL},
        {"running_var", "w_out", "w_beta", "out_proj", NULL, NULL, NULL, NULL}
    };
    for (uint32_t i = 0; i < layerCount; i++) {
        ObjDict* layer = newDict();
        push(OBJ_VAL(layer));
        dictSet(layer, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr(sLayers[i].typeName)));
        if (sLayers[i].inFeatures > 0) { dictSet(layer, OBJ_VAL(keyStr("in_features")), INT_VAL(sLayers[i].inFeatures)); dictSet(layer, OBJ_VAL(keyStr("dim")), INT_VAL(sLayers[i].inFeatures)); dictSet(layer, OBJ_VAL(keyStr("latent_dim")), INT_VAL(sLayers[i].inFeatures)); }
        if (sLayers[i].outFeatures > 0) { dictSet(layer, OBJ_VAL(keyStr("out_features")), INT_VAL(sLayers[i].outFeatures)); dictSet(layer, OBJ_VAL(keyStr("num_tools")), INT_VAL(sLayers[i].outFeatures)); }
        if (sLayers[i].eps > 0) dictSet(layer, OBJ_VAL(keyStr("eps")), NUMBER_VAL(sLayers[i].eps));
        if (sLayers[i].momentum > 0) dictSet(layer, OBJ_VAL(keyStr("momentum")), NUMBER_VAL(sLayers[i].momentum));
        if (sLayers[i].dropoutP > 0) dictSet(layer, OBJ_VAL(keyStr("p")), NUMBER_VAL(sLayers[i].dropoutP));

        ObjList* layerParams = newList();
        push(OBJ_VAL(layerParams));
        int sIdxs[4] = { sLayers[i].weightTensorIdx, sLayers[i].biasTensorIdx, sLayers[i].meanTensorIdx, sLayers[i].varTensorIdx };
        for (int sk = 0; sk < 4; sk++) {
            int tIdx = sIdxs[sk];
            if (tIdx >= 0 && (uint32_t)tIdx < tensorCount) {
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
}

static void parseModelMetadata(ObjDict* rootModel, const char* metaBuf) {
    if (!metaBuf) return;
    dictSet(rootModel, OBJ_VAL(keyStr("metadata")), OBJ_VAL(keyStr(metaBuf)));
    dictSet(rootModel, OBJ_VAL(keyStr("metadata_raw")), OBJ_VAL(keyStr(metaBuf)));
    char* copyMeta = (char*)malloc(strlen(metaBuf) + 1);
    if (copyMeta) {
        strcpy(copyMeta, metaBuf);
        char* ctxPtr = NULL;
#if defined(_WIN32)
        char* token = strtok_s(copyMeta, ";", &ctxPtr);
#else
        char* token = strtok_r(copyMeta, ";", &ctxPtr);
#endif
        ObjDict* metaDict = newDict();
        push(OBJ_VAL(metaDict));
        
        while (token != NULL) {
            char* eq = strchr(token, '=');
            if (eq != NULL) {
                *eq = '\0';
                dictSet(metaDict, OBJ_VAL(keyStr(token)), OBJ_VAL(keyStr(eq + 1)));
            }
#if defined(_WIN32)
            token = strtok_s(NULL, ";", &ctxPtr);
#else
            token = strtok_r(NULL, ";", &ctxPtr);
#endif
        }
        
        dictSet(rootModel, OBJ_VAL(keyStr("metadata_dict")), OBJ_VAL(metaDict));
        pop(); // metaDict
        free(copyMeta);
    }
}

static Value assembleModelDict(const char* filepath, const RmdlHeader* header,
                               const SerializedLayer* sLayers, const SerializedTensor* sTensors,
                               ObjTensor** loadedTensors, char* metaBuf,
                               RmdlMmapFile* mf) {
    printf("\n\n\n[!!!] ASSEMBLE MODEL DICT CALLED [!!!]\n\n\n"); fflush(stdout);
    ObjList* layersList = newList();
    push(OBJ_VAL(layersList));
    ObjList* allParameters = newList();
    push(OBJ_VAL(allParameters));
    buildModelDicts(layersList, allParameters, sLayers, header->layerCount, loadedTensors, header->tensorCount);

    ObjDict* rootModel = newDict();
    push(OBJ_VAL(rootModel));
    dictSet(rootModel, OBJ_VAL(keyStr("type")), OBJ_VAL(keyStr("Sequential")));
    dictSet(rootModel, OBJ_VAL(keyStr("layers")), OBJ_VAL(layersList));
    dictSet(rootModel, OBJ_VAL(keyStr("parameters")), OBJ_VAL(allParameters));
    dictSet(rootModel, OBJ_VAL(keyStr("device")), OBJ_VAL(keyStr("cpu")));
    dictSet(rootModel, OBJ_VAL(keyStr("training")), BOOL_VAL(false));
    const char* precName = rmdlFlagToString(header->flags);
    dictSet(rootModel, OBJ_VAL(keyStr("precision")), OBJ_VAL(keyStr(precName)));
    dictSet(rootModel, OBJ_VAL(keyStr("filepath")), OBJ_VAL(copyString(filepath, (int)strlen(filepath))));
    dictSet(rootModel, OBJ_VAL(keyStr("__filepath__")), OBJ_VAL(copyString(filepath, (int)strlen(filepath))));
    dictSet(rootModel, OBJ_VAL(keyStr("flags")), INT_VAL(header->flags | (mf ? RMDL_FLAG_MMAP : 0)));
    if (mf) {
        dictSetByCString(rootModel, "__rmdl_mmap__", INT_VAL((uintptr_t)mf));
        dictSetByCString(rootModel, "mmap", BOOL_VAL(true));
    }

    ObjDict* stateDict = newDict();
    push(OBJ_VAL(stateDict));
    for (uint32_t t = 0; t < header->tensorCount; t++) {
        if (t < 10) { printf("[Debug] Tensor %d name from file: '%s'\n", t, sTensors[t].name); fflush(stdout); }
        Value existing;
        if (dictGetByCString(stateDict, sTensors[t].name, &existing)) {
            printf("[WARN] DUPLICATE TENSOR NAME in RMDL: %s\n", sTensors[t].name); fflush(stdout);
        }
        dictSet(stateDict, OBJ_VAL(copyString(sTensors[t].name, (int)strlen(sTensors[t].name))), OBJ_VAL(loadedTensors[t]));
    }
    dictSet(rootModel, OBJ_VAL(keyStr("state_dict")), OBJ_VAL(stateDict));
    dictSet(rootModel, OBJ_VAL(keyStr("tensors")), OBJ_VAL(stateDict));
    pop(); // stateDict

    parseModelMetadata(rootModel, metaBuf);
    if (metaBuf != NULL) free(metaBuf);

    Value resultModel = OBJ_VAL(rootModel);
    pop(); // rootModel
    pop(); // allParameters
    pop(); // layersList
    for (uint32_t t = 0; t < header->tensorCount; t++) pop();

    return resultModel;
}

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
    uint32_t truncatedAt = header.tensorCount;
    int totalLayers = 0;
    if (metaBuf && strstr(metaBuf, "layers=")) {
        sscanf(strstr(metaBuf, "layers="), "layers=%d", &totalLayers);
    }
    if (totalLayers <= 0 && header.layerCount > 2) {
        totalLayers = (int)header.layerCount - 2;
    }
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        int64_t shape[8];
        for (uint32_t d = 0; d < sTensors[t].ndim && d < 8; d++) {
            shape[d] = (int64_t)sTensors[t].shape[d];
        }
        if (header.flags != RMDL_FLAG_FP64) {
            float qScale = 1.0f;
            void* rawBytes = NULL;
            size_t rawLen = 0;
            int layerIdx = -1;
            if (sTensors[t].name && strstr(sTensors[t].name, "blk.")) {
                sscanf(sTensors[t].name, "blk.%d.", &layerIdx);
            }
            uint32_t tFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
                rmdlGetTensorPrecisionEx(sTensors[t].name, header.flags, sTensors[t].ndim, sTensors[t].totalElements, layerIdx, totalLayers) :
                (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);
            if (!rmdlReadQuantizedTensorData(f, tFlags, (int64_t)sTensors[t].totalElements, &qScale, &rawBytes, &rawLen)) {
                /* Truncated file: zero-fill this and all remaining tensors */
                truncatedAt = t;
                for (uint32_t r = t; r < header.tensorCount; r++) {
                    int64_t rshape[8];
                    for (uint32_t d = 0; d < sTensors[r].ndim && d < 8; d++) rshape[d] = (int64_t)sTensors[r].shape[d];
                    int rLayerIdx = -1;
                    if (sTensors[r].name && strstr(sTensors[r].name, "blk.")) sscanf(sTensors[r].name, "blk.%d.", &rLayerIdx);
                    uint32_t rtFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
                        rmdlGetTensorPrecisionEx(sTensors[r].name, header.flags, sTensors[r].ndim, sTensors[r].totalElements, rLayerIdx, totalLayers) :
                        (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);
                    loadedTensors[r] = newQuantizedTensor((int)sTensors[r].ndim, rshape, rtFlags, 1.0f, NULL, 0);
                    push(OBJ_VAL(loadedTensors[r]));
                }
                break;
            }
            loadedTensors[t] = newQuantizedTensor((int)sTensors[t].ndim, shape, tFlags, qScale, rawBytes, 1);
            push(OBJ_VAL(loadedTensors[t]));
        } else {
            loadedTensors[t] = newTensor((int)sTensors[t].ndim, shape);
            push(OBJ_VAL(loadedTensors[t]));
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

    Value resultModel = assembleModelDict(filepath, &header, sLayers, sTensors, loadedTensors, metaBuf, NULL);
    free(loadedTensors);
    free(sLayers);
    free(sTensors);
    return resultModel;
}

Value rmdlLoadModelMmap(const char* filepath) {
    if (filepath == NULL) return NONE_VAL;

    RmdlMmapFile* mf = rmdlMmapOpen(filepath);
    if (!mf) {
        runtimeError("Could not mmap Rudy model file: '%s'", filepath);
        return NONE_VAL;
    }

    if (mf->size < sizeof(RmdlHeader)) {
        rmdlMmapClose(mf);
        runtimeError("File too small for RMDL header: '%s'", filepath);
        return NONE_VAL;
    }

    const RmdlHeader* pHeader = (const RmdlHeader*)mf->addr;
    if (memcmp(pHeader->magic, RMDL_MAGIC, 4) != 0) {
        rmdlMmapClose(mf);
        runtimeError("Invalid model format in '%s': expected magic 'RMDL'", filepath);
        return NONE_VAL;
    }
    RmdlHeader header = *pHeader;
    size_t curOff = sizeof(RmdlHeader);

    char* metaBuf = NULL;
    if (header.metadataLen > 0 && curOff + header.metadataLen <= mf->size) {
        metaBuf = (char*)malloc((size_t)header.metadataLen + 1);
        if (metaBuf) {
            memcpy(metaBuf, (const char*)mf->addr + curOff, header.metadataLen);
            metaBuf[header.metadataLen] = '\0';
        }
        curOff += header.metadataLen;
    }

    size_t layersByteSize = (size_t)header.layerCount * sizeof(SerializedLayer);
    if (curOff + layersByteSize > mf->size) {
        if (metaBuf) free(metaBuf);
        rmdlMmapClose(mf);
        runtimeError("Corrupted layer graph in mmap model '%s'", filepath);
        return NONE_VAL;
    }
    const SerializedLayer* sLayers = (const SerializedLayer*)((const uint8_t*)mf->addr + curOff);
    curOff += layersByteSize;

    SerializedTensor* sTensors = (SerializedTensor*)malloc(header.tensorCount * sizeof(SerializedTensor));
    if (sTensors == NULL && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        rmdlMmapClose(mf);
        return NONE_VAL;
    }

    for (uint32_t t = 0; t < header.tensorCount; t++) {
        if (curOff + sizeof(uint32_t) > mf->size) break;
        uint32_t nameLen = *(const uint32_t*)((const uint8_t*)mf->addr + curOff);
        curOff += sizeof(uint32_t);
        if (nameLen >= sizeof(sTensors[t].name) || curOff + nameLen > mf->size) break;
        memcpy(sTensors[t].name, (const char*)mf->addr + curOff, nameLen);
        sTensors[t].name[nameLen] = '\0';
        curOff += nameLen;

        if (curOff + sizeof(uint32_t) + 10 * sizeof(uint64_t) > mf->size) break;
        sTensors[t].ndim = *(const uint32_t*)((const uint8_t*)mf->addr + curOff); curOff += sizeof(uint32_t);
        memcpy(sTensors[t].shape, (const uint8_t*)mf->addr + curOff, 8 * sizeof(uint64_t)); curOff += 8 * sizeof(uint64_t);
        sTensors[t].totalElements = *(const uint64_t*)((const uint8_t*)mf->addr + curOff); curOff += sizeof(uint64_t);
        sTensors[t].offset = *(const uint64_t*)((const uint8_t*)mf->addr + curOff); curOff += sizeof(uint64_t);
    }

    ObjTensor** loadedTensors = (ObjTensor**)malloc(header.tensorCount * sizeof(ObjTensor*));
    if (loadedTensors == NULL && header.tensorCount > 0) {
        if (metaBuf) free(metaBuf);
        free(sTensors);
        rmdlMmapClose(mf);
        return NONE_VAL;
    }

    int totalLayers = 0;
    if (metaBuf && strstr(metaBuf, "layers=")) sscanf(strstr(metaBuf, "layers="), "layers=%d", &totalLayers);
    if (totalLayers <= 0 && header.layerCount > 2) totalLayers = (int)header.layerCount - 2;

    for (uint32_t t = 0; t < header.tensorCount; t++) {
        int64_t shape[8];
        for (uint32_t d = 0; d < sTensors[t].ndim && d < 8; d++) shape[d] = (int64_t)sTensors[t].shape[d];
        int layerIdx = -1;
        if (sTensors[t].name && strstr(sTensors[t].name, "blk.")) sscanf(sTensors[t].name, "blk.%d.", &layerIdx);
        uint32_t tFlags = (header.flags & RMDL_FLAG_MIXED_PRECISION) ?
            rmdlGetTensorPrecisionEx(sTensors[t].name, header.flags, sTensors[t].ndim, sTensors[t].totalElements, layerIdx, totalLayers) :
            (header.flags & ~RMDL_FLAG_OPTIMIZED_MASK);

        float qScale = 1.0f;
        size_t rawLen = 0;
        if (rmdlIsBlockQuantized(tFlags)) {
            int bSize = rmdlBlockSize(tFlags);
            rawLen = ((size_t)sTensors[t].totalElements + (size_t)bSize - 1) / (size_t)bSize * rmdlBlockBytes(tFlags);
        } else if (tFlags & (RMDL_FLAG_BIT05 | RMDL_FLAG_BIT025 | RMDL_FLAG_BIT0125)) {
            if (curOff + sizeof(float) <= mf->size) { qScale = *(const float*)((const uint8_t*)mf->addr + curOff); curOff += sizeof(float); }
            int wPerByte = rmdlSubBitWeightsPerBit(tFlags) * 8;
            rawLen = ((size_t)sTensors[t].totalElements + (size_t)wPerByte - 1) / (size_t)wPerByte;
        } else if (tFlags & RMDL_FLAG_BIT1) {
            if (curOff + sizeof(float) <= mf->size) { qScale = *(const float*)((const uint8_t*)mf->addr + curOff); curOff += sizeof(float); }
            rawLen = ((size_t)sTensors[t].totalElements + 7) / 8;
        } else if (tFlags & RMDL_FLAG_TERNARY) {
            if (curOff + sizeof(float) <= mf->size) { qScale = *(const float*)((const uint8_t*)mf->addr + curOff); curOff += sizeof(float); }
            rawLen = ((size_t)sTensors[t].totalElements + 3) / 4;
        } else if (tFlags & (RMDL_FLAG_FP16 | RMDL_FLAG_BF16)) {
            rawLen = (size_t)sTensors[t].totalElements * sizeof(uint16_t);
        } else if (tFlags & RMDL_FLAG_FP32) {
            rawLen = (size_t)sTensors[t].totalElements * sizeof(float);
        } else if (tFlags & RMDL_FLAG_FP64) {
            rawLen = (size_t)sTensors[t].totalElements * sizeof(double);
        } else {
            if (curOff + sizeof(float) <= mf->size) { qScale = *(const float*)((const uint8_t*)mf->addr + curOff); curOff += sizeof(float); }
            int nBits = rmdlFlagToBits(tFlags);
            if (nBits <= 0) nBits = 4;
            rawLen = ((size_t)sTensors[t].totalElements * (size_t)nBits + 7) / 8;
        }

        void* rawBytes = NULL;
        if (curOff + rawLen <= mf->size) {
            rawBytes = (void*)((uint8_t*)mf->addr + curOff);
            curOff += rawLen;
        }

        loadedTensors[t] = newQuantizedTensor((int)sTensors[t].ndim, shape, tFlags, qScale, rawBytes, 0);
        push(OBJ_VAL(loadedTensors[t]));
    }

    Value resultModel = assembleModelDict(filepath, &header, sLayers, sTensors, loadedTensors, metaBuf, mf);
    free(loadedTensors);
    free(sTensors);
    return resultModel;
}

bool rmdlUnmapModel(ObjDict* modelDict) {
    if (!modelDict) return false;
    Value mmapVal;
    if (dictGetByCString(modelDict, "__rmdl_mmap__", &mmapVal) && IS_INT(mmapVal)) {
        RmdlMmapFile* mf = (RmdlMmapFile*)(uintptr_t)AS_INT(mmapVal);
        if (mf) {
            rmdlMmapClose(mf);
            dictSetByCString(modelDict, "__rmdl_mmap__", NONE_VAL);
            return true;
        }
    }
    return false;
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
    dictSet(info, OBJ_VAL(keyStr("precision")), OBJ_VAL(keyStr(rmdlFlagToString(header.flags))));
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
        runtimeError("torch.load_model(filepath, [gpu=True]) requires a string path.");
        return NONE_VAL;
    }
    Value loaded = rmdlLoadModel(AS_CSTRING(args[0]));
    if (IS_DICT(loaded) && argCount >= 2) {
        ObjDict* dict = AS_DICT(loaded);
        if (IS_BOOL(args[1])) {
            dictSetByCString(dict, "use_gpu", args[1]);
        } else if (IS_DICT(args[1])) {
            ObjDict* opt = AS_DICT(args[1]);
            Value v;
            if (dictGetByCString(opt, "gpu", &v)) dictSetByCString(dict, "use_gpu", v);
            if (dictGetByCString(opt, "use_gpu", &v)) dictSetByCString(dict, "use_gpu", v);
        }
    }
    return loaded;
}

Value torchLoadModelMmapNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.load_model_mmap(filepath) requires a string path.");
        return NONE_VAL;
    }
    return rmdlLoadModelMmap(AS_CSTRING(args[0]));
}

Value torchCloseModelNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("torch.close_model(model) requires a model dict.");
        return BOOL_VAL(false);
    }
    return BOOL_VAL(rmdlUnmapModel(AS_DICT(args[0])));
}

Value torchModelInfoNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("torch.model_info(filepath) requires a string path.");
        return NONE_VAL;
    }
    return rmdlGetModelInfo(AS_CSTRING(args[0]));
}

// ============================================================================
// 5. Native Rudy Model Compression & Quantization
// ============================================================================

bool rmdlCompressModel(const char* inputPath, const char* outputPath, uint32_t targetFlags) {
    if (inputPath == NULL || outputPath == NULL) return false;
    Value loaded = rmdlLoadModel(inputPath);
    if (IS_NONE(loaded) || !IS_DICT(loaded)) return false;
    ObjDict* model = AS_DICT(loaded);
    return rmdlExportModelEx(model, outputPath, NULL, targetFlags);
}

Value torchCompressModelNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("torch.compress_model(input_path, output_path, [precision='int4']) requires string paths.");
        return BOOL_VAL(false);
    }
    const char* inPath = AS_CSTRING(args[0]);
    const char* outPath = AS_CSTRING(args[1]);
    const char* precStr = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "int4";
    uint32_t flags = parsePrecisionFlag(precStr);
    bool ok = rmdlCompressModel(inPath, outPath, flags);
    return BOOL_VAL(ok);
}

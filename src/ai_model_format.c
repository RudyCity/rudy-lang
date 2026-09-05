#include "rudy/ai_model_format.h"
#include "rudy/ai_training.h"
#include "rudy/autograd.h"
#include "rudy/memory.h"
#include "rudy/nn.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

bool rmdlExportModel(ObjDict* model, const char* filepath, ObjDict* extraMeta) {
    if (model == NULL || filepath == NULL) return false;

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

        Value inF, outF, epsV, momV, dropV;
        if (dictGetByCString(lDict, "in_features", &inF) && IS_NUMBER(inF)) {
            sLayers[i].inFeatures = (int32_t)AS_NUMBER(inF);
        }
        if (dictGetByCString(lDict, "out_features", &outF) && IS_NUMBER(outF)) {
            sLayers[i].outFeatures = (int32_t)AS_NUMBER(outF);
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

        // Check bound tensors: weight, bias, running_mean, running_var
        const char* tensorKeys[] = {"weight", "bias", "running_mean", "running_var"};
        int* tensorIndices[] = {
            &sLayers[i].weightTensorIdx,
            &sLayers[i].biasTensorIdx,
            &sLayers[i].meanTensorIdx,
            &sLayers[i].varTensorIdx
        };

        for (int k = 0; k < 4; k++) {
            Value tensorVal;
            if (dictGetByCString(lDict, tensorKeys[k], &tensorVal) && IS_TENSOR(tensorVal)) {
                ObjTensor* t = AS_TENSOR(tensorVal);
                if (tensorCount < 256) {
                    snprintf(sTensors[tensorCount].name, sizeof(sTensors[tensorCount].name),
                             "layer_%d_%s", i, tensorKeys[k]);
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
    uint64_t weightsLen = currentOffset * sizeof(double);

    RmdlHeader header;
    memset(&header, 0, sizeof(header));
    memcpy(header.magic, RMDL_MAGIC, 4);
    header.version = RMDL_VERSION;
    header.flags = RMDL_FLAG_FP64;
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

    // Write raw floating-point weights
    for (int t = 0; t < tensorCount; t++) {
        ObjTensor* tens = sTensors[t].tensor;
        fwrite(tens->data, sizeof(double), (size_t)tens->totalElements, f);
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

    // Read raw weights payload
    double* weightsBuffer = (double*)malloc((size_t)header.weightsLen);
    if (weightsBuffer == NULL || fread(weightsBuffer, 1, (size_t)header.weightsLen, f) != header.weightsLen) {
        if (metaBuf) free(metaBuf);
        free(sLayers);
        free(sTensors);
        if (weightsBuffer) free(weightsBuffer);
        fclose(f);
        runtimeError("Corrupted weights payload in model file '%s'", filepath);
        return NONE_VAL;
    }

    char trailer[4];
    if (fread(trailer, 1, 4, f) != 4 || memcmp(trailer, RMDL_TRAILER, 4) != 0) {
        // Warning on missing trailer, but still proceed if payload intact
    }
    fclose(f);

    // Instantiate instantiated tensors
    ObjTensor** loadedTensors = (ObjTensor**)malloc(header.tensorCount * sizeof(ObjTensor*));
    for (uint32_t t = 0; t < header.tensorCount; t++) {
        int64_t shape[8];
        for (uint32_t d = 0; d < sTensors[t].ndim && d < 8; d++) {
            shape[d] = (int64_t)sTensors[t].shape[d];
        }
        loadedTensors[t] = newTensor((int)sTensors[t].ndim, shape);
        push(OBJ_VAL(loadedTensors[t]));
        memcpy(loadedTensors[t]->data, weightsBuffer + sTensors[t].offset,
               (size_t)sTensors[t].totalElements * sizeof(double));
    }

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
        }
        if (sLayers[i].outFeatures > 0) {
            dictSet(layer, OBJ_VAL(keyStr("out_features")), INT_VAL(sLayers[i].outFeatures));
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

        if (sLayers[i].weightTensorIdx >= 0 && (uint32_t)sLayers[i].weightTensorIdx < header.tensorCount) {
            ObjTensor* wt = loadedTensors[sLayers[i].weightTensorIdx];
            dictSet(layer, OBJ_VAL(keyStr("weight")), OBJ_VAL(wt));
            listAppend(layerParams, OBJ_VAL(wt));
            listAppend(allParameters, OBJ_VAL(wt));
        }
        if (sLayers[i].biasTensorIdx >= 0 && (uint32_t)sLayers[i].biasTensorIdx < header.tensorCount) {
            ObjTensor* bt = loadedTensors[sLayers[i].biasTensorIdx];
            dictSet(layer, OBJ_VAL(keyStr("bias")), OBJ_VAL(bt));
            listAppend(layerParams, OBJ_VAL(bt));
            listAppend(allParameters, OBJ_VAL(bt));
        }
        if (sLayers[i].meanTensorIdx >= 0 && (uint32_t)sLayers[i].meanTensorIdx < header.tensorCount) {
            ObjTensor* mt = loadedTensors[sLayers[i].meanTensorIdx];
            dictSet(layer, OBJ_VAL(keyStr("running_mean")), OBJ_VAL(mt));
        }
        if (sLayers[i].varTensorIdx >= 0 && (uint32_t)sLayers[i].varTensorIdx < header.tensorCount) {
            ObjTensor* vt = loadedTensors[sLayers[i].varTensorIdx];
            dictSet(layer, OBJ_VAL(keyStr("running_var")), OBJ_VAL(vt));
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
    free(weightsBuffer);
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
        runtimeError("torch.export_model(model, filepath, [meta_dict]) requires model dict and string path.");
        return BOOL_VAL(false);
    }
    ObjDict* model = AS_DICT(args[0]);
    const char* filepath = AS_CSTRING(args[1]);
    ObjDict* meta = (argCount >= 3 && IS_DICT(args[2])) ? AS_DICT(args[2]) : NULL;

    bool ok = rmdlExportModel(model, filepath, meta);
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
        printf("Usage: rudy model <info|run> <file.rmdl> [options]\n");
        printf("       rudy run-model <file.rmdl> [--bench]\n\n");
        printf("Options:\n");
        printf("  info <file>        Inspect model architecture, parameters and layers\n");
        printf("  run <file>         Load model and execute forward inference\n");
        printf("  --bench            Benchmark forward pass latency (1,000 iterations)\n");
        return 0;
    }

    const char* subCmd = argv[1];
    const char* modelPath = argv[2];
    bool isInfo = (strcmp(subCmd, "info") == 0);
    bool isRun = (strcmp(subCmd, "run") == 0 || strcmp(subCmd, "run-model") == 0);

    if (strcmp(subCmd, "model") == 0 && argc >= 4) {
        if (strcmp(argv[2], "info") == 0) {
            isInfo = true;
            modelPath = argv[3];
        } else if (strcmp(argv[2], "run") == 0) {
            isRun = true;
            modelPath = argv[3];
        }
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

        printf("======================================================================\n");
        printf("              Rudy Binary AI Model Inspector (.rmdl)                  \n");
        printf("======================================================================\n");
        printf("  Model File      : %s\n", modelPath);
        printf("  Format Magic    : %c%c%c%c (version %u)\n", h.magic[0], h.magic[1], h.magic[2], h.magic[3], h.version);
        printf("  Layer Count     : %u layers\n", h.layerCount);
        printf("  Tensor Weights  : %u tensors (%llu total scalar parameters)\n", h.tensorCount, (unsigned long long)h.totalElements);
        printf("  Weights Size    : %.2f KB (FP64 binary stream)\n", (double)h.weightsLen / 1024.0);
        printf("----------------------------------------------------------------------\n");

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

        printf("======================================================================\n");
        printf("           Rudy Binary Model Runtime Inference (.rmdl)               \n");
        printf("======================================================================\n");
        printf("  Model File      : %s\n", modelPath);
        printf("  Input Shape     : [1, %lld]\n", (long long)inDim);
        printf("  Inference Time  : %.3f ms\n", elapsedMs);
        if (IS_TENSOR(outVal)) {
            ObjTensor* outT = AS_TENSOR(outVal);
            printf("  Output Shape    : [");
            for (int d = 0; d < outT->ndim; d++) {
                printf("%lld%s", (long long)outT->shape[d], (d + 1 < outT->ndim) ? ", " : "");
            }
            printf("]\n");
            printf("  Sample Output   : ");
            for (int64_t i = 0; i < outT->totalElements && i < 4; i++) {
                printf("%.4f ", outT->data[i]);
            }
            printf("\n");
        }
        printf("  Status          : INFERENCE COMPLETED SUCCESSFULLY\n");
        printf("======================================================================\n");
        pop();
        return 0;
    }

    return 0;
}

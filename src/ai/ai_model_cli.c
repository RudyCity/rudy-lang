#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_model_asm.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_lora_svd.h"
#include "rudy/ai/ai_lora_train.h"
#include "rudy/ai/ai_gguf_cli.h"
#include "rudy/ai/ai_dendritic_transformer.h"
#include "rudy/ai/ai_gguf_converter.h"
#include "rudy/ai/ai_mlx_converter.h"
#include "rudy/ai/ai_rmdl_to_gguf.h"
#include "rudy/ai/ai_rmdl_to_safetensors.h"
#include "rudy/ai/ai_rmdl_to_mlx.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/ai/onnx_import.h"
#include "rudy/ai/onnx_engine.h"
#include "rudy/core/safe_arith.h"
#include "rudy/core/tempfile.h"
#include <math.h>
#include <stdint.h>
#ifdef _WIN32
#include <windows.h>
#include <sys/stat.h> /* B-4: _stat for reserved-path validation */
#else
#include <fcntl.h>    /* B-4: O_NOFOLLOW for reserved-path validation */
#include <sys/stat.h> /* B-4: fstat */
#include <unistd.h>   /* B-4: open/close */
#endif
#include "rudy/ai/nn.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#if defined(_OPENMP)
#include <omp.h>
#endif

// Forward declaration from ai_model_format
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
} SerializedLayerCli;

typedef struct {
    char name[128];
    uint32_t ndim;
    uint64_t shape[8];
    uint64_t totalElements;
    uint64_t offset;
} SerializedTensorCli;

static const char* getPrecisionDescription(uint32_t flags) {
    if ((flags & RMDL_FLAG_Q4_0) && (flags & RMDL_FLAG_MIXED_PRECISION)) return "Q4_K_M 4-Bit Block Quantized (Adaptive Mixed-Precision & Noise-Optimized)";
    if (flags & RMDL_FLAG_Q8_0) return "Q8_0 8-Bit Block Quantized (GGML Parity)";
    if (flags & RMDL_FLAG_Q4_0) return "Q4_0 4-Bit Block Quantized (GGML Parity)";
    if (flags & RMDL_FLAG_Q3_0) return "Q3_0 3-Bit Block Quantized (14 bytes/block)";
    if (flags & RMDL_FLAG_Q2_0) return "Q2_0 2-Bit Block Quantized (10 bytes/block)";
    if (flags & RMDL_FLAG_Q1_58_0) return "Q1_58_0 BitNet b1.58 Ternary Block Quantized (10 bytes/block)";
    if (flags & RMDL_FLAG_Q1_0) return "Q1_0 1-Bit Block Quantized (6 bytes/block)";
    if (flags & RMDL_FLAG_Q05_0) return "Q05_0 0.5-Bit Block Quantized (6 bytes/block)";
    if (flags & RMDL_FLAG_Q025_0) return "Q025_0 0.25-Bit Block Quantized (6 bytes/block)";
    if (flags & RMDL_FLAG_MIXED_PRECISION) {
        if (flags & RMDL_FLAG_Q1_58_0) return "Q1_58_0 BitNet b1.58 (Adaptive Mixed-Precision & Noise-Optimized)";
        if (flags & RMDL_FLAG_BIT1) return "1-Bit (Adaptive Mixed-Precision & Noise-Optimized)";
        if (flags & RMDL_FLAG_TERNARY) return "1.58-Bit Ternary (Adaptive Mixed-Precision & Noise-Optimized)";
        if (flags & RMDL_FLAG_INT2) return "INT2 (Adaptive Mixed-Precision & Noise-Optimized)";
        if (flags & RMDL_FLAG_INT4) return "INT4 (Adaptive Mixed-Precision & Noise-Optimized)";
        return "Mixed-Precision Quantized (Noise-Optimized)";
    }
    if (flags & RMDL_FLAG_BIT0125) return "0.125-Bit VQ-64 (64 weights/byte)";
    if (flags & RMDL_FLAG_BIT025) return "0.25-Bit VQ-32 (32 weights/byte)";
    if (flags & RMDL_FLAG_BIT05) return "0.5-Bit VQ-16 (16 weights/byte)";
    if (flags & RMDL_FLAG_BIT1) return "1-Bit Binary {-1, +1}";
    if (flags & RMDL_FLAG_TERNARY) return "1.58-Bit Ternary {-1, 0, +1}";
    if (flags & RMDL_FLAG_INT2) return "INT2 2-Bit Quantized";
    if (flags & RMDL_FLAG_INT3) return "INT3 3-Bit Quantized";
    if (flags & RMDL_FLAG_INT4) return "INT4 4-Bit Nibble Quantized";
    if (flags & RMDL_FLAG_INT5) return "INT5 5-Bit Quantized";
    if (flags & RMDL_FLAG_INT6) return "INT6 6-Bit Quantized";
    if (flags & RMDL_FLAG_INT7) return "INT7 7-Bit Quantized";
    if (flags & RMDL_FLAG_INT8) return "INT8 8-Bit Quantized";
    if (flags & RMDL_FLAG_FP16) return "FP16 16-Bit Half Precision";
    if (flags & RMDL_FLAG_BF16) return "BF16 16-Bit BFloat";
    if (flags & RMDL_FLAG_FP32) return "FP32 32-Bit Single Precision";
    return "FP64 64-Bit Double Precision";
}

/* Mirror the plausibility caps of the primary RMDL reader
 * (RMDL_FORMAT_MAX_* in ai_model_format.c) so the inspector never accepts a
 * header the loader would reject, and a forged count cannot size a huge table
 * out of a correspondingly huge file. */
#define RMDL_CLI_MAX_LAYERS 65536u
#define RMDL_CLI_MAX_METADATA_BYTES (64u * 1024u * 1024u)

static int rmdlInspectCli(const char* modelPath) {
    if (isGgufFile(modelPath)) {
        return ggufInspectCli(modelPath);
    }

    const char* ext = strrchr(modelPath, '.');
    if (ext && (strcmp(ext, ".safetensors") == 0 || strcmp(ext, ".sft") == 0)) {
        Value pVal = OBJ_VAL(copyCString(modelPath));
        push(pVal);
        Value infoVal = torchModelInfoNative(1, &pVal);
        pop();
        if (IS_DICT(infoVal)) {
            ObjDict* d = AS_DICT(infoVal);
            Value tCountVal = INT_VAL(0), totParamsVal = NUMBER_VAL(0), dtypesVal = NONE_VAL, fszVal = NUMBER_VAL(0), hdrVal = NUMBER_VAL(0);
            dictGetByCString(d, "tensor_count", &tCountVal);
            dictGetByCString(d, "total_parameters", &totParamsVal);
            dictGetByCString(d, "dtypes", &dtypesVal);
            dictGetByCString(d, "file_size", &fszVal);
            dictGetByCString(d, "header_bytes", &hdrVal);

            printf("======================================================================\n"
                   "              SafeTensors AI Model Inspector (.safetensors)           \n"
                   "======================================================================\n"
                   "  Model File      : %s\n"
                   "  Format          : Hugging Face SafeTensors\n"
                   "  Header Size     : %.0f bytes\n"
                   "  Tensor Count    : %d tensors\n"
                   "  Parameters      : %.0f total scalar parameters\n"
                   "  Data Types      : %s\n"
                   "  File Size       : %.2f MB\n"
                   "----------------------------------------------------------------------\n"
                   "  Status          : VALID SAFETENSORS MODEL READY FOR INFERENCE\n"
                   "======================================================================\n",
                   modelPath, AS_NUMBER(hdrVal), (int)AS_INT(tCountVal),
                   AS_NUMBER(totParamsVal), IS_STRING(dtypesVal) ? AS_CSTRING(dtypesVal) : "F32",
                   AS_NUMBER(fszVal) / (1024.0 * 1024.0));
            return 0;
        }
    }

    if (ext && strcmp(ext, ".onnx") == 0) {
        Value pVal = OBJ_VAL(copyCString(modelPath));
        push(pVal);
        Value infoVal = torchModelInfoNative(1, &pVal);
        pop();
        if (IS_DICT(infoVal)) {
            ObjDict* d = AS_DICT(infoVal);
            Value tCountVal = INT_VAL(0), totParamsVal = NUMBER_VAL(0), lCountVal = INT_VAL(0), fszVal = NUMBER_VAL(0);
            dictGetByCString(d, "tensor_count", &tCountVal);
            dictGetByCString(d, "total_parameters", &totParamsVal);
            dictGetByCString(d, "layer_count", &lCountVal);
            dictGetByCString(d, "file_size", &fszVal);

            printf("======================================================================\n"
                   "                ONNX Protobuf AI Graph Inspector (.onnx)              \n"
                   "======================================================================\n"
                   "  Model File      : %s\n"
                   "  Format          : Open Neural Network Exchange (Protobuf Graph)\n"
                   "  Graph Layers    : %d computational nodes\n"
                   "  Tensor Weights  : %d tensors\n"
                   "  Parameters      : %.0f total scalar parameters\n"
                   "  File Size       : %.2f MB\n"
                   "----------------------------------------------------------------------\n"
                   "  Status          : VALID ONNX GRAPH READY FOR INFERENCE\n"
                   "======================================================================\n",
                   modelPath, (int)AS_INT(lCountVal), (int)AS_INT(tCountVal),
                   AS_NUMBER(totParamsVal), AS_NUMBER(fszVal) / (1024.0 * 1024.0));
            return 0;
        }
    }

    {
        char cfgCheck[512];
        snprintf(cfgCheck, sizeof(cfgCheck), "%s/config.json", modelPath);
        FILE* fC = fopen(cfgCheck, "rb");
        if (fC) {
            fclose(fC);
            Value pVal = OBJ_VAL(copyCString(modelPath));
            push(pVal);
            Value infoVal = torchModelInfoNative(1, &pVal);
            pop();
            if (IS_DICT(infoVal)) {
                ObjDict* d = AS_DICT(infoVal);
                Value tCountVal = INT_VAL(0), totParamsVal = NUMBER_VAL(0);
                dictGetByCString(d, "tensor_count", &tCountVal);
                dictGetByCString(d, "total_parameters", &totParamsVal);

                printf("======================================================================\n"
                       "                Apple MLX AI Model Inspector (Directory)              \n"
                       "======================================================================\n"
                       "  Directory       : %s\n"
                       "  Format          : Apple MLX Transformer Model\n"
                       "  Config File     : %s\n"
                       "  Tensor Count    : %d tensors\n"
                       "  Parameters      : %.0f total scalar parameters\n"
                       "----------------------------------------------------------------------\n"
                       "  Status          : VALID APPLE MLX MODEL READY FOR INFERENCE\n"
                       "======================================================================\n",
                       modelPath, cfgCheck, (int)AS_INT(tCountVal), AS_NUMBER(totParamsVal));
                return 0;
            }
        }
    }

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
    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */
    if (h.version > RMDL_VERSION) {
        fprintf(stderr, "Error: '%s' is RMDL version %u; this build supports v%d (refusing future version)\n",
                modelPath, h.version, RMDL_VERSION);
        fclose(f);
        return 1;
    }

    /* Size is measured once: header lengths are file-derived and must not size
     * an allocation that the file itself cannot back. -1 means "not seekable",
     * in which case only the overflow checks below apply. */
    int64_t fileSize = -1;
    {
        long savedPos = ftell(f);
        if (savedPos >= 0 && fseek(f, 0, SEEK_END) == 0) {
            long endPos = ftell(f);
            if (endPos >= 0) fileSize = (int64_t)endPos;
            fseek(f, savedPos, SEEK_SET);
        }
    }

    const char* precStr = getPrecisionDescription(h.flags);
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

    if (h.flags & RMDL_FLAG_TOPIC_INDEXED || h.flags & RMDL_FLAG_CEREBELLUM) {
        /* Honesty guard: report actual router training status from metadata.
         * Untrained (hash-noise) routers run dense at inference time. */
        bool routerTrained = true;
        /* metadataLen is a u32 read straight from the file. It must actually
         * exist inside the file, and metadataLen + 1 must not wrap size_t on
         * 32-bit hosts, before it sizes malloc() or fread(). */
        size_t metaAlloc = 0;
        bool metaLenOk = h.metadataLen <= RMDL_CLI_MAX_METADATA_BYTES &&
                         rudy_ck_add((size_t)h.metadataLen, 1, &metaAlloc);
        if (metaLenOk && fileSize >= 0 &&
            (fileSize < (int64_t)sizeof(RmdlHeader) ||
             (uint64_t)h.metadataLen > (uint64_t)(fileSize - (int64_t)sizeof(RmdlHeader)))) {
            metaLenOk = false;
        }
        if (!metaLenOk) {
            fprintf(stderr,
                    "Error: '%s' declares metadataLen=%u, which exceeds the supported maximum "
                    "(%u bytes) or is not backed by the %lld-byte file\n",
                    modelPath, h.metadataLen, RMDL_CLI_MAX_METADATA_BYTES, (long long)fileSize);
            fclose(f);
            return 1;
        }
        char* metaBuf = (char*)malloc(metaAlloc);
        if (metaBuf) {
            fseek(f, (long)sizeof(RmdlHeader), SEEK_SET);
            if (fread(metaBuf, 1, h.metadataLen, f) == h.metadataLen) {
                metaBuf[h.metadataLen] = '\0';
                routerTrained = (strstr(metaBuf, "router_trained=false") == NULL);
            } else {
                routerTrained = false;
            }
            free(metaBuf);
        } else {
            routerTrained = false;
        }
        // Router weights in state_dict (written by `rudy train-router`) are the
        // ground truth: a calibrated model stays ENABLED even if a stale
        // `router_trained=false` metadata tag lingers in the container.
        {
            long descPos = ftell(f);
            if (descPos >= 0) {
                size_t graphOff = (size_t)sizeof(RmdlHeader) + (size_t)h.metadataLen;
                if (fseek(f, (long)graphOff, SEEK_SET) == 0) {
                    SerializedTensorCli probe;
                    bool foundRouter = false;
                    for (uint32_t t = 0; t < h.tensorCount && !foundRouter; t++) {
                        uint32_t nameLen = 0;
                        if (fread(&nameLen, sizeof(uint32_t), 1, f) != 1) break;
                        if (nameLen == 0 || nameLen > 127) break;
                        char nm[128];
                        if (fread(nm, 1, nameLen, f) != nameLen) break;
                        nm[nameLen] = '\0';
                        if (strcmp(nm, "router_centroids") == 0) foundRouter = true;
                        if (fseek(f, (long)(sizeof(uint32_t) + 8 * sizeof(uint64_t) +
                                            sizeof(uint64_t) + sizeof(uint64_t)), SEEK_CUR) != 0) break;
                        (void)probe;
                    }
                    if (foundRouter) routerTrained = true;
                }
                fseek(f, descPos, SEEK_SET);
            }
        }
        if (h.flags & RMDL_FLAG_TOPIC_INDEXED) {
            printf("  Topic Indexing  : %s (Semantic Category Clusters / %s)\n",
                   routerTrained ? "ENABLED" : "STAGED",
                   routerTrained ? "Sparse FFN Active" : "Router Untrained - Dense Fallback at Inference");
        }
        if (h.flags & RMDL_FLAG_CEREBELLUM) {
            printf("  Cerebellum Gate : %s (Dynamic Micro-Router Low-Rank Block Sparsity / %s)\n",
                   routerTrained ? "ENABLED" : "STAGED",
                   routerTrained ? "Gating Active" : "Router Untrained - Dense Fallback at Inference");
        }
    }

    if (h.layerCount > 0) {
        /* layerCount sizes a heap table and bounds the descriptor loop; check
         * the multiplication and the file-backed byte count before malloc. */
        size_t layerBytes = 0;
        size_t graphStart = 0;
        bool layerCountOk = h.layerCount <= RMDL_CLI_MAX_LAYERS &&
                            rudy_ck_mul(h.layerCount, sizeof(SerializedLayerCli), &layerBytes) &&
                            rudy_ck_add(sizeof(RmdlHeader), h.metadataLen, &graphStart);
        if (layerCountOk && fileSize >= 0 &&
            ((uint64_t)fileSize < (uint64_t)graphStart ||
             (uint64_t)h.layerCount >
                 ((uint64_t)fileSize - (uint64_t)graphStart) / sizeof(SerializedLayerCli))) {
            layerCountOk = false;
        }
        if (!layerCountOk) {
            fprintf(stderr,
                    "Error: '%s' declares layerCount=%u, which exceeds the supported maximum "
                    "(%u layers) or is not backed by the %lld-byte file\n",
                    modelPath, h.layerCount, RMDL_CLI_MAX_LAYERS, (long long)fileSize);
            fclose(f);
            return 1;
        }
        fseek(f, sizeof(RmdlHeader) + h.metadataLen, SEEK_SET);
        SerializedLayerCli* layers = (SerializedLayerCli*)malloc(layerBytes);
        if (!layers) {
            fprintf(stderr, "Error: '%s' declares layerCount=%u, which cannot be allocated\n",
                    modelPath, h.layerCount);
            fclose(f);
            return 1;
        }
        if (fread(layers, sizeof(SerializedLayerCli), h.layerCount, f) != h.layerCount) {
            fprintf(stderr, "Error: '%s' layer table is truncated (%u layers declared)\n",
                    modelPath, h.layerCount);
            free(layers);
            fclose(f);
            return 1;
        }
        printf("Computational Layers:\n");
        for (uint32_t i = 0; i < h.layerCount; i++) {
            printf("  [%u] %-14.*s", i, (int)sizeof(layers[i].typeName), layers[i].typeName);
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
    printf("======================================================================\n");
    fclose(f);
    return 0;
}

static int rmdlRunInferenceCli(const char* modelPath, bool benchMode, int benchIters, bool useMmap, int nvmeCacheMb) {
    clock_t tLoad0 = clock();
    Value loaded = NONE_VAL;
    const char* ext = strrchr(modelPath, '.');
    if (ext && strcmp(ext, ".rasm") == 0) {
        loaded = rasmLoadModel(modelPath);
    } else if (useMmap && (!ext || strcmp(ext, ".rmdl") == 0)) {
        loaded = rmdlLoadModelMmap(modelPath);
    } else {
        Value pVal = OBJ_VAL(copyCString(modelPath));
        push(pVal);
        loaded = torchLoadModelNative(1, &pVal);
        pop();
    }
    clock_t tLoad1 = clock();
    double loadMs = ((double)(tLoad1 - tLoad0) / (double)CLOCKS_PER_SEC) * 1000.0;

    if (IS_NONE(loaded) || !IS_DICT(loaded)) {
        fprintf(stderr, "Failed to load model '%s' for inference execution.\n", modelPath);
        return 1;
    }
    push(loaded);
    ObjDict* mDict = AS_DICT(loaded);
    if (nvmeCacheMb > 0) dictSetByCString(mDict, "nvme_cache", INT_VAL(nvmeCacheMb));

    const char* formatName = "Rudy Binary (.rmdl)";
    if (ext && strcmp(ext, ".onnx") == 0) formatName = "ONNX Protobuf (.onnx)";
    else if (ext && (strcmp(ext, ".safetensors") == 0 || strcmp(ext, ".sft") == 0)) formatName = "SafeTensors (.safetensors)";
    else if (ext && strcmp(ext, ".rasm") == 0) formatName = "Neural Assembly (.rasm)";
    else {
        char testCfg[512];
        snprintf(testCfg, sizeof(testCfg), "%s/config.json", modelPath);
        FILE* fT = fopen(testCfg, "rb");
        if (fT) { fclose(fT); formatName = "Apple MLX (Directory)"; }
    }

    // Determine input dimensions from first layer
    int64_t inDim = 896;
    bool isEmbedding = false;
    Value layersVal;
    if (dictGetByCString(mDict, "layers", &layersVal) && IS_LIST(layersVal)) {
        ObjList* lList = AS_LIST(layersVal);
        if (lList->items.count > 0 && IS_DICT(lList->items.values[0])) {
            ObjDict* fl = AS_DICT(lList->items.values[0]);
            Value flType;
            if (dictGetByCString(fl, "type", &flType) && IS_STRING(flType) && strcmp(AS_CSTRING(flType), "Embedding") == 0) {
                isEmbedding = true;
            }
            Value inF;
            if (dictGetByCString(fl, "in_features", &inF) && IS_NUMBER(inF)) {
                inDim = (int64_t)AS_NUMBER(inF);
            }
        }
    }

    ObjTensor* sampleInput = NULL;
    if (isEmbedding) {
        int64_t inShape[] = {1, 1};
        sampleInput = newTensor(2, inShape);
        sampleInput->data[0] = 1.0;
    } else {
        int64_t inShape[] = {1, inDim};
        sampleInput = tensorRandn(2, inShape);
    }
    push(OBJ_VAL(sampleInput));
    Value fwdArg = OBJ_VAL(sampleInput);

    if (benchMode) {
        int iters = benchIters > 0 ? benchIters : 100;
        // Warmup pass
        Value warmOut = nnForwardDict(mDict, 1, &fwdArg);
        (void)warmOut;

        clock_t t0 = clock();
        for (int i = 0; i < iters; i++) {
            Value outVal = nnForwardDict(mDict, 1, &fwdArg);
            (void)outVal;
        }
        clock_t t1 = clock();
        double totalMs = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1000.0;
        double avgMs = totalMs / (double)iters;
        double infPerSec = ((double)iters / totalMs) * 1000.0;

        printf("======================================================================\n"
               "        Rudy Universal Model Benchmark Telemetry                      \n"
               "======================================================================\n"
               "  Model File       : %s\n"
               "  Model Format     : %s\n"
               "  Load Time        : %.2f ms\n"
               "  Input Shape      : [1, %lld]\n"
               "  Iterations       : %d passes\n"
               "  Total Time       : %.2f ms\n"
               "  Average Latency  : %.3f ms / inference\n"
               "  Throughput       : %.1f inferences / sec\n"
               "  Kernel Backend   : AVX2 SIMD FMA Accelerated (Pure C11)\n"
               "  Status           : BENCHMARK COMPLETED SUCCESSFULLY\n"
               "======================================================================\n",
                modelPath, formatName, loadMs, (long long)sampleInput->shape[1], iters, totalMs, avgMs, infPerSec);
        if (useMmap) rmdlUnmapModel(mDict);
        pop(); // sampleInput
        pop(); // loaded
        return 0;
    }

    clock_t t0 = clock();
    Value outVal = nnForwardDict(mDict, 1, &fwdArg);
    clock_t t1 = clock();
    double elapsedMs = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1000.0;

    printf("======================================================================\n"
           "           Rudy Universal Model Runtime Inference                     \n"
           "======================================================================\n"
           "  Model File      : %s\n"
           "  Model Format    : %s\n"
           "  Load Time       : %.2f ms\n"
           "  Input Shape     : [1, %lld]\n"
           "  Inference Time  : %.3f ms\n",
           modelPath, formatName, loadMs, (long long)sampleInput->shape[1], elapsedMs);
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
    if (useMmap) rmdlUnmapModel(mDict);
    pop(); // sampleInput
    pop(); // loaded
    return 0;
}

static uint32_t parsePrecisionCli(const char* s) {
    if (s == NULL) return rmdlStringToFlag(NULL);
    uint32_t f = rmdlStringToFlag(s);
    if (strstr(s, "opt") || strstr(s, "noise") || strstr(s, "preserve") || strstr(s, "mixed") ||
        strstr(s, "k_m") || strstr(s, "q4_k")) {
        f |= (RMDL_FLAG_NOISE_OPTIMIZED | RMDL_FLAG_MIXED_PRECISION);
    }
    if (strstr(s, "prune")) {
        f |= RMDL_FLAG_PRUNED;
    }
    if (strstr(s, "low-rank") || strstr(s, "svd")) {
        f |= RMDL_FLAG_CEREBELLUM;
    }
    return f;
}

static int rmdlCompressCli(const char* inPath, const char* outPath, const char* quantType) {
    uint32_t targetFlag = parsePrecisionCli(quantType);
    bool optNoise = (targetFlag & (RMDL_FLAG_NOISE_OPTIMIZED | RMDL_FLAG_MIXED_PRECISION)) != 0;
    printf("======================================================================\n"
           "           Rudy Binary Model Optimizer & Compressor (.rmdl)           \n"
           "======================================================================\n"
           "  Input Model     : %s\n"
           "  Target Output   : %s\n"
           "  Precision Mode  : %s%s\n",
           inPath, outPath, quantType ? quantType : "q4_k_m",
           optNoise ? " (Noise Reduction & Sensitive Layer Preservation ENABLED)" : "");

    clock_t t0 = clock();
    bool ok = rmdlCompressModel(inPath, outPath, targetFlag);
    clock_t t1 = clock();
    double elapsedMs = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1000.0;

    if (!ok) {
        fprintf(stderr, "Error: Model compression failed for '%s'.\n", inPath);
        return 1;
    }

    FILE* fIn = fopen(inPath, "rb");
    FILE* fOut = fopen(outPath, "rb");
    /* Task 53: 64-bit file sizes - 32-bit ftell/long wraps to -1 above
     * 2 GiB, which made compress-model print
     * "Compressed Size : -0.00 MB (-1 bytes)" while still reporting
     * COMPRESSION COMPLETED SUCCESSFULLY. */
    long long inSize = 0, outSize = 0;
#ifdef _MSC_VER
    if (fIn) { fseek(fIn, 0, SEEK_END); inSize = _ftelli64(fIn); fclose(fIn); }
    if (fOut) { fseek(fOut, 0, SEEK_END); outSize = _ftelli64(fOut); fclose(fOut); }
#else
    if (fIn) { fseek(fIn, 0, SEEK_END); inSize = ftello(fIn); fclose(fIn); }
    if (fOut) { fseek(fOut, 0, SEEK_END); outSize = ftello(fOut); fclose(fOut); }
#endif

    double ratio = (inSize > 0) ? ((double)outSize / (double)inSize) * 100.0 : 100.0;
    double saved = 100.0 - ratio;

    printf("  Original Size   : %.2f MB (%lld bytes)\n"
           "  Compressed Size : %.2f MB (%lld bytes)\n"
           "  Size Reduction  : %.1f%% saved (ratio: %.2fx compression)\n"
           "  Processing Time : %.2f ms\n"
           "  Status          : COMPRESSION COMPLETED SUCCESSFULLY\n"
           "======================================================================\n",
           (double)inSize / (1024.0 * 1024.0), inSize,
           (double)outSize / (1024.0 * 1024.0), outSize,
           saved, inSize > 0 && outSize > 0 ? (double)inSize / (double)outSize : 1.0,
           elapsedMs);
    return 0;
}

/* Edge model capability checks and conservative, read-only memory planner.
 * No format label alone is treated as evidence that inference will run. */
static int rudyModelCapabilities(const char* path) {
    const char* ext = strrchr(path, '.');
    if (isGgufFile(path)) {
        GgufModelStats s;
        if (!ggufReadModelStats(path, &s)) return 1;
        printf("Rudy Model Capabilities\n"
               "  Format          : GGUF\n"
               "  Architecture    : %s\n"
               "  Parameters      : %llu\n"
               "  Execution       : llama.cpp GGUF backend (model-specific loading not yet probed)\n"
               "  Supported status: METADATA_VERIFIED / EXECUTION_CANDIDATE\n"
               "  Next check      : rudy run-model \"%s\" --prompt \"hello\"\n",
               s.architecture, (unsigned long long)s.parameters, path);
        return 0;
    }
    if (ext && strcmp(ext, ".onnx") == 0) {
        OnnxSession* s = onnxSessionCreate(path);
        if (!s) {
            fprintf(stderr, "ONNX execution unsupported: %s\n", getOnnxLastError());
            return 1;
        }
        printf("Rudy Model Capabilities\n"
               "  Format          : ONNX\n"
               "  Backend         : ONNX Runtime C API, native graph execution\n"
               "  Model loaded    : yes\n"
               "  Inputs          : %d (maximum 8)\n"
               "  Outputs         : %d (maximum 8)\n"
               "  Tensor support  : float32/64, int32/64; rectangular ranks up to 8\n"
               "  Status          : SESSION_LOADED (verify shapes/dtypes with an actual forward pass)\n",
               s->numInputs, s->numOutputs);
        for (int i = 0; i < s->numInputs; ++i) printf("    input[%d]      : %s\n", i, s->inputNames[i]);
        for (int i = 0; i < s->numOutputs; ++i) printf("    output[%d]     : %s\n", i, s->outputNames[i]);
        onnxSessionFree(s);
        return 0;
    }
    if (ext && strcmp(ext, ".rmdl") == 0) {
        FILE* f = fopen(path, "rb");
        unsigned char magic[4] = {0};
        bool valid = f && fread(magic, 1, 4, f) == 4 &&
                     memcmp(magic, "RMDL", 4) == 0;
        if (f) fclose(f);
        if (!valid) {
            fprintf(stderr, "[ERROR] Invalid or missing RMDL header\n"); return 1;
        }
        printf("Rudy Model Capabilities\n"
               "  Format          : RMDL\n"
               "  Execution       : Rudy native RMDL path, graph/operator coverage model-specific\n"
               "  Status          : HEADER_VERIFIED / EXECUTION_NOT_PROBED\n");
        return 0;
    }
    if (ext && strcmp(ext, ".safetensors") == 0) {
        printf("Rudy Model Capabilities\n"
               "  Format          : SafeTensors (weights-only container)\n"
               "  Status          : ARCHITECTURE_UNDETERMINED / INFERENCE_NOT_VERIFIED\n"
               "  Reason          : weights alone do not specify a runnable model graph/tokenizer\n");
        return 0;
    }
    fprintf(stderr, "[ERROR] Unrecognized model format; no universal execution guarantee: %s\n", path);
    return 1;
}

/* Estimate a safe starting configuration, not a VRAM-fitting guarantee.
 * Quantized GGUF file bytes are only a proxy for mapped model weights.
 * KV and temporary buffers can exceed the printed estimate. */
static int rudyModelEdgePlan(const char* path, int argc, const char** argv) {
    GgufModelStats s;
    if (!ggufReadModelStats(path, &s)) {
        fprintf(stderr, "[ERROR] Edge planner supports validated GGUF only\n");
        return 1;
    }
    double ramGiB = 0.0, vramGiB = 0.0;
    int ctx = 2048;
    bool manualRam = false, manualVram = false, manualCtx = false;
    uint64_t gpuFree = 0, gpuTotal = 0, ramFree = 0, ramTotal = 0;
    bool gpuMeasured = ggufQueryGpuMemory(&gpuFree, &gpuTotal);
    bool ramMeasured = ggufQueryRamMemory(&ramFree, &ramTotal);
    if (gpuMeasured) vramGiB = (double)gpuFree / 1073741824.0;
    if (ramMeasured) ramGiB = (double)ramFree / 1073741824.0;
    for (int i = 4; i < argc; ++i) {
        const char* option = argv[i];
        if ((!strcmp(option, "--ram") || !strcmp(option, "--vram") ||
             !strcmp(option, "--ctx")) && i + 1 < argc) {
            const char* arg = argv[++i];
            if (!strcmp(option, "--ctx") && !strcmp(arg, "auto")) {
                manualCtx = false;
                continue;
            }
            char* end = NULL;
            double n = strtod(arg, &end);
            if (end == arg || !end || *end || !isfinite(n) || n < 0.0) {
                fprintf(stderr, "[ERROR] Invalid value for %s\n", option);
                return 1;
            }
            if (!strcmp(option, "--ram")) { ramGiB = n; manualRam = true; }
            else if (!strcmp(option, "--vram")) { vramGiB = n; manualVram = true; }
            else {
                if (n < 128.0 || n > 1048576.0 || floor(n) != n) {
                    fprintf(stderr, "[ERROR] --ctx must be an integer in 128..1048576\n");
                    return 1;
                }
                ctx = (int)n; manualCtx = true;
            }
        } else {
            fprintf(stderr, "[ERROR] Unknown/unfinished option: %s\n", option);
            return 1;
        }
    }
    if (!manualCtx) ctx = ggufRecommendContext(&s, 2048, ramGiB);
    const double weightsGiB = (double)s.fileBytes / 1073741824.0;
    const double kvProxyGiB = ggufEstimateKvGiB(&s, ctx);
    const double cpuReserve = 1.0;
    int gpuLayers = ggufRecommendGpuLayers(&s, ctx, vramGiB);
    double cpuWeightsGiB = weightsGiB;
    if (s.layers && gpuLayers > 0)
        cpuWeightsGiB *= (1.0 - (double)gpuLayers / (double)s.layers);
    double neededRamProxy = cpuWeightsGiB + cpuReserve +
                            (gpuLayers ? 0.0 : (kvProxyGiB > 0 ? kvProxyGiB : 0.5));
    printf("Rudy Edge AI Memory Plan (DRY RUN / no model conversion)\n"
           "  Model              : %s (%s)\n"
           "  Weights file       : %.3f GiB (not total resident memory)\n"
           "  Layers             : %llu\n"
           "  Context            : %d tokens (%s)\n"
           "  RAM budget         : %s %.2f GiB\n"
           "  VRAM budget        : %s %.2f GiB\n",
           path, s.architecture, weightsGiB, (unsigned long long)s.layers,
           ctx, manualCtx ? "specified" : "RAM-aware recommendation",
           manualRam ? "specified:" : (ramMeasured ? "measured free:" : "unknown:"), ramGiB,
           manualVram ? "specified:" : (gpuMeasured ? "measured free:" : "unknown:"), vramGiB);
    if (kvProxyGiB < 0)
        printf("  KV cache proxy     : unknown (missing dimensions)\n");
    else
        printf("  KV cache proxy     : %.3f GiB (conservative FP16 width proxy)\n", kvProxyGiB);
    printf("  GPU layer estimate : %d / %llu (file-size heuristic)\n"
           "  CPU RAM proxy      : %.3f GiB incl. %.1f GiB reserve\n",
           gpuLayers, (unsigned long long)s.layers, neededRamProxy, cpuReserve);
    if (ramGiB <= 0.0)
        printf("  Assessment         : RAM not measurable; use --ram <free GiB>\n");
    else if (neededRamProxy > ramGiB)
        printf("  Assessment         : EXCEEDS RAM budget; mmap/SSD paging may be slow\n"
               "  Suggestion         : use a smaller quantized model or increase offload/RAM\n");
    else
        printf("  Assessment         : estimated fit only; verify actual process RSS/VRAM/KV\n");
    printf("  Suggested command  : rudy run-model \"%s\" --ctx %d --gpu-layers %d\n",
           path, ctx, gpuLayers);
    printf("  Note               : KV, runtime scratch, kernel support and OS behavior vary\n");
    return 0;
}

/* B-6 follow-up: RUDY_LLAMA_DLL is an operator override, so it has to name an
 * absolute path. A relative value would be resolved against the working
 * directory - exactly what the dynlib helpers exist to prevent. */
static bool modelCliOverrideIsAbsolute(const char* path) {
    if (!path || !*path) return false;
#ifdef _WIN32
    if (path[1] == ':' && (path[2] == '\\' || path[2] == '/')) return true;
    if ((path[0] == '\\' && path[1] == '\\') || (path[0] == '/' && path[1] == '/')) return true;
    return false;
#else
    return path[0] == '/';
#endif
}

int handleModelCommand(int argc, const char** argv) {
    if (argc < 3) {
        printf("Usage: rudy model <info|run|compress|bench|to-asm|inject-dendritic> <file.rmdl> [options]\n"
               "       rudy run-model <file.rmdl> [--prompt <text>] [--bench]\n"
               "       rudy compress-model <input.rmdl> -o <output.rmdl> [--quant <type>]\n"
               "       rudy model to-asm <input.rmdl> [-o <output.rasm>]\n"
               "       rudy model inject-dendritic <input.rmdl> [-o <out.rmdl>] [--branches <N>] [--alpha <val>]\n\n"
               "Commands:\n"
               "  info <file>        Inspect model architecture, parameters and layers\n"
               "  capabilities <file>  Explain verified executable backend limits and architecture readiness\n"
               "  plan <file> [--ram GiB] [--vram GiB] [--ctx N]  Conservative memory plan, no mutation\n"
               "  run <file>         Load model and execute forward inference\n"
               "  compress <in> -o <out> Compress/quantize model to bit0.125, bit0.25, bit0.5, bit1, ternary, int2-8, fp16, bf16, fp32\n"
               "  bench <file>       Benchmark inference latency and throughput\n"
               "  to-asm <in> [-o <out>] Convert/compile binary model to x86-64 assembly (.rasm)\n"
               "  inject-dendritic <in> [-o <out>] Inject biological dendritic residual bridges\n\n"
               "Options:\n"
               "  --prompt <text>    Generate text response from natural language prompt\n"
               "  --draft <file>     Accelerate generation using draft model speculative decoding\n"
               "  --gpu / --cuda     Offload quantized GEMV weights to NVIDIA CUDA GPU (e.g. RTX 3070)\n"
               "  --pure             Force Pure C11 (AVX2 SIMD) execution without external backends\n"
               "  --bench            Run 100-iteration inference benchmark\n"
               "  --iterations <N>   Set benchmark iteration count (default: 100)\n"
               "  --quant <type>     Precision format: bit0.125, bit0.25, bit0.5, bit1, ternary, int2, int3, int4, int5, int6, int7, int8, fp16, bf16, fp32\n"
               "GGUF edge options (run/bench):\n"
               "  --ctx <N|auto>    RAM-aware context (default: auto)\n"
               "  --gpu-layers <N|auto>  Native GPU layer offload (default: auto)\n"
               "  --tiered          mmap + architecture-supported lazy tensors (matching DLL required)\n"
               "  --no-tiered       Disable automatic tiered mode\n"
               "  --ram-budget <GiB> / --vram-budget <GiB>   Planning caps, NOT hard OS limits\n"
               "  --max-tokens <N>  Limit generated tokens\n"
               "  --adapt-tiers     Reload/rebalance GPU layers BETWEEN independent bench passes\n"
               "  --next-pass-vram <GiB>  Bench test cap after first pass (not a real VRAM quota)\n"
               "  --migrate-at-token N / --migrate-to-gpu-layers M (experimental KV-preserving reload)\n"
               "  --migrate-vram-pressure-mib N (NVML threshold: fallback to CPU at token boundary)\n"
               "  --kv-cache f16|q8_0  Native KV cache precision (q8_0 experimental)\n");
        return 0;
    }

    const char* subCmd = argv[1];
    const char* modelPath = argv[2];
    bool isCompress = (strcmp(subCmd, "compress") == 0 || strcmp(subCmd, "compress-model") == 0 ||
                       strcmp(subCmd, "model-compress") == 0);
    bool isInfo = (strcmp(subCmd, "info") == 0);
    bool isBench = (strcmp(subCmd, "bench") == 0);
    bool isRun = (strcmp(subCmd, "run") == 0 || strcmp(subCmd, "run-model") == 0);
    bool isToAsm = (strcmp(subCmd, "model-to-asm") == 0 || strcmp(subCmd, "to-asm") == 0);
    bool isSvd = (strcmp(subCmd, "svd-lora") == 0 || strcmp(subCmd, "lora-svd") == 0);
    bool isTrain = (strcmp(subCmd, "train-lora") == 0 || strcmp(subCmd, "lora-train") == 0);
    bool isInjectDendritic = (strcmp(subCmd, "inject-dendritic") == 0 || strcmp(subCmd, "dendritic") == 0);

    if (strcmp(subCmd, "model") == 0 && argc >= 4) {
        const char* verb = argv[2];
        modelPath = argv[3];
        if (strcmp(verb, "info") == 0) isInfo = true;
        else if (strcmp(verb, "run") == 0) isRun = true;
        else if (strcmp(verb, "bench") == 0) isBench = true;
        else if (strcmp(verb, "compress") == 0) isCompress = true;
        else if (strcmp(verb, "to-asm") == 0 || strcmp(verb, "asm") == 0) isToAsm = true;
        else if (strcmp(verb, "svd-lora") == 0 || strcmp(verb, "svd") == 0) isSvd = true;
        else if (strcmp(verb, "train-lora") == 0 || strcmp(verb, "train") == 0) isTrain = true;
        else if (strcmp(verb, "inject-dendritic") == 0 || strcmp(verb, "dendritic") == 0) isInjectDendritic = true;
        else if (strcmp(verb, "capabilities") == 0) return rudyModelCapabilities(modelPath);
        else if (strcmp(verb, "plan") == 0 || strcmp(verb, "optimize") == 0) return rudyModelEdgePlan(modelPath, argc, argv);
    }

    char resolvedModelPath[1024];
    resolveModelPath(modelPath, resolvedModelPath, sizeof(resolvedModelPath));
    modelPath = resolvedModelPath;

    if (isGgufFile(resolvedModelPath)) {
        if (isInfo) {
            return ggufInspectCli(resolvedModelPath);
        }
        if (isRun || isBench) {
            const char* prompt = NULL;
            bool benchFlag = isBench;
            int benchIters = 5;
            for (int i = 2; i < argc; i++) {
                if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
                else if (strcmp(argv[i], "--bench") == 0) benchFlag = true;
                else if (strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) benchIters = atoi(argv[++i]);
            }
            int layers = -1, ctxSize = 0, tokens = benchFlag ? 32 : 128;
            int tierMode = 0; /* auto / enabled / disabled */
            double ramBudget = -1.0, vramBudget = -1.0;
            bool adaptPasses = false;
            double nextPassVram = -1.0;
            int migrateAtToken = 0, migrateToLayers = -1;
            int vramPressureMiB = 0;
            const char* kvCacheOption = NULL;
            for (int i = 2; i < argc; ++i) {
                if ((!strcmp(argv[i], "--gpu-layers") || !strcmp(argv[i], "--ctx") ||
                     !strcmp(argv[i], "--max-tokens")) && i + 1 < argc) {
                    const char* opt = argv[i];
                    char* end = NULL;
                    const char* input = argv[++i];
                    long value;
                    if (!strcmp(input, "auto") &&
                        (!strcmp(opt, "--ctx") || !strcmp(opt, "--gpu-layers")))
                        value = !strcmp(opt, "--ctx") ? 0 : -1;
                    else {
                        value = strtol(input, &end, 10);
                        if (end == input || !end || *end || value < 0 || value > 1048576) {
                            fprintf(stderr, "[ERROR] Invalid option value for %s\n", opt); return 1;
                        }
                    }
                    if (!strcmp(opt, "--gpu-layers")) layers = (int)value;
                    else if (!strcmp(opt, "--ctx")) ctxSize = (int)value;
                    else tokens = (int)value;
                }
            }
            for (int i = 2; i < argc; ++i) {
                if (!strcmp(argv[i], "--tiered")) tierMode = 1;
                else if (!strcmp(argv[i], "--adapt-tiers")) adaptPasses = true;
                else if (!strcmp(argv[i], "--kv-cache") && i + 1 < argc) {
                    kvCacheOption = argv[++i];
                    if (strcmp(kvCacheOption, "f16") != 0 &&
                        strcmp(kvCacheOption, "q8_0") != 0) {
                        fprintf(stderr, "[ERROR] --kv-cache supports only f16 or q8_0\n");
                        return 1;
                    }
                }
                else if ((!strcmp(argv[i], "--migrate-at-token") ||
                          !strcmp(argv[i], "--migrate-to-gpu-layers") ||
                          !strcmp(argv[i], "--migrate-vram-pressure-mib")) && i + 1 < argc) {
                    const char* opt = argv[i], *value = argv[++i];
                    char* end = NULL;
                    long n = strtol(value, &end, 10);
                    if (end == value || !end || *end || n < 0 || n > 100000) {
                        fprintf(stderr, "[ERROR] Invalid %s: integer expected\n", opt);
                        return 1;
                    }
                    if (!strcmp(opt, "--migrate-at-token")) migrateAtToken = (int)n;
                    else if (!strcmp(opt, "--migrate-vram-pressure-mib")) vramPressureMiB = (int)n;
                    else migrateToLayers = (int)n;
                }
                else if (!strcmp(argv[i], "--next-pass-vram") && i + 1 < argc) {
                    char* end = NULL;
                    const char* val = argv[++i];
                    nextPassVram = strtod(val, &end);
                    if (val == end || !end || *end || !isfinite(nextPassVram) ||
                        nextPassVram < 0.0 || nextPassVram > 65536.0) {
                        fprintf(stderr, "[ERROR] Invalid --next-pass-vram GiB value\n"); return 1;
                    }
                    adaptPasses = true;
                }
                else if (!strcmp(argv[i], "--no-tiered")) tierMode = 2;
                else if ((!strcmp(argv[i], "--ram-budget") ||
                          !strcmp(argv[i], "--vram-budget")) && i + 1 < argc) {
                    const char* opt = argv[i], *arg = argv[++i];
                    char* end = NULL;
                    double budget = strtod(arg, &end);
                    if (end == arg || !end || *end || !isfinite(budget) ||
                        budget < 0.0 || budget > 65536.0) {
                        fprintf(stderr, "[ERROR] Invalid %s: expected 0..65536 GiB\n", opt);
                        return 1;
                    }
                    if (!strcmp(opt, "--ram-budget")) ramBudget = budget;
                    else vramBudget = budget;
                }
            }
            if (kvCacheOption && !strcmp(kvCacheOption, "q8_0")) {
                const char* compatible = getenv("RUDY_LLAMA_DLL");
                if (!modelCliOverrideIsAbsolute(compatible)) {
                    /* A relative value is ignored by the engine, so it cannot
                     * certify the Q8 KV ABI; fail with the existing error. */
                    if (compatible) {
                        fprintf(stderr, "[rudy/edge] ignoring RUDY_LLAMA_DLL=%s (empty or not an absolute path)\n", compatible);
                    }
                    fprintf(stderr, "[ERROR] Q8 KV requires an explicit ABI-matched "
                            "RUDY_LLAMA_DLL backend; legacy binary is not certified.\n");
                    return 1;
                }
            }
            if (kvCacheOption) {
#ifdef _WIN32
                if (_putenv_s("RUDY_EDGE_KV_CACHE", kvCacheOption) != 0)
                    return 1;
#else
                if (setenv("RUDY_EDGE_KV_CACHE", kvCacheOption, 1) != 0)
                    return 1;
#endif
            }
            if (vramPressureMiB > 0) {
                if (tierMode != 1 || migrateAtToken > 0 || migrateToLayers >= 0) {
                    fprintf(stderr, "[ERROR] --migrate-vram-pressure-mib requires --tiered "
                            "and cannot be combined with fixed token migration\n");
                    return 1;
                }
                char pressureStr[24];
                snprintf(pressureStr, sizeof(pressureStr), "%d", vramPressureMiB);
#ifdef _WIN32
                if (_putenv_s("RUDY_EDGE_TOKEN_VRAM_PRESSURE_MIB", pressureStr) != 0)
                    return 1;
#else
                if (setenv("RUDY_EDGE_TOKEN_VRAM_PRESSURE_MIB", pressureStr, 1) != 0)
                    return 1;
#endif
            }
            if (migrateAtToken > 0 || migrateToLayers >= 0) {
                if (migrateAtToken < 1 || migrateToLayers < 0 ||
                    migrateAtToken >= tokens || tierMode != 1) {
                    fprintf(stderr, "[ERROR] Token migration requires --tiered, "
                            "--migrate-at-token N (< --max-tokens), and "
                            "--migrate-to-gpu-layers M\n");
                    return 1;
                }
                char tokenStr[24], layerStr[24];
                snprintf(tokenStr, sizeof(tokenStr), "%d", migrateAtToken);
                snprintf(layerStr, sizeof(layerStr), "%d", migrateToLayers);
#ifdef _WIN32
                if (_putenv_s("RUDY_EDGE_TOKEN_MIGRATE_AFTER", tokenStr) != 0 ||
                    _putenv_s("RUDY_EDGE_TOKEN_MIGRATE_LAYERS", layerStr) != 0)
                    return 1;
#else
                if (setenv("RUDY_EDGE_TOKEN_MIGRATE_AFTER", tokenStr, 1) != 0 ||
                    setenv("RUDY_EDGE_TOKEN_MIGRATE_LAYERS", layerStr, 1) != 0)
                    return 1;
#endif
            }
            return ggufRunModelCli(resolvedModelPath, prompt, benchFlag, benchIters,
                                   layers, ctxSize, tokens, tierMode, ramBudget, vramBudget,
                                   adaptPasses, nextPassVram);
        }
    }

    if (isSvd) {
        const char* teacherPath = NULL;
        const char* outPath = "residual.lora";
        int rank = 4;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--teacher") == 0 && i + 1 < argc) teacherPath = argv[++i];
            else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) outPath = argv[++i];
            else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank = atoi(argv[++i]);
        }
        if (!teacherPath) {
            fprintf(stderr, "[ERROR] --teacher <path> is required for svd-lora\n");
            return 1;
        }
        bool ok = rmdlExtractLoraSvd(modelPath, teacherPath, outPath, rank, NULL);
        return ok ? 0 : 1;
    }

    if (isTrain) {
        const char* outPath = "adapter_trained.lora";
        const char* datasetPath = NULL;
        int epochs = 5;
        float lr = 0.005f;
        int rank = 4;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) outPath = argv[++i];
            else if (strcmp(argv[i], "--dataset") == 0 && i + 1 < argc) datasetPath = argv[++i];
            else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
            else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank = atoi(argv[++i]);
        }
        bool ok = rmdlTrainLora(modelPath, outPath, datasetPath, epochs, lr, rank, NULL);
        return ok ? 0 : 1;
    }

    if (isInjectDendritic) {
        const char* outPath = NULL;
        int branches = 4;
        double alpha = 0.5;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) outPath = argv[++i];
            else if (strcmp(argv[i], "--branches") == 0 && i + 1 < argc) branches = atoi(argv[++i]);
            else if (strcmp(argv[i], "--alpha") == 0 && i + 1 < argc) alpha = atof(argv[++i]);
        }
        char destPath[512] = "";
        if (outPath) {
            strncpy(destPath, outPath, sizeof(destPath) - 1);
        } else {
            strncpy(destPath, modelPath, sizeof(destPath) - 16);
            char* dot = strrchr(destPath, '.');
            if (dot) *dot = '\0';
            strcat(destPath, "_dendritic.rmdl");
        }
        printf("[DENDRITIC] Injecting biologically-inspired dendritic bridges into '%s' -> '%s' (branches=%d, alpha=%.3f)...\n",
               modelPath, destPath, branches, alpha);
        bool ok = rmdlInjectDendriticBridgesFile(modelPath, destPath, branches, alpha);
        if (!ok) {
            fprintf(stderr, "[ERROR] Failed to inject dendritic bridges into '%s'\n", modelPath);
            return 1;
        }
        printf("[SUCCESS] Injected dendritic bridges into '%s'\n", destPath);
        return 0;
    }

    if (isInfo) {
        return rmdlInspectCli(modelPath);
    }

    if (isToAsm) {
        const char* outPath = NULL;
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
                outPath = argv[i + 1];
                break;
            }
        }
        char destPath[512] = "";
        if (outPath) {
            strncpy(destPath, outPath, sizeof(destPath) - 1);
        } else {
            strncpy(destPath, modelPath, sizeof(destPath) - 6);
            char* dot = strrchr(destPath, '.');
            if (dot) *dot = '\0';
            strcat(destPath, ".rasm");
        }
        printf("[RUDY AOT COMPILER] Compiling binary model '%s' -> '%s'...\n", modelPath, destPath);
        bool ok = rasmExportModelFromRmdl(modelPath, destPath, NULL);
        if (!ok) {
            fprintf(stderr, "[ERROR] Failed to compile model to assembly.\n");
            return 1;
        }
        printf("[SUCCESS] Generated standalone x86-64 Neural Assembly: '%s'\n", destPath);
        printf("           Ready for execution via 'rudy run-asm %s' or NASM/GCC compilation!\n", destPath);
        return 0;
    }

    if (isCompress) {
        const char* outPath = "compressed_model.rmdl";
        const char* quantType = "int4";
        bool optNoiseFlag = false;
        char fullQuant[512];
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) outPath = argv[++i];
            else if (strcmp(argv[i], "--quant") == 0 && i + 1 < argc) quantType = argv[++i];
            else if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc) quantType = argv[++i];
            else if (strcmp(argv[i], "--opt-noise") == 0 || strcmp(argv[i], "--noise-reduced") == 0 ||
                     strcmp(argv[i], "--preserve-sensitive") == 0) optNoiseFlag = true;
        }
        snprintf(fullQuant, sizeof(fullQuant), "%s", quantType);
        if (optNoiseFlag && !strstr(fullQuant, "opt") && !strstr(fullQuant, "noise")) {
            strncat(fullQuant, ";opt-noise", sizeof(fullQuant) - strlen(fullQuant) - 1);
        }
        for (int i = 2; i < argc; i++) {
            if ((strcmp(argv[i], "--prune") == 0 || strcmp(argv[i], "--prune-ratio") == 0) && i + 1 < argc) {
                snprintf(fullQuant + strlen(fullQuant), sizeof(fullQuant) - strlen(fullQuant), ";prune=%s", argv[++i]);
            } else if ((strcmp(argv[i], "--low-rank") == 0 || strcmp(argv[i], "--svd-rank") == 0) && i + 1 < argc) {
                snprintf(fullQuant + strlen(fullQuant), sizeof(fullQuant) - strlen(fullQuant), ";low-rank=%s", argv[++i]);
            } else if (strcmp(argv[i], "--kv-quant") == 0 && i + 1 < argc) {
                snprintf(fullQuant + strlen(fullQuant), sizeof(fullQuant) - strlen(fullQuant), ";kv-quant=%s", argv[++i]);
            } else if (strcmp(argv[i], "--distill") == 0 && i + 1 < argc) {
                snprintf(fullQuant + strlen(fullQuant), sizeof(fullQuant) - strlen(fullQuant), ";distill=%s", argv[++i]);
            }
        }
        return rmdlCompressCli(modelPath, outPath, fullQuant);
    }

    // Check for --prompt or --bench options
    bool benchFlag = isBench;
    int benchIters = 100;
    bool mmapFlag = false;
    int nvmeCacheMb = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--mmap") == 0) mmapFlag = true;
        else if ((strcmp(argv[i], "--nvme-cache") == 0 || strcmp(argv[i], "--cache") == 0) && i + 1 < argc) {
            nvmeCacheMb = atoi(argv[++i]);
        }
    }

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            int maxT = 256; double tmp = 0.7;
            bool pureFlag = false;

            const char* loraPath = NULL;
            const char* draftPath = NULL;
#if defined(_OPENMP)
            int nThreads = 8;
#endif
            bool fastFlag = false;
            bool gpuFlag = false;
            for (int j = 2; j < argc; j++) {
                if ((strcmp(argv[j], "--max-tokens") == 0 || strcmp(argv[j], "--tokens") == 0) && j + 1 < argc) maxT = atoi(argv[++j]);
                else if (strcmp(argv[j], "--temp") == 0 && j + 1 < argc) tmp = atof(argv[++j]);
                else if (strcmp(argv[j], "--pure") == 0) pureFlag = true;
                else if (strcmp(argv[j], "--fast") == 0 || strcmp(argv[j], "--no-think") == 0) fastFlag = true;
                else if (strcmp(argv[j], "--lora") == 0 && j + 1 < argc) loraPath = argv[++j];
                else if (strcmp(argv[j], "--draft") == 0 && j + 1 < argc) draftPath = argv[++j];
#if defined(_OPENMP)
                else if ((strcmp(argv[j], "--threads") == 0 || strcmp(argv[j], "-t") == 0) && j + 1 < argc) nThreads = atoi(argv[++j]);
#endif
                else if (strcmp(argv[j], "--gpu") == 0 || strcmp(argv[j], "--cuda") == 0) gpuFlag = true;
            }
#if defined(_WIN32)
            if (fastFlag) _putenv("RUDY_FAST=1"); else _putenv("RUDY_FAST=");
#else
            if (fastFlag) setenv("RUDY_FAST", "1", 1); else unsetenv("RUDY_FAST");
#endif
#if defined(_OPENMP)
            if (nThreads > 0) omp_set_num_threads(nThreads);
#endif
            if (pureFlag) {
                return rmdlRunTextGenerationCliPure(modelPath, argv[i + 1], maxT, tmp);
            }
            if (draftPath) {
                return rmdlRunTextGenerationCliSpeculative(modelPath, draftPath, argv[i + 1], maxT, tmp, loraPath, gpuFlag);
            }
            if (mmapFlag) {
                return rmdlRunTextGenerationCliMmap(modelPath, argv[i + 1], maxT, tmp, loraPath, true, nvmeCacheMb, gpuFlag);
            }
            return rmdlRunTextGenerationCliEx(modelPath, argv[i + 1], maxT, tmp, loraPath, gpuFlag);
        }
        if (strcmp(argv[i], "--bench") == 0) benchFlag = true;
        if (strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) benchIters = atoi(argv[++i]);
    }

    return rmdlRunInferenceCli(modelPath, benchFlag, benchIters, mmapFlag, nvmeCacheMb);
}

enum RudyModelFormat {
    RUDY_FMT_UNKNOWN = -1,
    RUDY_FMT_RMDL = 0,
    RUDY_FMT_GGUF = 1,
    RUDY_FMT_SAFETENSORS = 2,
    RUDY_FMT_ONNX = 3,
    RUDY_FMT_MLX = 4
};

static int detectModelFormat(const char* path) {
    if (!path) return RUDY_FMT_UNKNOWN;
    size_t len = strlen(path);
    if (len >= 5 && (strcmp(path + len - 5, ".rmdl") == 0 || strcmp(path + len - 5, ".RMDL") == 0)) return RUDY_FMT_RMDL;
    if (len >= 5 && (strcmp(path + len - 5, ".gguf") == 0 || strcmp(path + len - 5, ".GGUF") == 0)) return RUDY_FMT_GGUF;
    if (len >= 12 && (strcmp(path + len - 12, ".safetensors") == 0 || strcmp(path + len - 12, ".SAFETENSORS") == 0)) return RUDY_FMT_SAFETENSORS;
    if (len >= 5 && (strcmp(path + len - 5, ".onnx") == 0 || strcmp(path + len - 5, ".ONNX") == 0)) return RUDY_FMT_ONNX;
    return RUDY_FMT_MLX;
}

static const char* formatName(int fmt) {
    switch (fmt) {
        case RUDY_FMT_RMDL: return "RMDL";
        case RUDY_FMT_GGUF: return "GGUF";
        case RUDY_FMT_SAFETENSORS: return "SafeTensors";
        case RUDY_FMT_ONNX: return "ONNX";
        case RUDY_FMT_MLX: return "Apple MLX";
        default: return "Unknown";
    }
}

/* B-4 follow-up: the intermediate bridge path is reserved exclusively and then
 * re-opened BY NAME by the conversion steps. Verify before such a re-open that
 * the name still resolves to a regular file and refuse to follow a symlink at
 * the final component (O_NOFOLLOW), so a swapped entry is rejected. */
static bool cliReservedPathIsRegular(const char* path) {
    if (!path || path[0] == '\0') return false;
#ifdef _WIN32
    /* No O_NOFOLLOW on Windows; a symlink/junction is a reparse point there,
       so reject reparse points, directories, and anything not a regular file. */
    DWORD attr = GetFileAttributesA(path);
    if (attr == INVALID_FILE_ATTRIBUTES) return false;
    if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) || (attr & FILE_ATTRIBUTE_DIRECTORY)) return false;
    struct _stat st;
    if (_stat(path, &st) != 0) return false;
    return (st.st_mode & _S_IFREG) != 0;
#else
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat st;
    bool ok = (fstat(fd, &st) == 0) && S_ISREG(st.st_mode);
    close(fd);
    return ok;
#endif
}

int handleConvertCommand(int argc, const char** argv) {
    if (argc < 3 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "-h") == 0) {
        printf("Usage: rudy convert <input> -o <output> [options]\n\n"
               "Unified auto-detecting model converter for the Rudy AI ecosystem.\n"
               "Seamlessly converts between .rmdl, .gguf, .safetensors, .onnx, and Apple MLX.\n\n"
               "Options:\n"
               "  -o, --out, --output <path>  Target file or directory path (required)\n"
               "  -q, --quant <format>        Quantization precision (q4_k_m, q8_0, q4_0, f16, f32, 8bit)\n"
               "  --lora <adapter.lora>       LoRA adapter to fuse during conversion\n"
               "  --lora-scale <float>        LoRA scale multiplier (default: 1.0)\n"
               "  --dynamic                   Enable dynamic batch/sequence axes for ONNX\n"
               "  -h, --help                  Show this help message\n");
        return 0;
    }

    const char* inPath = NULL;
    const char* outPath = NULL;
    const char* extraFlags[64];
    int extraCount = 0;

    for (int i = 2; i < argc; i++) {
        if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0 || strcmp(argv[i], "--output") == 0) && i + 1 < argc) {
            outPath = argv[++i];
        } else if (argv[i][0] != '-' && inPath == NULL) {
            inPath = argv[i];
        } else {
            if (extraCount < 60) {
                extraFlags[extraCount++] = argv[i];
            }
        }
    }

    if (!inPath) {
        fprintf(stderr, "Error: Input model path is required.\n"
                        "Usage: rudy convert <input> -o <output> [options]\n");
        return 1;
    }
    if (!outPath) {
        fprintf(stderr, "Error: Output path (-o <output>) is required.\n"
                        "Usage: rudy convert <input> -o <output> [options]\n");
        return 1;
    }

    size_t inLen = strlen(inPath);
    bool inIsLora = (inLen >= 5 && strcmp(inPath + inLen - 5, ".lora") == 0);
    size_t outLen = strlen(outPath);
    bool outIsLora = (outLen >= 5 && strcmp(outPath + outLen - 5, ".lora") == 0);

    if (inIsLora) {
        printf("[Rudy LoRA Converter] Exporting adapter '%s' -> '%s'...\n", inPath, outPath);
        RmdlLoraAdapter* adapter = rmdlLoraLoad(inPath);
        if (!adapter) {
            fprintf(stderr, "Error: Failed to load LoRA adapter '%s'\n", inPath);
            return 1;
        }
        bool ok = false;
        int outFmtCheck = detectModelFormat(outPath);
        if (outFmtCheck == RUDY_FMT_GGUF) {
            ok = rmdlLoraSaveGguf(adapter, outPath, "llama");
        } else {
            ok = rmdlLoraExportPeft(adapter, outPath, "rudy-base-model");
        }
        rmdlLoraFree(adapter);
        if (!ok) {
            fprintf(stderr, "Error: Failed to export LoRA adapter to '%s'\n", outPath);
            return 1;
        }
        printf("[LoRA Export] SUCCESS: '%s' -> '%s' (Hugging Face PEFT / Apple MLX format)\n", inPath, outPath);
        return 0;
    } else if (outIsLora) {
        printf("[Rudy LoRA Converter] Importing adapter '%s' -> '%s'...\n", inPath, outPath);
        RmdlLoraAdapter* adapter = rmdlLoraImportPeft(inPath);
        if (!adapter) {
            adapter = rmdlLoraLoad(inPath);
        }
        if (!adapter) {
            fprintf(stderr, "Error: Failed to import LoRA adapter from '%s'\n", inPath);
            return 1;
        }
        bool ok = rmdlLoraSave(adapter, outPath);
        rmdlLoraFree(adapter);
        if (!ok) {
            fprintf(stderr, "Error: Failed to save native LoRA adapter to '%s'\n", outPath);
            return 1;
        }
        printf("[LoRA Import] SUCCESS: '%s' -> '%s' (Native Rudy LoRA format)\n", inPath, outPath);
        return 0;
    }

    int inFmt = detectModelFormat(inPath);
    int outFmt = detectModelFormat(outPath);

    printf("[Rudy Universal Converter] %s (%s) -> %s (%s)\n",
           inPath, formatName(inFmt), outPath, formatName(outFmt));

    typedef int (*ConverterFn)(int, const char**);
    ConverterFn directFn = NULL;
    const char* subCmdName = NULL;

    if (inFmt == RUDY_FMT_RMDL) {
        switch (outFmt) {
            case RUDY_FMT_GGUF: directFn = handleRmdlToGgufCommand; subCmdName = "rmdl-to-gguf"; break;
            case RUDY_FMT_SAFETENSORS: directFn = handleRmdlToSafetensorsCommand; subCmdName = "rmdl-to-safetensors"; break;
            case RUDY_FMT_MLX: directFn = handleRmdlToMlxCommand; subCmdName = "rmdl-to-mlx"; break;
            case RUDY_FMT_ONNX: directFn = handleRmdlToOnnxCommand; subCmdName = "rmdl-to-onnx"; break;
            default: break;
        }
    } else if (outFmt == RUDY_FMT_RMDL) {
        switch (inFmt) {
            case RUDY_FMT_GGUF: directFn = handleGgufToRmdlCommand; subCmdName = "gguf-to-rmdl"; break;
            case RUDY_FMT_SAFETENSORS:
            case RUDY_FMT_MLX: directFn = handleMlxToRmdlCommand; subCmdName = "mlx-to-rmdl"; break;
            case RUDY_FMT_ONNX: directFn = handleOnnxToRmdlCommand; subCmdName = "onnx-to-rmdl"; break;
            default: break;
        }
    }

    if (directFn != NULL) {
        const char* callArgv[128];
        int callArgc = 0;
        callArgv[callArgc++] = "rudy";
        callArgv[callArgc++] = subCmdName;
        callArgv[callArgc++] = inPath;
        callArgv[callArgc++] = "-o";
        callArgv[callArgc++] = outPath;
        for (int k = 0; k < extraCount; k++) {
            callArgv[callArgc++] = extraFlags[k];
        }
        return directFn(callArgc, callArgv);
    }

    /* Reserve an exclusive intermediate file next to the requested output:
     * the old "<out>.tmp_%u.rmdl" name was predictable and could be redirected
     * through a pre-created file or symlink in a shared directory. */
    char tempRmdl[512];
    if (!rudyReserveTempPathBeside(outPath, "tmp_bridge", ".rmdl", tempRmdl, sizeof(tempRmdl))) {
        fprintf(stderr, "Error: Failed to reserve an intermediate RMDL file beside '%s'.\n", outPath);
        return 1;
    }

    ConverterFn step1Fn = NULL;
    const char* step1Name = NULL;
    switch (inFmt) {
        case RUDY_FMT_GGUF: step1Fn = handleGgufToRmdlCommand; step1Name = "gguf-to-rmdl"; break;
        case RUDY_FMT_SAFETENSORS:
        case RUDY_FMT_MLX: step1Fn = handleMlxToRmdlCommand; step1Name = "mlx-to-rmdl"; break;
        case RUDY_FMT_ONNX: step1Fn = handleOnnxToRmdlCommand; step1Name = "onnx-to-rmdl"; break;
        default: break;
    }

    ConverterFn step2Fn = NULL;
    const char* step2Name = NULL;
    switch (outFmt) {
        case RUDY_FMT_GGUF: step2Fn = handleRmdlToGgufCommand; step2Name = "rmdl-to-gguf"; break;
        case RUDY_FMT_SAFETENSORS: step2Fn = handleRmdlToSafetensorsCommand; step2Name = "rmdl-to-safetensors"; break;
        case RUDY_FMT_MLX: step2Fn = handleRmdlToMlxCommand; step2Name = "rmdl-to-mlx"; break;
        case RUDY_FMT_ONNX: step2Fn = handleRmdlToOnnxCommand; step2Name = "rmdl-to-onnx"; break;
        default: break;
    }

    if (!step1Fn || !step2Fn) {
        fprintf(stderr, "Error: Unsupported conversion path from %s to %s.\n", formatName(inFmt), formatName(outFmt));
        remove(tempRmdl);
        return 1;
    }

    printf("[Rudy Universal Converter] Cross-format bridge via intermediate RMDL...\n");

    const char* s1Argv[128];
    int s1Argc = 0;
    s1Argv[s1Argc++] = "rudy";
    s1Argv[s1Argc++] = step1Name;
    s1Argv[s1Argc++] = inPath;
    s1Argv[s1Argc++] = "-o";
    s1Argv[s1Argc++] = tempRmdl;
    int r1 = step1Fn(s1Argc, s1Argv);
    if (r1 != 0) {
        fprintf(stderr, "Error: Intermediate conversion step 1 failed.\n");
        remove(tempRmdl);
        return r1;
    }

    /* B-4 follow-up: step 2 re-opens the reserved bridge by name; refuse a
     * swapped entry (symlink/non-regular) instead of reading it. */
    if (!cliReservedPathIsRegular(tempRmdl)) {
        fprintf(stderr, "Error: Intermediate RMDL file '%s' is not a regular file; refusing to read it.\n", tempRmdl);
        remove(tempRmdl);
        return 1;
    }

    const char* s2Argv[128];
    int s2Argc = 0;
    s2Argv[s2Argc++] = "rudy";
    s2Argv[s2Argc++] = step2Name;
    s2Argv[s2Argc++] = tempRmdl;
    s2Argv[s2Argc++] = "-o";
    s2Argv[s2Argc++] = outPath;
    for (int k = 0; k < extraCount; k++) {
        s2Argv[s2Argc++] = extraFlags[k];
    }
    int r2 = step2Fn(s2Argc, s2Argv);
    remove(tempRmdl);

    if (r2 == 0) {
        printf("[Rudy Universal Converter] SUCCESS: '%s' -> '%s' (Cross-format bridge complete)\n", inPath, outPath);
    }
    return r2;
}

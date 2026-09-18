#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_quant_pack.h"
#include "rudy/ai/ai_model_asm.h"
#include "rudy/ai/ai_generation.h"
#include "rudy/ai/ai_lora_svd.h"
#include "rudy/ai/ai_lora_train.h"
#include "rudy/ai/ai_gguf_cli.h"
#include "rudy/ai/ai_dendritic_transformer.h"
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

static int rmdlInspectCli(const char* modelPath) {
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
        char* metaBuf = (char*)malloc((size_t)h.metadataLen + 1);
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
        fseek(f, sizeof(RmdlHeader) + h.metadataLen, SEEK_SET);
        SerializedLayerCli* layers = (SerializedLayerCli*)malloc(h.layerCount * sizeof(SerializedLayerCli));
        if (layers && fread(layers, sizeof(SerializedLayerCli), h.layerCount, f) == h.layerCount) {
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

static int rmdlRunInferenceCli(const char* modelPath, bool benchMode, int benchIters, bool useMmap, int nvmeCacheMb) {
    clock_t tLoad0 = clock();
    Value loaded = NONE_VAL;
    const char* ext = strrchr(modelPath, '.');
    if (ext && strcmp(ext, ".rasm") == 0) {
        loaded = rasmLoadModel(modelPath);
    } else if (useMmap) {
        loaded = rmdlLoadModelMmap(modelPath);
    } else {
        loaded = rmdlLoadModel(modelPath);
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
               "        Rudy Binary Model Benchmark Telemetry (.rmdl)                 \n"
               "======================================================================\n"
               "  Model File       : %s\n"
               "  Load Time        : %.2f ms\n"
               "  Input Shape      : [1, %lld]\n"
               "  Iterations       : %d passes\n"
               "  Total Time       : %.2f ms\n"
               "  Average Latency  : %.3f ms / inference\n"
               "  Throughput       : %.1f inferences / sec\n"
               "  Kernel Backend   : AVX2 SIMD FMA Accelerated (Pure C11)\n"
               "  Status           : BENCHMARK COMPLETED SUCCESSFULLY\n"
               "======================================================================\n",
                modelPath, loadMs, (long long)sampleInput->shape[1], iters, totalMs, avgMs, infPerSec);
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
           "           Rudy Binary Model Runtime Inference (.rmdl)               \n"
           "======================================================================\n"
           "  Model File      : %s\n"
           "  Load Time       : %.2f ms\n"
           "  Input Shape     : [1, %lld]\n"
           "  Inference Time  : %.3f ms\n",
           modelPath, loadMs, (long long)sampleInput->shape[1], elapsedMs);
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
    long inSize = 0, outSize = 0;
    if (fIn) { fseek(fIn, 0, SEEK_END); inSize = ftell(fIn); fclose(fIn); }
    if (fOut) { fseek(fOut, 0, SEEK_END); outSize = ftell(fOut); fclose(fOut); }

    double ratio = (inSize > 0) ? ((double)outSize / (double)inSize) * 100.0 : 100.0;
    double saved = 100.0 - ratio;

    printf("  Original Size   : %.2f MB (%ld bytes)\n"
           "  Compressed Size : %.2f MB (%ld bytes)\n"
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

int handleModelCommand(int argc, const char** argv) {
    if (argc < 3) {
        printf("Usage: rudy model <info|run|compress|bench|to-asm|inject-dendritic> <file.rmdl> [options]\n"
               "       rudy run-model <file.rmdl> [--prompt <text>] [--bench]\n"
               "       rudy compress-model <input.rmdl> -o <output.rmdl> [--quant <type>]\n"
               "       rudy model to-asm <input.rmdl> [-o <output.rasm>]\n"
               "       rudy model inject-dendritic <input.rmdl> [-o <out.rmdl>] [--branches <N>] [--alpha <val>]\n\n"
               "Commands:\n"
               "  info <file>        Inspect model architecture, parameters and layers\n"
               "  run <file>         Load model and execute forward inference\n"
               "  compress <in> -o <out> Compress/quantize model to bit0.125, bit0.25, bit0.5, bit1, ternary, int2-8, fp16, bf16, fp32\n"
               "  bench <file>       Benchmark inference latency and throughput\n"
               "  to-asm <in> [-o <out>] Convert/compile binary model to x86-64 assembly (.rasm)\n"
               "  inject-dendritic <in> [-o <out>] Inject biological dendritic residual bridges\n\n"
               "Options:\n"
               "  --prompt <text>    Generate text response from natural language prompt\n"
               "  --gpu / --cuda     Offload quantized GEMV weights to NVIDIA CUDA GPU (e.g. RTX 3070)\n"
               "  --pure             Force Pure C11 (AVX2 SIMD) execution without external backends\n"
               "  --bench            Run 100-iteration inference benchmark\n"
               "  --iterations <N>   Set benchmark iteration count (default: 100)\n"
               "  --quant <type>     Precision format: bit0.125, bit0.25, bit0.5, bit1, ternary, int2, int3, int4, int5, int6, int7, int8, fp16, bf16, fp32\n");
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
    }

    char resolvedModelPath[1024];
    resolveModelPath(modelPath, resolvedModelPath, sizeof(resolvedModelPath));
    modelPath = resolvedModelPath;

    if (isGgufFile(resolvedModelPath)) {
        if (isInfo) {
            return ggufInspectCli(resolvedModelPath);
        }
        if (isRun) {
            const char* prompt = NULL;
            bool benchFlag = isBench;
            int benchIters = 5;
            for (int i = 2; i < argc; i++) {
                if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
                else if (strcmp(argv[i], "--bench") == 0) benchFlag = true;
                else if (strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) benchIters = atoi(argv[++i]);
            }
            return ggufRunModelCli(resolvedModelPath, prompt, benchFlag, benchIters);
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
            int nThreads = 8;
            bool fastFlag = false;
            bool gpuFlag = false;
            for (int j = 2; j < argc; j++) {
                if ((strcmp(argv[j], "--max-tokens") == 0 || strcmp(argv[j], "--tokens") == 0) && j + 1 < argc) maxT = atoi(argv[++j]);
                else if (strcmp(argv[j], "--temp") == 0 && j + 1 < argc) tmp = atof(argv[++j]);
                else if (strcmp(argv[j], "--pure") == 0) pureFlag = true;
                else if (strcmp(argv[j], "--fast") == 0 || strcmp(argv[j], "--no-think") == 0) fastFlag = true;
                else if (strcmp(argv[j], "--lora") == 0 && j + 1 < argc) loraPath = argv[++j];
                else if ((strcmp(argv[j], "--threads") == 0 || strcmp(argv[j], "-t") == 0) && j + 1 < argc) nThreads = atoi(argv[++j]);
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
